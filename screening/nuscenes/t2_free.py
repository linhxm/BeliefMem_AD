"""T2 headroom: how much does LiDAR free space (negative information) constrain the belief of hidden vehicles? No training.
Free space per key frame: every LIDAR_TOP ray that descends through the vehicle-body height band [ZLO, ZHI] above the
ego ground plane marks the polar cells it crosses (until MARGIN before its return) as free: a vehicle standing there
would have returned the ray. Rays with no return give no evidence (conservative).
Bayes with the map: p'(x) ∝ p(x) w(x), w = EPS in free cells, 1 elsewhere; existence r' = r E[w] / (r E[w] + 1 - r).
Rows: vehicles, missed by CenterPoint, tau >= 1 s (exist and ghost rows).
Primary: val scenes 0-22 (part 1 of the blobs) with the v006 models (trained on all train scenes, held out).
Check: train scenes 0-61 with the v007 models (in-sample for them)."""
import sys, os, pickle, numpy as np, torch
sys.path.insert(0, "src")
from sklearn.metrics import roc_auc_score
from bgm.nusc import build_nusc
from bgm.train import make_batch, chunks, mix_nll, gauss_nll
from bgm.models import build

LID = "data/nuscenes/lidar_p1/"
ZLO, ZHI, MARGIN = 0.4, 1.4, 0.5                 # height band above the local ground; stop MARGIN before the return
NA, DR, NR = 1440, 0.25, 280                       # 0.25 deg x 0.25 m polar cells, up to 70 m
GA, GR = 8, 2.0                                    # ground cells: 2 deg x 2 m
EPS_LIST = (0.05, 0.2); NS = 256
meta = pickle.load(open("data/nuscenes/prepared/meta.pkl", "rb"))
IX = pickle.load(open("data/cache/lidar_index.pkl", "rb"))


def quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def free_map(sample_idx):
    e = IX[meta["sample_token"][sample_idx]]
    p = np.fromfile(LID + e["file"], np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    Rc, tc = quat(e["cs"][1]), np.array(e["cs"][0]); Re, te = quat(e["ego"][1]), np.array(e["ego"][0])
    pe = p @ Rc.T + tc                                  # ego frame: z = height above the ego ground plane
    pg = pe @ Re.T + te; og = Re @ tc + te
    d = pg[:, :2] - og[:2]; rho = np.hypot(d[:, 0], d[:, 1])
    h0, h = tc[2], pe[:, 2]
    a = ((np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)) / (2 * np.pi) * NA).astype(np.int64) % NA
    # local ground: lowest return per coarse polar cell, forward-filled along the range (slopes break the ego plane)
    NG = int(NR * DR / GR)
    ga, gr = a // GA, np.minimum((rho / GR).astype(np.int64), NG - 1)
    G = np.full((NA // GA, NG), np.inf); np.minimum.at(G, (ga, gr), h)
    for j in range(G.shape[1]):
        prev = G[:, j - 1] if j else np.zeros(len(G))
        G[:, j] = np.where(np.isfinite(G[:, j]), G[:, j], prev)
    ok = (rho > 3.0) & (h < h0)
    a, rho, h = a[ok], rho[ok], h[ok]
    nb = np.floor((rho - MARGIN) / DR).clip(0, NR).astype(np.int64)        # cells each ray crosses before its return
    pi = np.repeat(np.arange(len(nb)), nb); ri = np.arange(nb.sum()) - np.repeat(np.cumsum(nb) - nb, nb)
    rr = (ri + 0.5) * DR
    hh = h0 + rr / rho[pi] * (h[pi] - h0) - G[a[pi] // GA, np.minimum((rr / GR).astype(np.int64), G.shape[1] - 1)]
    k = (hh >= ZLO) & (hh <= ZHI)
    F = np.zeros((NA, NR), bool); F[a[pi[k]], ri[k]] = True
    return F, og[:2]


def query(fm, og, xy):
    d = xy - og; r = np.hypot(d[..., 0], d[..., 1])
    a = ((np.arctan2(d[..., 1], d[..., 0]) % (2 * np.pi)) / (2 * np.pi) * NA).astype(np.int64) % NA
    i = np.floor(r / DR).astype(np.int64); inside = i < NR
    out = np.zeros(xy.shape[:-1], bool); out[inside] = fm[a[inside], i[inside]]
    return out


def run(logs, models, tag):
    rng = np.random.default_rng(0)
    R = {n: {k: [] for k in ("exist", "tau", "mv", "r", "f", "gtfree", "err", "nll", "err_t", "nll_t", "rt")} for n in models}
    for L in logs:
        maps = [free_map(s) for s in L["sample"]]
        with torch.no_grad():
            for idx in chunks(L, 192):
                B = make_batch(L, idx)
                sel = B["mask"] & ~B["det"] & (B["tau"] >= 1) & (B["cls"][:, None] == 0)
                if not sel.any():
                    continue
                fr = B["frame"][sel].numpy(); gt = B["gt"][sel].numpy(); ex = B["exist"][sel].numpy()
                mvv = (B["gt_vel"].norm(dim=-1) > 1.0)[sel].numpy()
                for n, m in models.items():
                    o = m(B)
                    if "mix_pi" in o:
                        p, mu, c = o["mix_pi"][sel], o["mix_mu"][sel], o["mix_cov"][sel]
                        nl = mix_nll(p, mu, c, B["gt"][sel])
                    else:
                        p, mu, c = torch.ones(int(sel.sum()), 1), o["mu"][sel][:, None], o["cov"][sel][:, None]
                        nl = gauss_nll(o["mu"][sel], o["cov"][sel], B["gt"][sel])
                    p, mu, c, nl = p.numpy().astype(np.float64), mu.numpy().astype(np.float64), c.numpy().astype(np.float64), nl.numpy()
                    comp = (rng.random((len(p), NS, 1)) > np.cumsum(p, 1)[:, None, :]).sum(-1).clip(0, p.shape[1] - 1)
                    Lc = np.linalg.cholesky(c + 1e-6 * np.eye(2))
                    x = np.take_along_axis(mu, comp[..., None], 1) + np.einsum(
                        "nsij,nsj->nsi", np.take_along_axis(Lc, comp[..., None, None], 1), rng.standard_normal((len(p), NS, 2)))
                    free = np.zeros(x.shape[:2], bool); gfree = np.zeros(len(p), bool)
                    for f in np.unique(fr):
                        k = fr == f
                        free[k] = query(*maps[f], x[k]); gfree[k] = query(*maps[f], gt[k][:, None])[:, 0]
                    fq = free.mean(1); r = o["r"][sel].numpy().astype(np.float64); m0 = x.mean(1)
                    S = R[n]
                    S["exist"].append(ex); S["tau"].append(B["tau"][sel].numpy()); S["mv"].append(mvv); S["r"].append(r)
                    S["f"].append(fq); S["gtfree"].append(gfree); S["err"].append(np.linalg.norm(m0 - gt, axis=-1)); S["nll"].append(nl)
                    et, nt, rt = [], [], []
                    for eps in EPS_LIST:
                        w = np.where(free, eps, 1.0); Ew = w.mean(1)
                        mt = (w[..., None] * x).sum(1) / w.sum(1)[:, None]
                        et.append(np.linalg.norm(mt - gt, axis=-1))
                        nt.append(nl - np.log(np.where(gfree, eps, 1.0)) + np.log(Ew))
                        rt.append(r * Ew / (r * Ew + 1 - r))
                    S["err_t"].append(np.stack(et, 1)); S["nll_t"].append(np.stack(nt, 1)); S["rt"].append(np.stack(rt, 1))
        print(f"  {tag}: {L['name']} done", flush=True)
    print(f"\n== {tag}")
    for n, S in R.items():
        S = {k: np.concatenate(v) for k, v in S.items()}
        y = S["exist"]; e = y; mv = S["mv"]
        print(f"[{n}] rows: exist {y.sum()} (moving {(y & mv).sum()}), ghost {(~y).sum()}"
              f" | GT centre in free space (false-free) {S['gtfree'][y].mean():.3f}"
              f" | belief mass in free space: exist {S['f'][y].mean():.3f}, ghost {S['f'][~y].mean():.3f}")
        for j, eps in enumerate(EPS_LIST):
            line = f"   eps {eps}: "
            for name, g in (("all", e), ("moving", e & mv), ("standing", e & ~mv)):
                line += (f"{name} ADE {S['err'][g].mean():.2f}->{S['err_t'][g, j].mean():.2f} "
                         f"NLL {np.clip(S['nll'][g], None, 50).mean():.2f}->{np.clip(S['nll_t'][g, j], None, 50).mean():.2f} | ")
            a4 = S["tau"] > 4
            line += (f"AUROC {roc_auc_score(y, S['r']):.3f}->{roc_auc_score(y, S['rt'][:, j]):.3f}"
                     f" (tau>4 {roc_auc_score(y[a4], S['r'][a4]):.3f}->{roc_auc_score(y[a4], S['rt'][a4, j]):.3f})")
            print(line)


def load(names, run_tag):
    out = {}
    for n in names:
        m = build(n); m.load_state_dict(torch.load(f"runs/{run_tag}/model_{n}_s0.pt")); out[n] = m.eval()
    return out


which = sys.argv[1] if len(sys.argv) > 1 else "val"
if which == "sanity":                                   # all annotated vehicles in the ROI: share of centres in free cells
    for L in build_nusc("val", 150, cache_dir="data/cache")[:5]:
        tot = {}
        for f, s in enumerate(L["sample"]):
            fm, og = free_map(s)
            for n in np.where((L["cls"] == 0) & L["exist"][:, f])[0]:
                key = ("det" if L["det"][n, f] else "hidden") + (" 0 pts" if L["pts"][n, f] == 0 else "")
                tot.setdefault(key, []).append(query(fm, og, L["pos"][n, f][None])[0])
            if f == 0:
                print(f"  {L['name']}: free cells within 50 m {fm[:, :200].mean():.3f}")
        print("   ", {k: f"{np.mean(v):.3f} (n {len(v)})" for k, v in tot.items()})
elif which == "val":
    logs = build_nusc("val", 150, cache_dir="data/cache")[:23]
    run(logs, load(["GRU", "BeliefMem"], "main"), "val 0-22, v006 models (held out)")
else:
    logs = build_nusc("train", 62, cache_dir="data/cache")
    ms = load(["GRU"], "v007_B3"); ms.update(load(["GRU-MDN"], "v007_BL")); ms.update(load(["BeliefMem-SCRX"], "v007_B5"))
    run(logs, ms, "train 0-61, v007 models (in-sample)")
