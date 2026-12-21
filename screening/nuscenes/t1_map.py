"""T1 headroom: how much does the drivable-area map constrain the belief of hidden vehicles? (dev fold A, no training)
Map masks: nuScenes semantic prior (binary drivable surface), 0.1 m / px, px = x / 0.1, py = H - y / 0.1 (devkit MapMask).
Bayes update with the map as a prior on position: p'(x) ∝ p(x) w(x), w = eps + (1 - eps) * mask(x)."""
import sys, json, gc, numpy as np, torch
sys.path.insert(0, "src")
from PIL import Image
from bgm.nusc import build_nusc
from bgm.train import make_batch, chunks
from bgm.models import build
Image.MAX_IMAGE_PIXELS = None
NU = "data/nuscenes/"; RES = 0.1; EPS = 0.05; NS = 512
tab = lambda n: json.load(open(f"{NU}v1.0-trainval/{n}.json"))
loc_of_log = {l["token"]: l["location"] for l in tab("log")}
scene_loc = {s["name"]: loc_of_log[s["log_token"]] for s in tab("scene")}
map_of_loc = {}
for e in tab("map"):
    for t in e["log_tokens"]:
        if t in loc_of_log:
            map_of_loc[loc_of_log[t]] = NU + e["filename"]

dev = build_nusc("train", 100, skip=600, cache_dir="data/cache")
MODELS = {"GRU": "v007_B3", "GRU-MDN": "v007_BL", "BeliefMem-SCRX": "v007_B5"}
nets = {}
for n, t in MODELS.items():
    m = build(n); m.load_state_dict(torch.load(f"runs/{t}/model_{n}_s0.pt")); nets[n] = m.eval()

# rows: all GT (sanity) and hidden >= 1 s (headroom), with each model's mixture
rows = {"loc": [], "gt": [], "cls": [], "hid": [], "mv": []}
mix = {n: {"pi": [], "mu": [], "cov": [], "nll": []} for n in MODELS}
gen = torch.Generator().manual_seed(0)
from bgm.train import mix_nll, gauss_nll
with torch.no_grad():
    for L in dev:
        loc = scene_loc[L["name"]]
        for idx in chunks(L, 192):
            B = make_batch(L, idx)
            sel = B["mask"] & B["exist"]
            hid = sel & ~B["det"] & (B["tau"] >= 1)
            rows["loc"] += [loc] * int(sel.sum()); rows["gt"].append(B["gt"][sel].numpy())
            rows["cls"].append(B["cls"][:, None].expand_as(sel)[sel].numpy()); rows["hid"].append(hid[sel].numpy())
            rows["mv"].append((B["gt_vel"].norm(dim=-1) > 1.0)[sel].numpy())
            for n, m in nets.items():
                o = m(B)
                if "mix_pi" in o:
                    p, mu, c = o["mix_pi"][sel], o["mix_mu"][sel], o["mix_cov"][sel]
                    nl = mix_nll(p, mu, c, B["gt"][sel])
                else:
                    p, mu, c = torch.ones(int(sel.sum()), 1), o["mu"][sel][:, None], o["cov"][sel][:, None]
                    nl = gauss_nll(o["mu"][sel], o["cov"][sel], B["gt"][sel])
                k = p.shape[1]
                if k < 3:                                                     # pad to 3 components
                    p = torch.cat([p, torch.zeros(len(p), 3 - k)], 1)
                    mu = torch.cat([mu, mu[:, :1].expand(-1, 3 - k, -1)], 1); c = torch.cat([c, c[:, :1].expand(-1, 3 - k, -1, -1)], 1)
                mix[n]["pi"].append(p.numpy()); mix[n]["mu"].append(mu.numpy()); mix[n]["cov"].append(c.numpy()); mix[n]["nll"].append(nl.numpy())
loc = np.array(rows["loc"]); gt = np.concatenate(rows["gt"]); cls = np.concatenate(rows["cls"])
hid = np.concatenate(rows["hid"]); mv = np.concatenate(rows["mv"])
for n in mix:
    mix[n] = {k: np.concatenate(v) for k, v in mix[n].items()}

def lookup(mask, xy):
    H, W = mask.shape
    px = np.floor(xy[..., 0] / RES).astype(np.int64); py = np.floor(H - xy[..., 1] / RES).astype(np.int64)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    out = np.zeros(xy.shape[:-1], np.float32)
    out[ok] = mask[py[ok], px[ok]] > 0
    return out

on_gt = np.zeros(len(gt), np.float32)
res = {n: {"off": np.full(len(gt), np.nan), "err_t": np.full(len(gt), np.nan), "nll_t": np.full(len(gt), np.nan),
           "err": np.full(len(gt), np.nan)} for n in mix}
rng = np.random.default_rng(0)
for l in np.unique(loc):
    mask = np.asarray(Image.open(map_of_loc[l]))
    s = loc == l
    on_gt[s] = lookup(mask, gt[s])
    idx = np.where(s & hid & (cls == 0))[0]                                       # hidden vehicles
    for n, M in mix.items():
        p, mu, cov = M["pi"][idx], M["mu"][idx], M["cov"][idx]
        comp = (rng.random((len(idx), NS, 1)) > np.cumsum(p, 1)[:, None, :]).sum(-1).clip(0, 2)
        Lc = np.linalg.cholesky(cov + 1e-6 * np.eye(2))
        z = rng.standard_normal((len(idx), NS, 2))
        x = np.take_along_axis(mu, comp[..., None], 1) + np.einsum("nsij,nsj->nsi", np.take_along_axis(Lc, comp[..., None, None], 1), z)
        w = EPS + (1 - EPS) * lookup(mask, x)
        mean0 = x.mean(1); mean_t = (w[..., None] * x).sum(1) / w.sum(1)[:, None]
        wg = EPS + (1 - EPS) * on_gt[idx]
        res[n]["off"][idx] = 1 - lookup(mask, x).mean(1)
        res[n]["err"][idx] = np.linalg.norm(mean0 - gt[idx], axis=-1)
        res[n]["err_t"][idx] = np.linalg.norm(mean_t - gt[idx], axis=-1)
        res[n]["nll_t"][idx] = M["nll"][idx] - np.log(wg) + np.log(w.mean(1))
    del mask; gc.collect()

veh = cls == 0
print(f"sanity: GT vehicles on the drivable mask {on_gt[veh].mean():.3f} (all), {on_gt[veh & hid].mean():.3f} (hidden >= 1 s);"
      f" pedestrians {on_gt[cls == 1].mean():.3f}")
for grp, g in (("hidden vehicles >= 1 s", veh & hid), ("  of which moving (> 1 m/s)", veh & hid & mv), ("  of which standing", veh & hid & ~mv)):
    print(f"{grp}: n {g.sum()}")
    for n, R in res.items():
        nl0 = np.clip(mix[n]["nll"][g], None, 50).mean(); nlt = np.clip(R["nll_t"][g], None, 50).mean()
        print(f"   {n:15s} mass off-road {np.nanmean(R['off'][g]):.3f} | ADE (MC mean) {np.nanmean(R['err'][g]):.3f} -> {np.nanmean(R['err_t'][g]):.3f}"
              f" | NLL {nl0:.3f} -> {nlt:.3f}")
