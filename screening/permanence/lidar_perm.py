"""Feasibility (a), question 2: does raw LiDAR at a coasted track's position separate 'hidden real object' from 'ghost'
where detection-level features could not (GBDT 0.11 mAP_unobs, v007 step 21)? No training of deep models.
Scenes with LiDAR on disk (blob part 1): train 0-61, val 0-22. Tracker, labels and evaluation: perm_lite.py.
LiDAR features at the predicted position (radius = class radius), from the key-frame LIDAR_TOP sweep, heights above the
local ground (lowest return per 2 deg x 2 m polar cell, forward-filled), obstacle points = 0.3-2.5 m above ground:
  n_pts     : obstacle points within the radius
  free_frac : share of 9 footprint samples in ray-traced free space (t2_free.py map: band 0.4-1.4 m)
  occ_frac  : share of the azimuth bins spanned by the footprint where an obstacle return is closer than range - radius
  gap       : (closest obstacle return over the spanned bins) - (range - radius), clipped to [-20, 20]
GBDT (sklearn HistGradientBoosting, 300 iterations, defaults) trained on train 0-40, tested on train 41-61 + val 0-22,
with and without the LiDAR features. Criterion fixed before running: with-LiDAR mAP_unobs >= 0.30 or >= +0.10 over
without-LiDAR, on the test scenes."""
import sys, os, pickle, numpy as np
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import perm_lite as P
from bgm.nusc import _rows_by_sample

LID = "data/nuscenes/lidar_p1/"
NA, DR, NR, GA, GR = 1440, 0.25, 280, 8, 2.0
meta = pickle.load(open(P.PREP + "meta.pkl", "rb")); IX = pickle.load(open("data/cache/lidar_index.pkl", "rb"))
gt = dict(np.load(P.PREP + "gt.npz")); g_by = _rows_by_sample(gt["sample"])


def quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def lidar_scene_frame(sample_idx):
    e = IX[meta["sample_token"][sample_idx]]
    p = np.fromfile(LID + e["file"], np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    Rc, tc = quat(e["cs"][1]), np.array(e["cs"][0]); Re, te = quat(e["ego"][1]), np.array(e["ego"][0])
    pe = p @ Rc.T + tc; pg = pe @ Re.T + te; og = (Re @ tc + te)[:2]
    d = pg[:, :2] - og; rho = np.hypot(d[:, 0], d[:, 1]); h0, h = tc[2], pe[:, 2]
    a = ((np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)) / (2 * np.pi) * NA).astype(np.int64) % NA
    NG = int(NR * DR / GR); ga, gr = a // GA, np.minimum((rho / GR).astype(np.int64), NG - 1)
    G = np.full((NA // GA, NG), np.inf); np.minimum.at(G, (ga, gr), h)
    for j in range(NG):
        G[:, j] = np.where(np.isfinite(G[:, j]), G[:, j], G[:, j - 1] if j else 0.0)
    hg = h - G[ga, gr]
    obs = (hg >= 0.3) & (hg <= 2.5) & (rho > 3.0)
    Robs = np.full(NA, np.inf); np.minimum.at(Robs, a[obs], rho[obs])
    # free map (t2_free.py): descending rays through the 0.4-1.4 m band above local ground, until 0.5 m before the return
    ok = (rho > 3.0) & (h < h0)
    a2, r2, h2 = a[ok], rho[ok], h[ok]
    nb = np.floor((r2 - 0.5) / DR).clip(0, NR).astype(np.int64)
    pi = np.repeat(np.arange(len(nb)), nb); ri = np.arange(nb.sum()) - np.repeat(np.cumsum(nb) - nb, nb)
    rr = (ri + 0.5) * DR
    hh = h0 + rr / r2[pi] * (h2[pi] - h0) - G[a2[pi] // GA, np.minimum((rr / GR).astype(np.int64), NG - 1)]
    k = (hh >= 0.4) & (hh <= 1.4)
    Fm = np.zeros((NA, NR), bool); Fm[a2[pi[k]], ri[k]] = True
    return dict(og=og, tree=cKDTree(pg[obs, :2]) if obs.any() else None, Robs=Robs, F=Fm)


OFF = np.array([[0, 0]] + [[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)])


def lidar_feats(L, xy, rad):
    n = len(xy)
    if n == 0:
        return np.zeros((0, 4))
    npts = np.array([len(L["tree"].query_ball_point(x, r)) for x, r in zip(xy, rad)]) if L["tree"] is not None else np.zeros(n)
    s = xy[:, None] + OFF[None] * (0.7 * rad)[:, None, None]
    d = s - L["og"]; rr = np.hypot(d[..., 0], d[..., 1])
    a = ((np.arctan2(d[..., 1], d[..., 0]) % (2 * np.pi)) / (2 * np.pi) * NA).astype(np.int64) % NA
    i = np.floor(rr / DR).astype(np.int64); inside = i < NR
    fr = np.zeros(s.shape[:2], bool); fr[inside] = L["F"][a[inside], i[inside]]
    rng = rr[:, 0]; half = np.arctan2(rad, np.maximum(rng, 1e-3)); c = a[:, 0]
    w = np.ceil(half / (2 * np.pi) * NA).astype(int)
    occ = np.zeros(n); gap = np.zeros(n)
    for k in range(n):
        bins = (c[k] + np.arange(-w[k], w[k] + 1)) % NA
        R = L["Robs"][bins]
        occ[k] = np.mean(R < rng[k] - rad[k]); gap[k] = np.clip(np.min(R) - (rng[k] - rad[k]), -20, 20)
    return np.c_[np.log1p(npts), fr.mean(1), occ, gap]


det = {sp: dict(np.load(P.PREP + f"det_{sp}.npz")) for sp in ("train", "val")}
det = {sp: {k: v[d["score"] >= 0.1] for k, v in d.items()} for sp, d in det.items()}
d_by = {sp: _rows_by_sample(det[sp]["sample"]) for sp in det}


def run(split, scs):
    GT, PR, F, LF, Y, O = [], [], [], [], [], []
    for sc in scs:
        t, ego, frames = P.scene_gt(sc, meta, gt, g_by)
        dets_f, gt_f = [], []
        for s in sc["samples"]:
            r = d_by[split].get(int(s), np.zeros(0, int)); D = det[split]
            dets_f.append(dict(xy=D["xyz"][r, :2].astype(np.float64), vel=D["vel"][r].astype(np.float64),
                               score=D["score"][r].astype(np.float64), cls=D["cls"][r].astype(int)))
            r = g_by.get(int(s), np.zeros(0, int))
            gt_f.append(dict(xy=gt["xyz"][r, :2].astype(np.float64), cls=gt["cls"][r].astype(int), inst=gt["inst"][r],
                             unobs=(gt["lidar"][r] + gt["radar"][r]) == 0))
        out = P.track_scene(t, ego, dets_f, gt_f)
        GT += frames
        for f, p in enumerate(out["coast cv-const"]):
            ok = np.linalg.norm(p["xy"] - ego[f], axis=1) <= P.RANGE[p["cls"]]
            p = {k: a[ok] for k, a in p.items()}; PR.append(p)
            F.append(out["feat"][f][ok]); Y.append(out["lab"][f][ok]); O.append(out["obs"][f][ok])
            LF.append(lidar_feats(lidar_scene_frame(sc["samples"][f]), p["xy"], P.RAD[p["cls"]]))
        print(f"  {split} {sc['name']} done", flush=True)
    return GT, PR, F, LF, Y, O


tr = [s for s in meta["scenes"] if s["split"] == "train"]; va = [s for s in meta["scenes"] if s["split"] == "val"]
A = run("train", tr[:41])
B1 = run("train", tr[41:62]); B2 = run("val", va[:23])
B = tuple(b1 + b2 for b1, b2 in zip(B1, B2))
cat = lambda x: np.concatenate(x)
Xb, Xl, y, o = cat(A[2]), cat(A[3]), cat(A[4]), cat(A[5])
Tb, Tl, ty, to = cat(B[2]), cat(B[3]), cat(B[4]), cat(B[5])
print(f"train rows {len(y)} (hidden {y.mean():.4f}), test rows {len(ty)} (hidden {ty.mean():.4f})")
m = ~to
print("LiDAR feature means on test, hidden vs ghost (n_pts, free_frac, occ_frac, gap): "
      f"{np.round(Tl[ty & m].mean(0), 3)} vs {np.round(Tl[~ty & m].mean(0), 3)}")
res = {}
for name, Xtr, Xte in (("GBDT base", Xb, Tb), ("GBDT + LiDAR", np.c_[Xb, Xl], np.c_[Tb, Tl]), ("LiDAR only", Xl, Tl)):
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr[~o], y[~o])
    res[name] = clf.predict_proba(Xte)[:, 1]
    print(f"{name:13s} AUROC {roc_auc_score(ty[m], res[name][m]):.4f}", flush=True)
res["cv-const"] = Tb[:, 7]; res["oracle-r"] = ty + 1e-3 * Tb[:, 7]
for name, sc in res.items():
    PR2, i = [], 0
    for p in B[1]:
        n = len(p["score"]); PR2.append(dict(xy=p["xy"], cls=p["cls"], score=sc[i:i + n])); i += n
    r = P.evaluate(B[0], PR2)
    print(f"[test {name}] mAP_unobs {r['mAP']:.3f} | AP " + " ".join(f"{P.CLS[c]} {r['AP_c'][c]:.3f}" for c in range(7))
          + f" | @0.3 TPR {r['TPR@0.3']:.3f} FDR {r['FDR@0.3']:.3f}", flush=True)
