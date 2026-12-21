"""Where does GRU beat BeliefMem-NRV on existence? Per-row context aligned with the B3 records."""
import sys, os, numpy as np, torch
sys.path.insert(0, "src")
from bgm.nusc import build_nusc
from bgm.train import chunks, make_batch
from sklearn.metrics import roc_auc_score
va = build_nusc("train", 100, skip=600, cache_dir="data/cache")
cols = {k: [] for k in ("annot", "inroi_anchor", "occ", "rngA", "lastspd", "cls", "track_len_seen")}
for L in va:
    for idx in chunks(L, 192):
        B = make_batch(L, idx); m = B["mask"].numpy(); fr = B["frame"].numpy()
        annot = ~np.isnan(L["pos"][idx[:, None], fr][..., 0])
        X = B["X"].numpy()
        cols["annot"].append(annot[m]); cols["inroi_anchor"].append(X[..., 8][m] > 0.5)
        cols["occ"].append(X[..., 7][m]); cols["rngA"].append(X[..., 6][m] * 50); cols["lastspd"].append(X[..., 4][m] * 10)
        cols["cls"].append(B["cls"][:, None].expand(*m.shape).numpy()[m])
        cols["track_len_seen"].append(X[..., 12][m])
C = {k: np.concatenate(v) for k, v in cols.items()}
R = {mname: dict(np.load(f"runs/{t}/records_{mname}_s0.npz")) for t, mname in (("v007_B3", "GRU"), ("v007_B3", "BeliefMem"), ("v007_B5", "BeliefMem-SC"), ("v007_B5", "BeliefMem-SCE"), ("v007_B5", "BeliefMem-SCED"), ("v007_B5", "BeliefMem-SCR"), ("v007_B5", "BeliefMem-SCEDR"), ("v007_B5", "BeliefMem-SCRX"))}
g = R["GRU"]; assert len(g["r"]) == len(C["annot"])
lm = ~g["det"] & (g["tau"] >= 1.0)
y = g["exist"]
print("long-miss rows", lm.sum(), " exist", (y & lm).sum(), " not exist", (~y & lm).sum())
neg = lm & ~y
print("  negatives: annotation ended", (neg & ~C["annot"]).sum(), " annotated but outside ROI", (neg & C["annot"]).sum())
print("  negatives with anchor outside ROI", (neg & ~C["inroi_anchor"]).sum(), " positives with anchor outside ROI", (lm & y & ~C["inroi_anchor"]).sum())
def auc(sel):
    yy = y[sel]
    if yy.all() or (~yy).all(): return "  n/a "
    return "  ".join(f"{k[-4:]:>5s} {roc_auc_score(yy, R[k]['r'][sel]):.3f}" for k in R) + f"   (n={sel.sum()}, pos={yy.mean():.2f})"
print("ALL long        ", auc(lm))
print("anchor in ROI   ", auc(lm & C["inroi_anchor"]))
print("anchor out ROI  ", auc(lm & ~C["inroi_anchor"]))
for lo, hi in ((1, 2), (2, 4), (4, 6), (6, 99)):
    print(f"tau {lo}-{hi}        ", auc(lm & (g["tau"] >= lo) & (g["tau"] < hi)))
for c, n in enumerate(("veh", "ped", "2wh")):
    print(f"class {n}       ", auc(lm & (C["cls"] == c)))
print("last speed<0.5  ", auc(lm & (C["lastspd"] < 0.5)))
print("last speed>=0.5 ", auc(lm & (C["lastspd"] >= 0.5)))
print("occluded>0.5    ", auc(lm & (C["occ"] > 0.5)))
print("not occluded    ", auc(lm & (C["occ"] <= 0.5)))
# mean r on negatives / positives
for k in R:
    print(k, "mean r: pos", R[k]["r"][lm & y].mean().round(3), " neg(annot ended)", R[k]["r"][neg & ~C["annot"]].mean().round(3),
          " neg(out ROI)", R[k]["r"][neg & C["annot"]].mean().round(3))
from scipy.stats import rankdata
print("ghost@R90 / AUROC tau>4 (criterion rows: miss & tau>=4)")
hid = g["exist"] & ~g["det"]; gh = ~g["exist"]
for k in R:
    r = R[k]["r"]; thr = np.quantile(r[hid], 0.10)
    s4 = ~g["det"] & (g["tau"] >= 4)
    print(f"  {k:15s} ghost@R90 {(r[gh] >= thr).mean():.3f}  AUROC tau>4 {roc_auc_score(y[s4], r[s4]):.3f}  mean r hidden {r[hid].mean():.3f}")
