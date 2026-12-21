"""Is GRU's existence edge memory, or a readout of the current inputs? Memoryless classifier on X at the row."""
import sys, numpy as np, torch
sys.path.insert(0, "src")
from bgm.nusc import build_nusc
from bgm.train import make_batch, chunks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
def rows(logs):
    Xs, ys, ts, ds = [], [], [], []
    for L in logs:
        for idx in chunks(L, 192):
            B = make_batch(L, idx); m = B["mask"]
            Xs.append(B["X"][m].numpy()); ys.append(B["exist"][m].numpy()); ts.append(B["tau"][m].numpy()); ds.append(B["det"][m].numpy())
    return [np.concatenate(a) for a in (Xs, ys, ts, ds)]
Xt, yt, tt, dt_ = rows(build_nusc("train", 600, cache_dir="data/cache"))
Xv, yv, tv, dv = rows(build_nusc("train", 100, skip=600, cache_dir="data/cache"))
g = dict(np.load("runs/v007_B3/records_GRU_s0.npz")); assert len(g["r"]) == len(yv)
tr = ~dt_; clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(np.c_[Xt[tr], tt[tr]], yt[tr])
p = clf.predict_proba(np.c_[Xv, tv])[:, 1]
for name, sel in (("miss tau>=1", ~dv & (tv >= 1)), ("miss tau>=4", ~dv & (tv >= 4))):
    print(f"{name}: memoryless GBDT on X_t {roc_auc_score(yv[sel], p[sel]):.3f}   GRU {roc_auc_score(yv[sel], g['r'][sel]):.3f}")
# which single features carry it
for j, n in ((6, "range/ROI at anchor"), (8, "in ROI at anchor"), (3, "tau"), (12, "log ndet"), (4, "last speed")):
    sel = ~dv & (tv >= 1)
    a = roc_auc_score(yv[sel], Xv[sel, j]); print(f"  single feature {n}: AUROC {max(a, 1 - a):.3f}")
