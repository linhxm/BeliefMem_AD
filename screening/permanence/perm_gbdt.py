"""Screening step B: how much of the existence headroom (coast cv-const 0.18 -> oracle existence 0.49 mAP_unobs on dev)
does the available information close? A memoryless GBDT scores each coasted track (features: perm_lite.coast_features).
Train: tracker output on train scenes 0-599; test: dev scenes 600-699. Label: the track's GT instance is present now as a
zero-point (hidden) box; tracks whose instance is present and observable are left out of training (removed at eval).
Fixed settings (sklearn HistGradientBoosting defaults, 300 iterations), no tuning."""
import sys, pickle, numpy as np
sys.path.insert(0, "src")
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import perm_lite as P
from bgm.nusc import _rows_by_sample

meta = pickle.load(open(P.PREP + "meta.pkl", "rb")); gt = dict(np.load(P.PREP + "gt.npz"))
det = dict(np.load(P.PREP + "det_train.npz")); keep = det["score"] >= 0.1; det = {k: v[keep] for k, v in det.items()}
scenes = [s for s in meta["scenes"] if s["split"] == "train"]
g_by = _rows_by_sample(gt["sample"]); d_by = _rows_by_sample(det["sample"])


def run(scs):
    GT, PR, F, Y, O = [], [], [], [], []
    for sc in scs:
        t, ego, frames = P.scene_gt(sc, meta, gt, g_by)
        dets_f, gt_f = [], []
        for s in sc["samples"]:
            r = d_by.get(int(s), np.zeros(0, int))
            dets_f.append(dict(xy=det["xyz"][r, :2].astype(np.float64), vel=det["vel"][r].astype(np.float64),
                               score=det["score"][r].astype(np.float64), cls=det["cls"][r].astype(int)))
            r = g_by.get(int(s), np.zeros(0, int))
            gt_f.append(dict(xy=gt["xyz"][r, :2].astype(np.float64), cls=gt["cls"][r].astype(int), inst=gt["inst"][r],
                             unobs=(gt["lidar"][r] + gt["radar"][r]) == 0))
        out = P.track_scene(t, ego, dets_f, gt_f)
        GT += frames
        for f, p in enumerate(out["coast cv-const"]):
            ok = np.linalg.norm(p["xy"] - ego[f], axis=1) <= P.RANGE[p["cls"]]
            PR.append({k: a[ok] for k, a in p.items()})
            F.append(out["feat"][f][ok]); Y.append(out["lab"][f][ok]); O.append(out["obs"][f][ok])
    return GT, PR, F, Y, O


_, _, Ftr, Ytr, Otr = run(scenes[:600])
X = np.concatenate(Ftr); y = np.concatenate(Ytr); o = np.concatenate(Otr)
print(f"train coasted rows {len(y)}: hidden-present {y.mean():.3f}, observable-present {o.mean():.3f}", flush=True)
clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X[~o], y[~o])
GT, PR, F, Y, O = run(scenes[600:700])
yd = np.concatenate(Y); od = np.concatenate(O); pd_ = clf.predict_proba(np.concatenate(F))[:, 1]
print(f"dev coasted rows {len(yd)}: hidden-present {yd.mean():.3f} | AUROC (excl. observable-present):"
      f" GBDT {roc_auc_score(yd[~od], pd_[~od]):.3f}, last score {roc_auc_score(yd[~od], np.concatenate(F)[~od, 7]):.3f}")
i = 0
for p, f in zip(PR, F):
    p["score"] = pd_[i:i + len(f)]; i += len(f)
r = P.evaluate(GT, PR)
print(f"[coast GBDT] mAP_unobs {r['mAP']:.3f} | AP " + " ".join(f"{P.CLS[c]} {r['AP_c'][c]:.3f}" for c in range(7)))
for th in (0.1, 0.3):
    print(f"    score >= {th}: TPR_unobs {r[f'TPR@{th}']:.3f} FDR_unobs {r[f'FDR@{th}']:.3f} | "
          + ", ".join(f"{b} {m:.2f} (n {n})" for b, (m, n) in r[f"bins@{th}"].items()))
names = [f"cls{c}" for c in range(7)] + ["s_last", "s_max", "s_mean", "log_nd", "k", "tau", "age", "speed", "range", "n_occ",
                                         "near_same", "near_any", "rng_rad", "occ_flag"]
from sklearn.inspection import permutation_importance
Xd = np.concatenate(F)[~od][:20000]; yy = yd[~od][:20000]
imp = permutation_importance(clf, Xd, yy, scoring="roc_auc", n_repeats=3, random_state=0)
print("permutation importance (AUROC drop): " + ", ".join(f"{names[j]} {imp.importances_mean[j]:.3f}"
                                                         for j in np.argsort(-imp.importances_mean)[:10]))

# confounder check: confirmed tracks only (>= 2 detections and max score >= 0.3), the usual track-confirmation rule
Fd = np.concatenate(F); conf = (Fd[:, 10] >= np.log1p(2) - 1e-9) & (Fd[:, 8] >= 0.3)
print(f"\nconfirmed-only pool: {conf.mean():.3f} of dev coasted rows; hidden-present share {yd[conf].mean():.3f}"
      f" (all rows {yd.mean():.3f}); share of hidden-present rows kept {conf[yd].mean():.3f}")
for name, sc in (("cv-const", Fd[:, 7]), ("GBDT", pd_), ("oracle-r", yd + 1e-3 * Fd[:, 7])):
    PR2, i = [], 0
    for p, f in zip(PR, F):
        m = conf[i:i + len(f)]
        PR2.append(dict(xy=p["xy"][m], cls=p["cls"][m], score=sc[i:i + len(f)][m])); i += len(f)
    r = P.evaluate(GT, PR2)
    print(f"[confirmed {name}] mAP_unobs {r['mAP']:.3f} | AP " + " ".join(f"{P.CLS[c]} {r['AP_c'][c]:.3f}" for c in range(7))
          + f" | @0.3 TPR {r['TPR@0.3']:.3f} FDR {r['FDR@0.3']:.3f}", flush=True)
