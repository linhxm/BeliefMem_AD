import numpy as np
from sklearn.metrics import roc_auc_score
g = dict(np.load("runs/v007_B3/records_GRU_s0.npz")); x = dict(np.load("runs/v007_B5/records_BeliefMem-SCRX_s0.npz"))
y = g["exist"]; det = g["det"]; tau = g["tau"]; log = g["log"]
def mets(sel_rows, rg, rx):
    out = []
    for r in (rg, rx):
        s = sel_rows
        m1 = ~det[s] & (tau[s] >= 1); m4 = ~det[s] & (tau[s] >= 4); hid = y[s] & ~det[s]; gh = ~y[s]; rr = r[s]
        thr = np.quantile(rr[hid], 0.10)
        out.append([roc_auc_score(y[s][m1], rr[m1]), roc_auc_score(y[s][m4], rr[m4]), (rr[gh] >= thr).mean(),
                    ((rr[m1] - y[s][m1]) ** 2).mean()])
    return np.array(out[1]) - np.array(out[0]), out
allr = np.arange(len(y)); d0, (mg, mx) = mets(allr, g["r"], x["r"])
scenes = np.unique(log); by = {l: np.where(log == l)[0] for l in scenes}; rng = np.random.default_rng(0)
D = []
for _ in range(500):
    idx = np.concatenate([by[l] for l in rng.choice(scenes, len(scenes))])
    try: D.append(mets(idx, g["r"], x["r"])[0])
    except ValueError: pass
D = np.array(D)
for i, n in enumerate(("AUROC_long", "AUROC tau>4", "ghost@R90", "Brier_long")):
    lo, hi = np.percentile(D[:, i], [2.5, 97.5])
    print(f"{n:12s} GRU {mg[i]:.3f}  SCRX {mx[i]:.3f}  diff {d0[i]:+.3f} [{lo:+.3f}; {hi:+.3f}]")
