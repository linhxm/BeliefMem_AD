"""v007 baselines vs the scannable memory on dev fold A (seed 0): table + paired scene-bootstrap CIs (X - SCRX)."""
import sys, numpy as np
sys.path.insert(0, "src")
from bgm.evaluate import core
from sklearn.metrics import roc_auc_score

M = [("v007_B3", "GRU"), ("v007_BL", "GRU-D"), ("v007_BL", "RKN"), ("v007_B3", "BeliefMem"),
     ("v007_B5", "BeliefMem-SC"), ("v007_B5", "BeliefMem-SCR"), ("v007_B5", "BeliefMem-SCRX"), ("v007_BL", "GRU-MDN")]
R = {}
for t, m in M:
    try:
        r = dict(np.load(f"runs/{t}/records_{m}_s0.npz")); r["nll"] = np.clip(r["nll"], None, 50); R[m] = r
    except FileNotFoundError:
        pass
ref = "BeliefMem-SCRX"
g = R[ref]; y = g["exist"]; det = g["det"]; tau = g["tau"]; log = g["log"]
long_ = y & ~det & (tau >= 1); m4 = ~det & (tau >= 4)
print("| Mô hình | ADE_long | NLL_long | cov90_long | ANEES_long | AUROC_long | AUROC che > 4 s | ghost@R90 | ADE xe chạy che lâu |")
print("|---|---|---|---|---|---|---|---|---|")
for m, r in R.items():
    c = core(r)
    print(f"| {m} | {c['ADE_long']:.3f} | {c['NLL_long']:.3f} | {c['cov90_long']:.3f} | {c['ANEES_long']:.2f} | "
          f"{c['AUROC_long']:.3f} | {roc_auc_score(y[m4], r['r'][m4]):.3f} | {c['ghost@R90']:.3f} | {c['ADE_mveh_long']:.2f} |")


def stats(idx, r):
    s = np.zeros(len(y), bool); s[idx] = True
    l, a4, a1 = long_ & s, m4 & s, ~det & (tau >= 1) & s
    hid = y & ~det & s; gh = ~y & s; thr = np.quantile(r["r"][hid], 0.10)
    return np.array([r["err"][l].mean(), r["nll"][l].mean(), roc_auc_score(y[a1], r["r"][a1]),
                     roc_auc_score(y[a4], r["r"][a4]), (r["r"][gh] >= thr).mean()])


scenes = np.unique(log); by = {l: np.where(log == l)[0] for l in scenes}
rng = np.random.default_rng(0); boots = [np.concatenate([by[l] for l in rng.choice(scenes, len(scenes))]) for _ in range(300)]
print("\nX − SCRX (âm = X tốt hơn với ADE / NLL / ghost; dương = X tốt hơn với AUROC), CI 95% bootstrap theo cảnh:")
base = stats(np.arange(len(y)), g); bb = [stats(b, g) for b in boots]
for m, r in R.items():
    if m == ref:
        continue
    d = stats(np.arange(len(y)), r) - base
    D = np.array([stats(b, r) for b in boots]) - np.array(bb)
    lo, hi = np.percentile(D, [2.5, 97.5], 0)
    print(f"  {m:14s} " + "  ".join(f"{n} {d[i]:+.3f} [{lo[i]:+.3f}; {hi[i]:+.3f}]"
                                       for i, n in enumerate(("ADE", "NLL", "AUROC", "AUROC>4", "ghost"))))
