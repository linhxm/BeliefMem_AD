"""Metrics on per-frame records, with log-level bootstrap.

Frame types (inside each track window):
  detected : exist & det
  hidden   : exist & ~det      (object present in the ROI but not detected)
  ghost    : ~exist            (object gone from the ROI; memory should let go)
"""
import numpy as np
from sklearn.metrics import roc_auc_score

CHI2_90 = 4.605  # 2 dof
TAU_BINS = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 1e9)]


def ece(p, y, bins=10):
    e = np.linspace(0, 1, bins + 1); tot = 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        s = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if s.any():
            tot += s.mean() * abs(p[s].mean() - y[s].mean())
    return tot


def core(R, sel_logs=None):
    if sel_logs is not None:
        idx = np.concatenate([np.where(R["log"] == l)[0] for l in sel_logs])
        R = {k: v[idx] for k, v in R.items()}
    hid = R["exist"] & ~R["det"]; miss = ~R["det"]; gh = ~R["exist"]
    out = {}
    out["ADE_hid"] = R["err"][hid].mean()
    out["hit2_hid"] = (R["err"][hid] < 2).mean()
    out["NLL_hid"] = np.clip(R["nll"][hid], None, 50).mean()
    out["cov90_hid"] = (R["m2"][hid] <= CHI2_90).mean()
    out["NLL_det"] = np.clip(R["nll"][R["exist"] & R["det"]], None, 50).mean()
    y = R["exist"][miss].astype(float); p = R["r"][miss]
    out["AUROC"] = roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan
    out["Brier"] = ((p - y) ** 2).mean()
    out["ECE"] = ece(p, y)
    ph = R["r"][hid]; thr = np.quantile(ph, 0.10)                  # keep 90% of hidden frames
    out["ghost@R90"] = (R["r"][gh] >= thr).mean()
    kept = R["r"][miss] >= 0.5
    out["FDR@0.5"] = (kept & (y == 0)).sum() / max(kept.sum(), 1)
    out["recall@0.5"] = (ph >= 0.5).mean()
    near = hid & (R["rng"] < 30)
    out["recall_near@0.5"] = (R["r"][near] >= 0.5).mean()
    # long occlusions (>= 1 s since the last detection): the regime that separates memories
    lg = hid & (R["tau"] >= 1.0)
    out["ADE_long"] = R["err"][lg].mean()
    out["hit2_long"] = (R["err"][lg] < 2).mean()
    out["NLL_long"] = np.clip(R["nll"][lg], None, 50).mean()
    out["cov90_long"] = (R["m2"][lg] <= CHI2_90).mean()
    lm = miss & (R["tau"] >= 1.0)
    yl = R["exist"][lm].astype(float); pl = R["r"][lm]
    out["AUROC_long"] = roc_auc_score(yl, pl) if 0 < yl.mean() < 1 else np.nan
    out["Brier_long"] = ((pl - yl) ** 2).mean()
    out["ECE_long"] = ece(pl, yl)
    out["share_long_hid"] = lg.sum() / max(hid.sum(), 1)
    # v002: calibration (ANEES: mean NEES / dof, ideal 1.0; coverage error) and moving vehicles
    out["ANEES_long"] = np.clip(R["m2"][lg], None, 1e3).mean() / 2.0
    out["cov_err_long"] = abs(out["cov90_long"] - 0.9)
    mv = lg & (R["cls"] == 0) & (R["speed"] > 1.0)
    out["n_mveh_long"] = int(mv.sum())
    out["ADE_mveh_long"] = R["err"][mv].mean() if mv.any() else np.nan
    out["hit2_mveh_long"] = (R["err"][mv] < 2).mean() if mv.any() else np.nan
    out["NLL_mveh_long"] = np.clip(R["nll"][mv], None, 50).mean() if mv.any() else np.nan
    out["cov90_mveh_long"] = (R["m2"][mv] <= CHI2_90).mean() if mv.any() else np.nan
    return out


def strata(R):
    hid = R["exist"] & ~R["det"]
    rows = []
    for c, cn in enumerate(["vehicle", "pedestrian", "cyclist"]):
        for mv in (False, True):
            for lo, hi in TAU_BINS:
                s = hid & (R["cls"] == c) & ((R["speed"] > 1.0) == mv) & (R["tau"] >= lo) & (R["tau"] < hi)
                if s.sum() < 20:
                    continue
                rows.append(dict(cls=cn, moving=mv, tau=f"{lo}-{hi if hi < 1e8 else 'inf'}", n=int(s.sum()),
                                 ADE=R["err"][s].mean(), hit2=(R["err"][s] < 2).mean(),
                                 NLL=np.clip(R["nll"][s], None, 50).mean(), cov90=(R["m2"][s] <= CHI2_90).mean(),
                                 r_mean=R["r"][s].mean()))
    return rows


def bootstrap(Rs, names, n_boot=300, seed=0, ref=None):
    """Rs: {model: records} (same frames, same order). Returns point estimates, 95% CIs
    and, if ref is given, paired differences model - ref with CIs."""
    logs = np.unique(Rs[names[0]]["log"])
    rng = np.random.default_rng(seed)
    point = {m: core(Rs[m]) for m in names}
    samples = {m: [] for m in names}
    by_log = {m: {l: np.where(Rs[m]["log"] == l)[0] for l in logs} for m in names[:1]}
    for b in range(n_boot):
        pick = rng.choice(logs, len(logs), replace=True)
        idx = np.concatenate([by_log[names[0]][l] for l in pick])
        for m in names:
            R = {k: v[idx] for k, v in Rs[m].items()}
            samples[m].append(core(R))
    res = {}
    for m in names:
        res[m] = {}
        for k in point[m]:
            arr = np.array([s[k] for s in samples[m]])
            res[m][k] = (point[m][k], np.nanpercentile(arr, 2.5), np.nanpercentile(arr, 97.5))
            if ref is not None and m != ref:
                diff = arr - np.array([s[k] for s in samples[ref]])
                res[m][k + "_diff"] = (point[m][k] - point[ref][k], np.nanpercentile(diff, 2.5),
                                       np.nanpercentile(diff, 97.5))
    return res
