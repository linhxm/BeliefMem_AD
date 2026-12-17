"""Aggregate runs/<tag>: tables (markdown) + figures.

  python scripts/report.py --tag v001
Writes runs/<tag>/report.md, runs/<tag>/metrics_boot_s0.json and runs/<tag>/fig_*.png
"""
import argparse, glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bgm.evaluate import core, strata, bootstrap, CHI2_90

ORDER = ["KF-T", "KF-Decay", "BF-Const", "BF-Vis", "GRU", "Transformer", "Mamba",
         "GRU-pure", "Transformer-pure", "Mamba-pure", "Hybrid(KF+GRU)", "BGM", "BGM-noNeg", "BGM-meanPD",
         "BGM-noVisPD", "BGM-noCtx", "BGM-Decay",
         "BF-VisL", "BGM-L", "BGM-M", "BGM-LM", "BGM-LM-noNeg", "BGM-LM-meanPD", "BGM-LM-noVisPD",
         "BGM-LM-Decay", "BGM-LM-noCtx",
         "BGM-motionNoCtx", "BGM-noAccel", "BGM-robust", "BGM-robust-beta", "BGM-mix", "BGM-qcap", "BGM3", "BGM3-noS", "BGM3-fixPi", "BGM3-noPartial", "BGM3-noCal", "BGM-LM-motionNoCtx", "BGM-LM-negCov", "BGM-LM-negGate", "BGM-LM-constQ", "BGM-LM-noAccel"]
MAIN = ["ADE_long", "hit2_long", "NLL_long", "cov90_long", "Brier", "ECE", "AUROC", "ghost@R90",
        "Brier_long", "ECE_long", "recall_near@0.5", "NLL_det",
        "ANEES_long", "cov_err_long", "ADE_mveh_long", "hit2_mveh_long", "NLL_mveh_long", "cov90_mveh_long"]
LOWER = {"ADE_long", "NLL_long", "Brier", "ECE", "ghost@R90", "Brier_long", "ECE_long", "NLL_det",
         "cov_err_long", "ADE_mveh_long", "NLL_mveh_long"}


def load(out):
    R = {}
    for f in glob.glob(os.path.join(out, "records_*_s*.npz")):
        m, s = re.match(r"records_(.+)_s(\d+)\.npz", os.path.basename(f)).groups()
        R.setdefault(m, {})[int(s)] = dict(np.load(f))
    # Hybrid baseline built post hoc: Kalman position/covariance (KF-Decay) + GRU existence.
    # Answers "is BGM just a Kalman filter glued to a learned existence head?"
    if "KF-Decay" in R and "GRU" in R:
        for s in set(R["KF-Decay"]) & set(R["GRU"]):
            a, b = R["KF-Decay"][s], R["GRU"][s]
            assert np.array_equal(a["exist"], b["exist"]) and np.array_equal(a["det"], b["det"]), "record order mismatch"
            R.setdefault("Hybrid(KF+GRU)", {})[s] = dict(a, r=b["r"])
    return R


def fmt(v, k):
    return f"{v:.3f}" if k not in ("ADE_long", "NLL_long", "NLL_det") else f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="v001"); ap.add_argument("--n_boot", type=int, default=300)
    ap.add_argument("--ref", default=None, help="reference model of the paired table (default BGM-LM or BGM)")
    a = ap.parse_args()
    out = os.path.join(os.path.dirname(__file__), "..", "runs", a.tag)
    R = load(out)
    models = [m for m in ORDER if m in R]
    params = json.load(open(os.path.join(out, "params.json"))) if os.path.exists(os.path.join(out, "params.json")) else {}
    lines = [f"# Report {a.tag}", "", f"models: {', '.join(f'{m} (seeds {sorted(R[m])})' for m in models)}", ""]

    # 1) mean +- sd over seeds
    lines += ["## 1. Main metrics (mean ± sd over available seeds; val 150 logs)", "",
              "| model | params | seeds | " + " | ".join(MAIN) + " |", "|" + "---|" * (len(MAIN) + 3)]
    cm = {}
    for m in models:
        cs = [core(R[m][s]) for s in sorted(R[m])]
        cm[m] = {k: (np.mean([c[k] for c in cs]), np.std([c[k] for c in cs])) for k in MAIN}
    TARGET = {"cov90_long": 0.9, "cov90_mveh_long": 0.9, "ANEES_long": 1.0}   # best = closest to target
    def score(k, v):
        return abs(v - TARGET[k]) if k in TARGET else (v if k in LOWER else -v)
    best = {k: min(score(k, cm[m][k][0]) for m in models if np.isfinite(cm[m][k][0])) for k in MAIN}
    for m in models:
        cells = []
        for k in MAIN:
            mu, sd = cm[m][k]
            c = fmt(mu, k) + (f"±{sd:.3f}" if len(R[m]) > 1 else "")
            cells.append(f"**{c}**" if np.isfinite(mu) and abs(score(k, mu) - best[k]) < 1e-9 else c)
        lines.append(f"| {m} | {params.get(m, '')} | {len(R[m])} | " + " | ".join(cells) + " |")
    lines += ["", "Lower is better: " + ", ".join(sorted(LOWER)) + "; cov90 best = closest to 0.9, ANEES best = closest to 1. "
              "`_long` = hidden frames >= 1 s after the last detection; `_mveh` = moving vehicles (> 1 m/s).", ""]

    # 2) bootstrap CIs + paired diffs vs BGM on seed 0
    s0 = [m for m in models if 0 in R[m]]
    ref = a.ref or ("BGM-LM" if "BGM-LM" in s0 else "BGM")
    if ref in s0:
        boot = bootstrap({m: R[m][0] for m in s0}, s0, n_boot=a.n_boot, ref=ref)
        json.dump(boot, open(os.path.join(out, "metrics_boot_s0.json"), "w"), indent=1, default=float)
        keys = ["NLL_long", "cov90_long", "Brier", "ECE", "ghost@R90", "AUROC", "NLL_mveh_long"]
        lines += [f"## 2. Seed 0: paired difference vs {ref} (model − {ref}), 95% log-bootstrap CI", "",
                  "| model | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for m in s0:
            if m == ref:
                continue
            cells = []
            for k in keys:
                d, lo, hi = boot[m][k + "_diff"]
                sig = "" if lo <= 0 <= hi else ("*")
                cells.append(f"{d:+.3f} [{lo:+.3f},{hi:+.3f}]{sig}")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines += ["", "`*` = CI excludes 0.", ""]

    # 3) strata for main models (seed 0)
    show = [m for m in ("KF-Decay", "BF-Vis", "BF-VisL", "GRU", "Mamba", "Mamba-pure", "BGM", "BGM-LM") if m in s0]
    lines += ["## 3. Hidden frames by class / motion / time since last detection (seed 0): hit@2m · cov90 · mean r", ""]
    st = {m: {(r["cls"], r["moving"], r["tau"]): r for r in strata(R[m][0])} for m in show}
    keys = sorted(set().union(*[set(v) for v in st.values()]), key=lambda x: (x[0], x[1], float(x[2].split("-")[0])))
    lines += ["| class | moving | tau (s) | n | " + " | ".join(show) + " |", "|" + "---|" * (len(show) + 4)]
    for key in keys:
        n = next(st[m][key]["n"] for m in show if key in st[m])
        cells = [f"{st[m][key]['hit2']:.2f}·{st[m][key]['cov90']:.2f}·{st[m][key]['r_mean']:.2f}" if key in st[m] else "" for m in show]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {n} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write("\n".join(lines))

    # figures
    bins = np.array([0, 0.3, 0.6, 1, 1.5, 2, 3, 4, 5, 7, 10])
    mid = 0.5 * (bins[1:] + bins[:-1])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for m in show:
        r = R[m][0]; hid = r["exist"] & ~r["det"] & (r["speed"] > 1)
        h2, cv, nl = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = hid & (r["tau"] >= lo) & (r["tau"] < hi)
            h2.append((r["err"][s] < 2).mean() if s.sum() > 20 else np.nan)
            cv.append((r["m2"][s] <= CHI2_90).mean() if s.sum() > 20 else np.nan)
            nl.append(np.clip(r["nll"][s], None, 50).mean() if s.sum() > 20 else np.nan)
        ax[0].plot(mid, h2, "o-", label=m); ax[1].plot(mid, cv, "o-", label=m); ax[2].plot(mid, nl, "o-", label=m)
    ax[0].set_title("moving hidden: hit@2m"); ax[1].set_title("moving hidden: 90% coverage"); ax[1].axhline(0.9, c="k", ls=":")
    ax[2].set_title("moving hidden: NLL"); [x.set_xlabel("time since last detection (s)") for x in ax]; ax[0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_position_vs_tau.png"), dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in show:
        r = R[m][0]; miss = ~r["det"]
        for lab, sel, ls in (("exists", r["exist"] & miss, "-"), ("gone", ~r["exist"], "--")):
            mu = [r["r"][sel & (r["tau"] >= lo) & (r["tau"] < hi)].mean() if (sel & (r["tau"] >= lo) & (r["tau"] < hi)).sum() > 20 else np.nan
                  for lo, hi in zip(bins[:-1], bins[1:])]
            ax[0].plot(mid, mu, ls, label=f"{m} ({lab})")
        p, y = r["r"][miss], r["exist"][miss]
        e = np.linspace(0, 1, 11); xs, ys = [], []
        for lo, hi in zip(e[:-1], e[1:]):
            s = (p >= lo) & (p < hi)
            if s.sum() > 50:
                xs.append(p[s].mean()); ys.append(y[s].mean())
        ax[1].plot(xs, ys, "o-", label=m)
    ax[0].set_title("mean r on miss frames: exists (solid) vs gone (dashed)"); ax[0].set_xlabel("time since last detection (s)")
    ax[0].legend(fontsize=6); ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_title("reliability (miss frames)"); ax[1].legend(fontsize=7)
    ax[1].set_xlabel("predicted r"); ax[1].set_ylabel("observed frequency")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_existence.png"), dpi=130)
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
