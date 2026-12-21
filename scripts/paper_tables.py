"""Tables of the paper (val, 150 scenes, seeds 0-2): mean ± sd over seeds and paired scene-bootstrap 95% CIs of X - ref.
Records: runs/main (v006 protocol) and runs/v007_val (same protocol, v007 models).
  python scripts/paper_tables.py [--ref BeliefMem-SCRX] [--boot 300] > paper/tables.md
"""
import argparse, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bgm.evaluate import core

ROOT = os.path.join(os.path.dirname(__file__), "..", "runs")
MODELS = [("main", "KF-Decay"), ("main", "IMM-Bern"), ("main", "GRU"), ("main", "Transformer"), ("main", "Mamba"),
          ("v007_val", "GRU-D"), ("v007_val", "RKN"), ("v007_val", "GRU-MDN"), ("main", "BeliefMem"),
          ("v007_val", "BeliefMem-SCRX")]
COLS = [("ADE_long", "{:.3f}"), ("hit2_long", "{:.3f}"), ("NLL_long", "{:.3f}"), ("cov90_long", "{:.3f}"),
        ("ANEES_long", "{:.2f}"), ("AUROC", "{:.3f}"), ("AUROC_long", "{:.3f}"), ("ghost@R90", "{:.3f}"),
        ("ADE_mveh_long", "{:.2f}")]


def load(tag, m, s):
    f = os.path.join(ROOT, tag, f"records_{m}_s{s}.npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def stats(R, idx):
    lg = R["exist"][idx] & ~R["det"][idx] & (R["tau"][idx] >= 1)
    lm = ~R["det"][idx] & (R["tau"][idx] >= 1)
    e, n, r, y = R["err"][idx], np.clip(R["nll"][idx], None, 50), R["r"][idx], R["exist"][idx]
    return np.array([e[lg].mean(), n[lg].mean(), roc_auc_score(y[lm], r[lm])])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", default="BeliefMem-SCRX"); ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    recs = {m: [R for R in (load(t, m, s) for s in (0, 1, 2)) if R is not None] for t, m in MODELS}
    recs = {m: v for m, v in recs.items() if v}
    print("| Model | seeds | " + " | ".join(c for c, _ in COLS) + " |")
    print("|---|---|" + "---|" * len(COLS))
    for m, Rs in recs.items():
        C = [core(R) for R in Rs]
        cells = []
        for c, fmt in COLS:
            v = np.array([x[c] for x in C], float)
            cells.append(fmt.format(v.mean()) + (" ± " + fmt.format(v.std()) if len(v) > 1 else ""))
        print(f"| {m} | {len(Rs)} | " + " | ".join(cells) + " |")
    if a.ref not in recs:
        return
    ref = recs[a.ref]
    logs = ref[0]["log"]; scenes = np.unique(logs); by = {l: np.where(logs == l)[0] for l in scenes}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[l] for l in rng.choice(scenes, len(scenes))]) for _ in range(a.boot)]
    allr = np.arange(len(logs))
    print(f"\nX − {a.ref} (seed-averaged; 95% CI, scene bootstrap, {a.boot} draws; * = CI excludes 0)\n")
    print("| X | ΔADE_long | ΔNLL_long | ΔAUROC_long |"); print("|---|---|---|---|")
    for m, Rs in recs.items():
        if m == a.ref or len(Rs[0]["log"]) != len(logs) or not np.array_equal(Rs[0]["log"], logs):
            continue
        k = min(len(Rs), len(ref))
        d0 = np.mean([stats(Rs[i], allr) - stats(ref[i], allr) for i in range(k)], 0)
        D = np.array([np.mean([stats(Rs[i], b) - stats(ref[i], b) for i in range(k)], 0) for b in boots])
        lo, hi = np.percentile(D, [2.5, 97.5], 0)
        cell = lambda j: f"{d0[j]:+.3f} [{lo[j]:+.3f}; {hi[j]:+.3f}]" + ("*" if lo[j] > 0 or hi[j] < 0 else "")
        print(f"| {m} | {cell(0)} | {cell(1)} | {cell(2)} |")


if __name__ == "__main__":
    main()
