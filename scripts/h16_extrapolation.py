"""H16: length extrapolation. Same model, same 140 train logs, position loss on tau <= 2 s only (runs/v002_extra140)
vs the full loss (runs/v002_eff140). On hidden frames with tau >= 2 s: the NLL increase (masked - full) per model,
and the difference of increases vs BGM, with a paired log bootstrap. Also split by moving (> 1 m/s) / static.

  python scripts/h16_extrapolation.py
"""
import os
import numpy as np

RUNS = os.path.join(os.path.dirname(__file__), "..", "runs")
MODELS = ["BGM", "GRU", "Mamba", "Transformer", "KF-Decay"]


def load(tag, m):
    return dict(np.load(os.path.join(RUNS, tag, f"records_{m}_s0.npz")))


def main(n_boot=1000):
    full = {m: load("v002_eff140", m) for m in MODELS}
    cut = {m: load("v002_extra140", m) for m in MODELS}
    R = full["BGM"]
    for m in MODELS:
        for d in (full[m], cut[m]):
            assert np.array_equal(d["exist"], R["exist"]) and np.array_equal(d["det"], R["det"])
    hid = R["exist"] & ~R["det"]
    strata = {"tau 1-2 (supervised)": hid & (R["tau"] >= 1) & (R["tau"] < 2),
              "tau >= 2 (all)": hid & (R["tau"] >= 2),
              "tau >= 2, moving": hid & (R["tau"] >= 2) & (R["speed"] > 1),
              "tau >= 2, static": hid & (R["tau"] >= 2) & (R["speed"] <= 1),
              "tau 2-3": hid & (R["tau"] >= 2) & (R["tau"] < 3), "tau 3-5": hid & (R["tau"] >= 3) & (R["tau"] < 5),
              "tau >= 5": hid & (R["tau"] >= 5)}
    rng = np.random.default_rng(0)
    logs = np.unique(R["log"])
    nll = lambda d, i: np.clip(d["nll"][i], None, 50).mean()
    for name, sel in strata.items():
        idx = np.where(sel)[0]
        by = {l: idx[R["log"][idx] == l] for l in logs}
        picks = [np.concatenate([by[l] for l in rng.choice(logs, len(logs))]) for _ in range(n_boot)]
        inc = {m: (lambda i, m=m: nll(cut[m], i) - nll(full[m], i)) for m in MODELS}
        print(f"\n{name}: {len(idx)} frames")
        for m in MODELS:
            s = f"  {m:11s} NLL full {nll(full[m], idx):5.2f}  masked {nll(cut[m], idx):5.2f}  increase {inc[m](idx):+.3f}"
            s += f" [{np.percentile([inc[m](i) for i in picks], 2.5):+.3f},{np.percentile([inc[m](i) for i in picks], 97.5):+.3f}]"
            if m != "BGM":
                dd = [inc[m](i) - inc["BGM"](i) for i in picks]
                lo, hi = np.percentile(dd, [2.5, 97.5])
                s += f" | vs BGM {inc[m](idx) - inc['BGM'](idx):+.3f} [{lo:+.3f},{hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"
            print(s)


if __name__ == "__main__":
    main()
