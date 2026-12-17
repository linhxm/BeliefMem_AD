"""v005 G1 (leave one city out): models trained on one city's train scenes, scored on the val scenes of each city.

Reads runs/v005_g1_<train city>/records_<model>_s0.npz (val = all 150 val scenes, run.py order) and, as the
"trained on both cities" reference, runs/v005_val. Frames hidden >= 1 s. Scene-bootstrap CIs (1000) of BGM3 - X.
H36: in both cross-city directions BGM3's ADE_long is not worse than GRU's. H36b: BGM3 drops less than GRU when
the test city differs from the training city (drop = cross-city ADE - same-city ADE on the same test scenes).
  .venv/Scripts/python scripts/g1_city.py
"""
import os, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from bgm.nusc import scene_city

MODELS = ["KF-Decay", "GRU", "BGM-robust-beta", "BGM3"]


def load(tag):
    return {m: dict(np.load(os.path.join(ROOT, "runs", tag, f"records_{m}_s0.npz"))) for m in MODELS
            if os.path.exists(os.path.join(ROOT, "runs", tag, f"records_{m}_s0.npz"))}


def main():
    names = [L["name"] for L in torch.load(os.path.join(ROOT, "data", "cache", "nusc_val_150.pt"), weights_only=False)]
    sc = scene_city(); city_of = np.array([sc[n] for n in names])
    runs = {"boston": load("v005_g1_boston"), "singapore": load("v005_g1_singapore"), "both": load("v005_val")}
    rng = np.random.default_rng(0)
    res = {}
    for test in ("boston", "singapore"):
        logs = np.where(city_of == test)[0]
        boots = [rng.choice(logs, len(logs)) for _ in range(1000)]
        print(f"\n===== test scenes: {test} ({len(logs)} val scenes)")
        for train in ("boston", "singapore", "both"):
            R = runs[train]
            if "BGM3" not in R or "GRU" not in R:
                print(f"  train {train}: not available yet"); continue
            g = R["GRU"]; sel = g["exist"] & ~g["det"] & (g["tau"] >= 1.0) & np.isin(g["log"], logs)
            tag = "same city" if train == test else ("cross city" if train != "both" else "both cities")
            per = {m: np.array([[R[m]["err"][sel & (g["log"] == s)].sum(), R[m]["nll"][sel & (g["log"] == s)].sum(),
                                 (sel & (g["log"] == s)).sum()] for s in range(len(names))]) for m in R}
            line = f"  train {train:9s} ({tag:11s}) n={sel.sum():5d} | " + " | ".join(
                f"{m} ADE {R[m]['err'][sel].mean():.2f} NLL {R[m]['nll'][sel].mean():.2f}" for m in R)
            print(line)
            for ref in [m for m in R if m != "BGM3"]:
                d = lambda idx, j: (per["BGM3"][idx, j].sum() - per[ref][idx, j].sum()) / max(per[ref][idx, 2].sum(), 1)
                pa = d(logs, 0); bs = np.percentile([d(b, 0) for b in boots], [2.5, 97.5])
                pn = d(logs, 1); bn = np.percentile([d(b, 1) for b in boots], [2.5, 97.5])
                print(f"      BGM3 - {ref:15s} dADE {pa:+.3f} [{bs[0]:+.3f}, {bs[1]:+.3f}]   dNLL {pn:+.3f} [{bn[0]:+.3f}, {bn[1]:+.3f}]")
            res[(test, train)] = {m: R[m]["err"][sel].mean() for m in R}
    print("\n===== H36b: drop of ADE_long when the test city is not the training city (cross - same, same test scenes)")
    for test in ("boston", "singapore"):
        other = "singapore" if test == "boston" else "boston"
        if (test, test) in res and (test, other) in res:
            print(f"  test {test}: " + " | ".join(f"{m} {res[(test, other)][m] - res[(test, test)][m]:+.2f}" for m in MODELS
                                                 if m in res[(test, test)] and m in res[(test, other)]))


if __name__ == "__main__":
    main()
