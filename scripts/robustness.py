"""Inference-time robustness and cost of the trained main-comparison models (no retraining).

Degraded detector on the val scenes, applied to the saved models of runs/main:
  drop p   every detection after a track's first one is removed with probability p (z, vz, score, zrad -> 0,
           as for a frame with no detection at all); the track windows stay the same
  jitter s Gaussian noise of s metres added to every detected position
The features are rebuilt from the degraded detections (bgm.data.cv_features). The perturbation depends only on
(p or s, --pert_seed), so all models see the same degraded data. Records go to runs/robust/<cond>/.
Scored on the rows hidden >= 1 s in the clean data (the same rows for every condition; the row order does not change
because the track windows do not), plus AUROC on the frames missed under degradation.
Also: parameters and CPU time per track-frame (1 thread, batch of 192 tracks).
  .venv/Scripts/python scripts/robustness.py --seeds 0 1 2
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

from bgm.nusc import build_nusc
from bgm.data import cv_features
from bgm.models import build
from bgm.train import predict_records, make_batch
from bgm.evaluate import core, CHI2_90

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS = ["KF-Decay", "IMM-Bern", "GRU", "Transformer", "Mamba", "BGM-robust-beta", "BeliefMem"]
CONDS = ["drop0.25", "drop0.5", "jitter0.5", "jitter1.0"]


def degrade(L, cond, seed):
    L = dict(L); rng = np.random.default_rng(seed)
    det = L["det"].copy()
    if cond.startswith("drop"):
        first = np.zeros_like(det); first[np.arange(len(det)), L["start"]] = True
        gone = det & ~first & (rng.random(det.shape) < float(cond[4:]))
        det[gone] = False
        for k in ("z", "vz", "score", "pdet", "zrad"):
            L[k] = L[k].copy(); L[k][gone] = 0
    else:
        L["z"] = L["z"] + np.where(det[..., None], rng.normal(0, float(cond[6:]), L["z"].shape), 0).astype(np.float32)
    L["det"] = det
    return cv_features(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--conds", nargs="+", default=CONDS)
    ap.add_argument("--pert_seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    src = os.path.join(ROOT, "runs", "main")
    va = build_nusc("val", 150, cache_dir=os.path.join(ROOT, "data", "cache"))
    F = va[0]["X"].shape[-1]
    clean = np.load(os.path.join(src, "records_KF-Decay_s0.npz"))
    lg = clean["exist"] & ~clean["det"] & (clean["tau"] >= 1.0)          # same for every model: data only
    summary = {}
    for cond in a.conds:
        out = os.path.join(ROOT, "runs", "robust", cond); os.makedirs(out, exist_ok=True)
        vd = [degrade(L, cond, a.pert_seed + li) for li, L in enumerate(va)]
        for m in a.models:
            for s in a.seeds:
                f = os.path.join(out, f"records_{m}_s{s}.npz"); w = os.path.join(src, f"model_{m}_s{s}.pt")
                if not os.path.exists(w):
                    continue
                if not os.path.exists(f):
                    model = build(m, F); model.load_state_dict(torch.load(w)); model.eval()
                    with torch.no_grad():
                        np.savez_compressed(f, **predict_records(model, vd, ids=True))
                r = dict(np.load(f)); assert len(r["err"]) == len(lg)
                summary.setdefault(cond, {}).setdefault(m, {})[s] = dict(
                    ADE_long=float(r["err"][lg].mean()), NLL_long=float(np.clip(r["nll"][lg], None, 50).mean()),
                    cov90_long=float((r["m2"][lg] <= CHI2_90).mean()), AUROC=float(core(r)["AUROC"]))
                print(cond, m, s, summary[cond][m][s], flush=True)
    # cost: one thread, the 192 tracks of the largest val scene, whole window
    torch.set_num_threads(1)
    L = max(va, key=lambda L: len(L["start"])); idx = np.arange(min(192, len(L["start"])))
    B = make_batch(L, idx); n = int(B["mask"].sum())
    cost = {}
    for m in a.models:
        w = os.path.join(src, f"model_{m}_s0.pt")
        model = build(m, F)
        if os.path.exists(w):
            model.load_state_dict(torch.load(w))
        model.eval()
        with torch.no_grad():
            model(B); t = time.perf_counter()
            for _ in range(3):
                model(B)
        cost[m] = dict(params=sum(p.numel() for p in model.parameters()), us_per_track_frame=(time.perf_counter() - t) / 3 / n * 1e6)
        print(m, cost[m], flush=True)
    json.dump(dict(metrics=summary, cost=cost), open(os.path.join(ROOT, "runs", "robust", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
