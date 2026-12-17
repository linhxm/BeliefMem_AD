"""Score saved checkpoints on nuScenes val (or any block of scenes) without training.

  python scripts/reeval.py --src main --tag main_city --models BeliefMem GRU --seeds 0 1 2
Reads runs/<src>/model_<model>_s<seed>.pt, writes runs/<tag>/records_<model>_s<seed>.npz (with track / frame ids)
and runs/<tag>/eval_scenes.json.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

from bgm.nusc import build_nusc
from bgm.models import build
from bgm.train import predict_records

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    src, out = os.path.join(ROOT, "runs", a.src), os.path.join(ROOT, "runs", a.tag)
    os.makedirs(out, exist_ok=True)
    va = build_nusc(a.split, a.n, skip=a.skip, cache_dir=os.path.join(ROOT, "data", "cache"))
    json.dump([L["name"] for L in va], open(os.path.join(out, "eval_scenes.json"), "w"))
    F = va[0]["X"].shape[-1]
    for m in a.models:
        for s in a.seeds:
            rf = os.path.join(out, f"records_{m}_s{s}.npz")
            if os.path.exists(rf):
                print(f"skip {m} s{s} (exists)"); continue
            model = build(m, F)
            model.load_state_dict(torch.load(os.path.join(src, f"model_{m}_s{s}.pt"), weights_only=True))
            model.eval()
            t0 = time.time()
            with torch.no_grad():
                np.savez_compressed(rf, **predict_records(model, va, ids=True))
            print(f"{m} s{s}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
