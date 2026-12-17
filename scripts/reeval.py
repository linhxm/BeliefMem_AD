"""Re-evaluate saved checkpoints on the current val split (no training).

  python scripts/reeval.py --src v001_stage2 --tag v002_reeval --version v2
Writes runs/<tag>/records_<model>_s<seed>.npz and runs/<tag>/val_logs.json
(log names in record order, and which of them the source run was evaluated on).
"""
import argparse, glob, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

from bgm.data import build_split
from bgm.models import build
from bgm.train import predict_records

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--src_val_cache", default=None, help="cache the source run was evaluated on (to mark old logs)")
    ap.add_argument("--models", nargs="+", default=None, help="default: every checkpoint in runs/<src>")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--skip", type=int, default=0, help="e.g. --split train --skip 150: logs the source never trained on")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dataset", default="av2", choices=["av2", "nusc"], help="nusc: nuScenes scenes with CenterPoint (v005 val test)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    src, out = os.path.join(ROOT, "runs", a.src), os.path.join(ROOT, "runs", a.tag)
    os.makedirs(out, exist_ok=True)
    if a.dataset == "nusc":
        from bgm.nusc import build_nusc
        va = build_nusc(a.split, a.n, skip=a.skip, cache_dir=os.path.join(ROOT, "data", "cache"))
    else:
        va = build_split(os.path.join(ROOT, "data", "av2"), a.split, a.n, cache_dir=os.path.join(ROOT, "data", "cache"),
                         version=a.version, skip=a.skip)
    names = [L["name"] for L in va]
    old = []
    if a.src_val_cache:
        old_names = {L["name"] for L in torch.load(a.src_val_cache, weights_only=False)}
        old = [i for i, n in enumerate(names) if n in old_names]
    json.dump(dict(names=names, src=a.src, old=old), open(os.path.join(out, "val_logs.json"), "w"), indent=1)
    F = va[0]["X"].shape[-1]
    print(f"val {len(va)} logs ({len(old)} seen by {a.src}), F={F}", flush=True)
    ck = sorted(glob.glob(os.path.join(src, "model_*_s*.pt")))
    for f in ck:
        m, s = re.match(r"model_(.+)_s(\d+)\.pt", os.path.basename(f)).groups()
        if a.models and m not in a.models:
            continue
        rf = os.path.join(out, f"records_{m}_s{s}.npz")
        if os.path.exists(rf):
            print(f"skip {m} s{s} (exists)"); continue
        model = build(m, F)
        model.load_state_dict(torch.load(f, weights_only=True))
        model.eval()
        t0 = time.time()
        R = predict_records(model, va)
        np.savez_compressed(rf, **R)
        print(f"{m} s{s}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
