"""v002 GĐ2: run trackers (no oracle association) with saved checkpoints and score them.

  python scripts/run_tracker.py --src v002_A --tag v002_track --models BGM-LM-negGate BGM-LM KF-Decay KF-Immortal --lams 0 5
Evaluates on the dev split (train logs after --train_logs). KF-Immortal = the KF-Decay checkpoint, never deleting tracks.
Writes runs/<tag>/perlog_<model>_lam<l>.pkl and runs/<tag>/metrics.json (point + 95% CI, paired diffs vs --ref).
"""
import argparse, json, os, pickle, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

from bgm.data import build_split
from bgm.models import build
from bgm.tracker import Tracker, make_detections
from bgm.track_metrics import eval_log, bootstrap

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="v002_A"); ap.add_argument("--tag", default="v002_track")
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--ref", default="KF-Decay")
    ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 5.0])
    ap.add_argument("--version", default="v2"); ap.add_argument("--train_logs", type=int, default=200)
    ap.add_argument("--dev_logs", type=int, default=100); ap.add_argument("--n_boot", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = os.path.join(ROOT, "runs", a.tag); os.makedirs(out, exist_ok=True)
    logs = build_split(os.path.join(ROOT, "data", "av2"), "train", a.dev_logs, cache_dir=os.path.join(ROOT, "data", "cache"),
                       version=a.version, skip=a.train_logs)
    F = logs[0]["X"].shape[-1]
    print(f"dev {len(logs)} logs", flush=True)
    for lam in a.lams:
        dets = [make_detections(L, lam=lam, seed=0) for L in logs]
        for name in a.models:
            f = os.path.join(out, f"perlog_{name}_lam{lam:g}.pkl")
            if os.path.exists(f):
                print(f"skip {name} lam {lam:g} (exists)", flush=True); continue
            base = "KF-Decay" if name == "KF-Immortal" else name
            m = build(base, F)
            m.load_state_dict(torch.load(os.path.join(ROOT, "runs", a.src, f"model_{base}_s0.pt"), weights_only=True))
            tr = Tracker(m, lam=lam, immortal=(name == "KF-Immortal"))
            t0 = time.time(); res = []
            for L, D in zip(logs, dets):
                res.append(eval_log(L, tr.run(L, D)))
            pickle.dump(res, open(f, "wb"))
            print(f"{name} lam {lam:g}: {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for lam in a.lams:
        per = {m: pickle.load(open(os.path.join(out, f"perlog_{m}_lam{lam:g}.pkl"), "rb")) for m in a.models}
        summary[f"lam{lam:g}"] = bootstrap(per, a.models, a.ref, n_boot=a.n_boot)
        print(f"\n== clutter lambda = {lam:g} per frame (dev {len(logs)} logs; paired diff vs {a.ref})")
        for m in a.models:
            s = summary[f"lam{lam:g}"][m]
            row = "  ".join(f"{k} {s[k][0]:.3f}" + (f" ({s[k + '_diff'][0]:+.3f} [{s[k + '_diff'][1]:+.3f},{s[k + '_diff'][2]:+.3f}])"
                                                     if k + "_diff" in s else "")
                            for k in ("HOTA", "AssA", "AMOTA", "MOTA", "IDSW", "ReID_occ", "Kept_occ"))
            print(f"  {m:16s} {row}")
    json.dump(summary, open(os.path.join(out, "metrics.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
