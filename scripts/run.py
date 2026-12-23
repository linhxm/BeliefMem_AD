"""Train every model for every seed on nuScenes (CenterPoint detections), evaluate on val (or a dev block).

  python scripts/run.py --tag main --models BeliefMem GRU KF-Decay --seeds 0 1 2
Outputs in runs/<tag>/: config.json, train_log.txt, params.json, model_<model>_s<seed>.pt and
records_<model>_s<seed>.npz (one row per track and frame, with track / frame ids and the predicted mean).
Settings of the paper experiments: docs/v005.md, Part VI.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

from bgm.nusc import build_nusc
from bgm.models import build
from bgm.train import train_model, predict_records
from bgm.evaluate import core

ROOT = os.path.join(os.path.dirname(__file__), "..")
CLASSICAL = {"KF-Decay", "BF-Const", "BF-Vis", "IMM-Bern"}     # per-class constants only: few epochs, larger lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--train_logs", type=int, default=None, help="first N train scenes (default: all)")
    ap.add_argument("--val_logs", type=int, default=150)
    ap.add_argument("--dev_logs", type=int, default=None,
                    help="evaluate on this many train scenes following the --train_logs ones instead of val")
    ap.add_argument("--dev_first", action="store_true",
                    help="dev = the first --dev_logs train scenes, train = the --train_logs after them")
    ap.add_argument("--city", default=None, choices=["boston", "singapore"], help="train only on this city's scenes")
    ap.add_argument("--epochs_deep", type=int, default=20)
    ap.add_argument("--epochs_bgm", type=int, default=8)
    ap.add_argument("--epochs_classical", type=int, default=4)
    ap.add_argument("--epochs_mamba", type=int, default=10)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--train_frac", type=float, default=None,
                    help="train on a random fraction of the train scenes (data-efficiency study); the subset depends only on --subset_seed")
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--det_rad", action="store_true", help="object radius from the first detection, not from GT boxes (v009)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = os.path.join(ROOT, "runs", a.tag); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=1)
    logf = open(os.path.join(out, "train_log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    cache = os.path.join(ROOT, "data", "cache"); os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    split = lambda s, n, skip=0: build_nusc(s, n, skip=skip, cache_dir=cache, city=a.city if s == "train" else None,
                                             det_rad=a.det_rad)
    assert not a.dev_first or a.dev_logs, "--dev_first needs --dev_logs"
    tr = split("train", a.train_logs, a.dev_logs if a.dev_first else 0)
    if a.train_frac:                    # scene order follows time and place: draw the subset at random
        keep = np.sort(np.random.default_rng(a.subset_seed).permutation(len(tr))[:max(1, round(a.train_frac * len(tr)))])
        tr = [tr[i] for i in keep]
    if a.dev_logs:
        assert a.train_logs, "--dev_logs needs --train_logs"
        va = split("train", a.dev_logs, 0 if a.dev_first else a.train_logs)
    else:
        va = split("val", a.val_logs)
    json.dump([L["name"] for L in va], open(os.path.join(out, "eval_scenes.json"), "w"))
    F = tr[0]["X"].shape[-1]
    log(f"data: train {len(tr)} scenes / {sum(len(L['start']) for L in tr)} tracks, "
        f"{'dev' if a.dev_logs else 'val'} {len(va)} scenes / {sum(len(L['start']) for L in va)} tracks ({time.time() - t0:.0f}s)")

    params = {}
    for m in a.models:
        params[m] = sum(p.numel() for p in build(m, F).parameters())
        for s in a.seeds:
            f = os.path.join(out, f"records_{m}_s{s}.npz")
            if os.path.exists(f):
                log(f"skip {m} s{s} (exists)"); continue
            ep, lr = ((a.epochs_classical, 3e-2) if m in CLASSICAL else
                      (a.epochs_bgm, 3e-3) if m.startswith(("BGM", "BeliefMem")) else
                      (a.epochs_mamba, 2e-3) if m.startswith("Mamba") else (a.epochs_deep, 2e-3))
            t1 = time.time()
            model, hist = train_model(m, tr, ep, lr, s, log=log, F=F)
            model.eval()
            t2 = time.time()
            R = predict_records(model, va, ids=True)
            np.savez_compressed(f, **R)
            torch.save(model.state_dict(), os.path.join(out, f"model_{m}_s{s}.pt"))
            log(f"{m} s{s}: train {t2 - t1:.0f}s, eval {time.time() - t2:.0f}s | " + " ".join(f"{k}={v:.3f}" for k, v in core(R).items()))
    pf = os.path.join(out, "params.json")
    old = json.load(open(pf)) if os.path.exists(pf) else {}
    old.update(params); json.dump(old, open(pf, "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
