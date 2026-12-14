"""Prepare data, train every model for every seed, evaluate on val.

  python scripts/run.py --tag v001 --models all --seeds 0 1 2
Outputs in runs/<tag>/: config.json, train_log.txt, records_<model>_s<seed>.npz,
metrics.json (point + 95% CI, paired diffs vs --ref), strata.json, params.json.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

from bgm.data import build_split
from bgm.models import build
from bgm.train import train_model, predict_records
from bgm.evaluate import bootstrap, strata, core

ROOT = os.path.join(os.path.dirname(__file__), "..")
ALL = ["KF-T", "KF-Decay", "BF-Const", "BF-Vis", "GRU", "Transformer", "Mamba",
       "GRU-pure", "Transformer-pure", "Mamba-pure",
       "BGM", "BGM-noNeg", "BGM-meanPD", "BGM-noVisPD", "BGM-noCtx", "BGM-Decay"]
CLASSICAL = {"KF-T", "KF-Decay", "BF-Const", "BF-Vis", "BF-VisL"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v001")
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--train_logs", type=int, default=None)
    ap.add_argument("--val_logs", type=int, default=None)
    ap.add_argument("--epochs_deep", type=int, default=8)
    ap.add_argument("--epochs_bgm", type=int, default=4)
    ap.add_argument("--epochs_classical", type=int, default=1)
    ap.add_argument("--epochs_mamba", type=int, default=None)
    ap.add_argument("--no_agg", action="store_true")
    ap.add_argument("--budget_min", type=float, default=None, help="per-model wall-clock budget")
    ap.add_argument("--ref", default="BGM")
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--n_boot", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max_tau_pos", type=float, default=None,
                    help="position loss only on frames with time since detection <= this (s); existence loss unchanged")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    models = ALL if a.models == ["all"] else a.models
    out = os.path.join(ROOT, "runs", a.tag); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=1)
    logf = open(os.path.join(out, "train_log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    data = os.path.join(ROOT, "data", "av2")
    cache = os.path.join(ROOT, "data", "cache"); os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    tr = build_split(data, "train", a.train_logs, cache_dir=cache, version=a.version)
    va = build_split(data, "val", a.val_logs, cache_dir=cache, version=a.version)
    F = tr[0]["X"].shape[-1]
    log(f"data: train {len(tr)} logs / {sum(len(L['start']) for L in tr)} tracks, "
        f"val {len(va)} logs / {sum(len(L['start']) for L in va)} tracks ({time.time() - t0:.0f}s)")

    params = {}
    for m in models:
        params[m] = sum(p.numel() for p in build(m, F).parameters())
        for s in a.seeds:
            f = os.path.join(out, f"records_{m}_s{s}.npz")
            if os.path.exists(f):
                log(f"skip {m} s{s} (exists)"); continue
            ep, lr = ((a.epochs_classical, 3e-2) if m in CLASSICAL else
                      (a.epochs_bgm, 3e-3) if m.startswith("BGM") else
                      (a.epochs_mamba or a.epochs_deep, 2e-3) if m.startswith("Mamba") else (a.epochs_deep, 2e-3))
            t1 = time.time()
            model, hist = train_model(m, tr, ep, lr, s, log=log, F=F, max_tau_pos=a.max_tau_pos,
                                      time_budget=a.budget_min * 60 if a.budget_min else None)
            model.eval()
            t2 = time.time()
            R = predict_records(model, va)
            infer = time.time() - t2
            np.savez_compressed(f, **R)
            torch.save(model.state_dict(), os.path.join(out, f"model_{m}_s{s}.pt"))
            c = core(R)
            log(f"{m} s{s}: train {t2 - t1:.0f}s, eval {infer:.0f}s | " +
                " ".join(f"{k}={v:.3f}" for k, v in c.items()))
    pf = os.path.join(out, "params.json")
    old = json.load(open(pf)) if os.path.exists(pf) else {}
    old.update(params); json.dump(old, open(pf, "w"), indent=1)
    if a.no_agg:
        log("done (no aggregation)"); return

    # aggregate: average records over seeds is not meaningful; report per seed and seed-mean
    summary = {}
    for s in a.seeds:
        Rs = {m: dict(np.load(os.path.join(out, f"records_{m}_s{s}.npz"))) for m in models}
        ref = a.ref if a.ref in models else None
        summary[s] = bootstrap(Rs, models, n_boot=a.n_boot, ref=ref)
        json.dump({m: strata(Rs[m]) for m in models}, open(os.path.join(out, f"strata_s{s}.json"), "w"),
                  indent=1, default=float)
    json.dump(summary, open(os.path.join(out, "metrics.json"), "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
