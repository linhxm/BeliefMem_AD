"""Paired log-bootstrap on moving vehicles hidden >= 1 s, model vs reference:
ADE, hit@2m, NLL and (if recorded) the signed along-track error (estimate ahead of the object > 0).

  python scripts/paired_mveh.py --tag v002 --ref BGM-LM --models BGM-LM-noNeg BGM-LM-meanPD BGM-LM-noVisPD KF-Decay --seed 0
  --subset old|new  restricts to the val logs the source run did / did not see (runs/<tag>/val_logs.json, from reeval.py)
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v002"); ap.add_argument("--ref", default="BGM-LM")
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--subset", choices=["all", "old", "new"], default="all")
    a = ap.parse_args()
    out = os.path.join(os.path.dirname(__file__), "..", "runs", a.tag)
    ld = lambda m: dict(np.load(os.path.join(out, f"records_{m}_s{a.seed}.npz")))
    R0 = ld(a.ref)
    sel = R0["exist"] & ~R0["det"] & (R0["tau"] >= 1.0) & (R0["cls"] == 0) & (R0["speed"] > 1.0)
    if a.subset != "all":
        info = json.load(open(os.path.join(out, "val_logs.json")))
        old = np.isin(R0["log"], info["old"])
        sel &= old if a.subset == "old" else ~old
    logs = np.unique(R0["log"][sel]); rng = np.random.default_rng(0)
    by = {l: np.where(sel & (R0["log"] == l))[0] for l in logs}
    print(f"moving vehicles hidden >= 1 s: {sel.sum()} frames in {len(logs)} logs "
          f"(seed {a.seed}, ref {a.ref}, subset {a.subset})")
    nll = lambda R, i: np.clip(R["nll"][i], None, 50).mean()
    stats = {"dADE": lambda R, i: R["err"][i].mean(), "dhit@2m": lambda R, i: (R["err"][i] < 2).mean(),
             "dNLL": nll}
    if "err_al" in R0:
        stats["d_along"] = lambda R, i: R["err_al"][i].mean()
        print(f"  {a.ref:16s} ADE {R0['err'][sel].mean():.3f}  along {R0['err_al'][sel].mean():+.3f}  "
              f"across|.| {np.abs(R0['err_ac'][sel]).mean():.3f}")
    picks = [np.concatenate([by[l] for l in rng.choice(logs, len(logs), replace=True)]) for _ in range(a.n_boot)]
    for m in a.models:
        R = ld(m)
        assert np.array_equal(R["exist"], R0["exist"]) and np.array_equal(R["det"], R0["det"])
        row = []
        for k, f in stats.items():
            p = f(R, sel) - f(R0, sel)
            ci = np.percentile([f(R, i) - f(R0, i) for i in picks], [2.5, 97.5])
            row.append(f"{k} {p:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]{'*' if ci[0] > 0 or ci[1] < 0 else ' '}")
        print(f"  {m:16s} " + "   ".join(row))


if __name__ == "__main__":
    main()
