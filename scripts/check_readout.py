"""v010 check A (docs/v010.md): point readouts of the mixture belief on saved checkpoints. No training.
R0 mixture mean (current), R1 mean of the most probable regime, R2 geometric median. Only the point estimate changes.

  python scripts/check_readout.py --split dev
  python scripts/check_readout.py --split val --models BeliefMem GRU-MDN-beta      # once, only if dev passes
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch

import analyze as A                                    # also puts src on the path
from bgm.evaluate import core
from bgm.models import build
from bgm.nusc import build_nusc
from bgm.readout import geo_median
from bgm.train import predict_records


class Keep(torch.nn.Module):
    """Runs the model and keeps what predict_records drops, in its row order."""

    def __init__(self, model):
        super().__init__(); self.model = model; self.rows = []

    def forward(self, B):
        out = self.model(B); m = B["mask"]
        self.rows.append([x[m] for x in (out["mix_pi"], out["mix_mu"], out["mix_cov"], B["gt"], B["gt_vel"])])
        return out


def records(path, name, logs, hold=False):
    model = build(name, logs[0]["X"].shape[-1])
    model.load_state_dict(torch.load(path, weights_only=True))
    model.hold_miss = hold
    k = Keep(model.eval())
    with torch.no_grad():
        r = predict_records(k, logs, ids=True)
    r["nll"] = np.clip(r["nll"], None, 50)              # as in bgm.evaluate.core
    print(f"{name} hold={hold}: AUROC_long {core(r)['AUROC_long']:.4f}", flush=True)
    sel = A.long_mask(r)
    r = {key: v[sel] for key, v in r.items()}
    pi, mu, cov, gt, gv = (torch.cat(c)[torch.as_tensor(sel)] for c in zip(*k.rows))
    u = gv / gv.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    out = {}
    for ro, p in (("R0", torch.as_tensor(r["mu"])), ("R1", mu[torch.arange(len(pi)), pi.argmax(-1)]), ("R2", geo_median(pi, mu, cov))):
        e = p - gt; err = e.norm(dim=-1).numpy()
        out[ro] = dict(r, err=err, hit2=(err < 2).astype(float), err_al=(e * u).sum(-1).numpy(), pi_S=pi[:, 0].numpy())
    assert np.allclose(out["R0"]["err"], r["err"], atol=1e-3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "val"]); ap.add_argument("--models", nargs="+", default=["BeliefMem"])
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--hold", action="store_true", help="check A2: no regime transition on a miss, against the unchanged model read as R0")
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    dev = a.split == "dev"
    logs = build_nusc("train" if dev else "val", 100 if dev else 150, skip=600 if dev else 0, cache_dir=os.path.join(A.ROOT, "data", "cache"))
    S = len(logs); rng = np.random.default_rng(0); boots = [rng.integers(0, S, S) for _ in range(1000)]
    mv = lambda r: A.long_mask(r) & (r["cls"] == 0) & (r["speed"] > 1)
    strata = [("long", A.long_mask), ("moving vehicle", mv), ("standing (< 0.5 m/s)", lambda r: A.long_mask(r) & (r["speed"] < 0.5))]
    if a.hold:
        assert dev
        f = os.path.join(A.RUNS, "v009_dev", "BeliefMem", "model_BeliefMem_s0.pt")
        base, new = records(f, "BeliefMem", logs), records(f, "BeliefMem", logs, hold=True)
        old = A.load("v009_dev/BeliefMem", ["BeliefMem"])["BeliefMem"][0]
        assert np.allclose(old["err"][A.long_mask(old)], base["R0"]["err"], atol=1e-3)    # flag off = the saved records
        R = {"R0": {0: base["R0"]}, "R1": {0: base["R1"]}, "hold R0": {0: new["R0"]}, "hold R1": {0: new["R1"]}}
        A.say("## A2, BeliefMem, dev, seed 0\n\n| Readout | ADE_long | ADE_mveh_long | NLL_long | ADE standing | signed along-error, moving vehicle | pi_S, moving vehicle |\n" + "|---" * 7 + "|")
        for ro in R:
            r = R[ro][0]; m, st = mv(r), r["speed"] < 0.5
            A.say(f"| {ro} | " + " | ".join(f"{x:.3f}" for x in (r["err"].mean(), r["err"][m].mean(), r["nll"].mean(), r["err"][st].mean(), r["err_al"][m].mean(), r["pi_S"][m].mean())) + " |")
        A.table_paired(R, list(R), "R0", strata, S, boots, "no transition on a miss", keys=("err", "nll", "err_al"))
        P = A.paired(R, list(R), "R0", mv, "err", S, boots); Q = A.paired(R, list(R), "R0", A.long_mask, "err", S, boots); N = A.paired(R, list(R), "R0", A.long_mask, "nll", S, boots)
        for ro in ("hold R0", "hold R1"):
            ok = P[ro][0] <= -0.30 and P[ro][2] < 0 and Q[ro][0] <= 0.01 and N[ro][0] <= 0.02
            A.say(f"{ro}: moving vehicle {P[ro][0]:+.3f} (upper {P[ro][2]:+.3f}), long {Q[ro][0]:+.3f}, NLL {N[ro][0]:+.3f} -> {'PASS' if ok else 'FAIL'}")
        a.models = []
    for name in a.models:
        R = {ro: {} for ro in ("R0", "R1", "R2")}
        for s in ([0] if dev else [0, 1, 2]):
            f = f"runs/v009_dev/BeliefMem/model_{name}_s{s}.pt" if dev else f"runs/v009_beta/model_{name}_s{s}.pt"
            for ro, r in records(os.path.join(A.ROOT, f), name, logs).items():
                R[ro][s] = r
        A.say(f"\n## {name}, {a.split}, seeds {sorted(R['R0'])}\n\n| Readout | seed | ADE_long | ADE_mveh_long | hit2_long | ADE standing | mean signed along-error, moving vehicle | mean pi_S, moving vehicle |\n" + "|---" * 8 + "|")
        for ro in R:
            for s, r in R[ro].items():
                m, st = mv(r), r["speed"] < 0.5
                A.say(f"| {ro} | {s} | " + " | ".join(f"{x:.3f}" for x in (r["err"].mean(), r["err"][m].mean(), r["hit2"].mean(), r["err"][st].mean(), r["err_al"][m].mean(), r["pi_S"][m].mean())) + " |")
        A.table_paired(R, list(R), "R0", strata, S, boots, "readouts", keys=("err", "hit2", "err_al"))
        P = A.paired(R, list(R), "R0", mv, "err", S, boots); Q = A.paired(R, list(R), "R0", A.long_mask, "err", S, boots)
        for ro in ("R1", "R2"):
            ok = P[ro][0] <= -0.30 and P[ro][2] < 0 and Q[ro][0] <= 0.01
            A.say(f"{ro}: moving vehicle {P[ro][0]:+.3f} (upper {P[ro][2]:+.3f}), long {Q[ro][0]:+.3f} -> {'PASS' if ok else 'FAIL'}")
    os.makedirs(os.path.join(A.RUNS, "v010_readout"), exist_ok=True)
    open(os.path.join(A.RUNS, "v010_readout", f"{a.split}{'_hold' if a.hold else ''}.md"), "w", encoding="utf-8").write("\n".join(A.lines) + "\n")


if __name__ == "__main__":
    main()
