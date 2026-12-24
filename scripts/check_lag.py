"""v010 check A3 (docs/v010.md): is the lag of hidden moving vehicles already in the velocity at the last detection, or
does it come from speed changes afterwards? Constant-velocity coasting from the filtered / true state. No training.

  python scripts/check_lag.py --split dev        # the criterion; --split val only reports
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch

import analyze as A
from bgm.models import build
from bgm.nusc import build_nusc
from bgm.readout import coast, last_seen
from bgm.train import chunks, make_batch

WAYS = {"a": "(a) filter p, filter v", "b": "(b) filter p, GT v", "c": "(c) GT p, GT v", "bp": "(b') filter p, GT v (past only)",
        "cp": "(c') GT p, GT v (past only)", "d": "(d) BeliefMem output"}


def filtered(path, logs):
    """Runs BeliefMem on every scene. Per batch: scene index, scene, track indices, batch, output, position and velocity of
    the cruising regime after every update [N,K,2], index of the last detection [N,K], frame times [N,K]."""
    model = build("BeliefMem", logs[0]["X"].shape[-1]); model.load_state_dict(torch.load(path, weights_only=True)); model.eval()
    step, states = model.step, []

    def keep(S, o, first=False):
        S, out = step(S, o, first); states.append(S["mu"][:, 1]); return S, out
    model.step = keep
    for li, L in enumerate(logs):
        for idx in chunks(L, 192):
            B = make_batch(L, idx); states.clear()
            with torch.no_grad():
                out = model(B)
            C = torch.stack(states, 1)
            yield li, L, idx, B, out, C[..., :2] + B["origin"][:, None], C[..., 2:], last_seen(B["det"]), torch.as_tensor(L["t"])[B["frame"]]


def hidden_long(B):
    return B["mask"] & B["exist"] & ~B["det"] & (B["tau"] >= 1.0)


def moving_vehicle(B):
    return hidden_long(B) & (B["cls"][:, None] == 0) & (B["gt_vel"].norm(dim=-1) > 1.0)


def run(path, logs):
    rows = []
    for li, L, idx, B, out, p, v, last, t in filtered(path, logs):
        bv = np.full_like(L["pos"], np.nan); bv[:, 1:] = np.diff(L["pos"], axis=1) / np.diff(L["t"])[None, :, None]   # backward difference
        m = moving_vehicle(B)
        assert torch.allclose((t - t.gather(1, last))[m], B["tau"][m], atol=2e-3)
        vb = torch.as_tensor(bv)[torch.as_tensor(idx)[:, None], B["frame"]]
        P = dict(a=coast(p, v, last, t), b=coast(p, B["gt_vel"], last, t), c=coast(B["gt"], B["gt_vel"], last, t),
                 bp=coast(p, vb, last, t), cp=coast(B["gt"], vb, last, t), d=out["mu"])
        u = B["gt_vel"][m]; u = u / u.norm(dim=-1, keepdim=True)
        at = lambda x: x.gather(1, last[..., None].expand_as(x))[m].numpy()
        r = dict(log=np.full(int(m.sum()), li), tau=B["tau"][m].numpy(), vC=at(v), vz=at(B["vz"]), vg=at(B["gt_vel"]),
                 ep=li * 10 ** 7 + (torch.as_tensor(idx)[:, None] * 1000 + last)[m].numpy())
        for w, x in P.items():
            e = x[m] - B["gt"][m]
            r["err_" + w] = e.norm(dim=-1).numpy(); r["al_" + w] = (e * u).sum(-1).numpy()
        rows.append(r)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["dev", "val"]); ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args(); torch.set_num_threads(a.threads); dev = a.split == "dev"
    logs = build_nusc("train" if dev else "val", 100 if dev else 150, skip=600 if dev else 0, cache_dir=os.path.join(A.ROOT, "data", "cache"))
    S = len(logs); rng = np.random.default_rng(0); boots = [rng.integers(0, S, S) for _ in range(1000)]
    seeds = [0] if dev else [0, 1, 2]
    D = {s: run(os.path.join(A.RUNS, "v009_dev/BeliefMem" if dev else "v009_beta", f"model_BeliefMem_s{s}.pt"), logs) for s in seeds}
    past = {s: np.isfinite(D[s]["err_bp"]) for s in seeds}
    A.say(f"## {a.split}, seeds {seeds}: {len(D[0]['log'])} rows, {len(np.unique(D[0]['ep']))} episodes, {len(np.unique(D[0]['log']))} scenes; {int(past[0].sum())} rows with a past-only GT velocity\n")
    A.say("| Prediction | all | 1-2 s | 2-4 s | >= 4 s |\n|---|---|---|---|---|")
    bins = [(1, 1e9), (1, 2), (2, 4), (4, 1e9)]
    sel = lambda s, lo, hi, w: (D[s]["tau"] >= lo) & (D[s]["tau"] < hi) & (past[s] if w in ("bp", "cp") else True)
    A.say("| rows | " + " | ".join(str(int(sel(0, lo, hi, "a").sum())) for lo, hi in bins) + " |")
    for w, name in WAYS.items():
        A.say(f"| {name}: ADE / signed along-error | " + " | ".join(
            f"{np.mean([D[s]['err_' + w][sel(s, lo, hi, w)].mean() for s in seeds]):.2f} / {np.mean([D[s]['al_' + w][sel(s, lo, hi, w)].mean() for s in seeds]):+.2f}" for lo, hi in bins) + " |")
    for title, ways, keep in (("all rows", ("a", "b", "c", "d"), None), ("rows with a past-only GT velocity", ("a", "b", "bp", "cp"), past)):
        R = {w: {s: {k: v[keep[s]] if keep else v for k, v in dict(log=D[s]["log"], err=D[s]["err_" + w], al=D[s]["al_" + w]).items()} for s in seeds} for w in ways}
        A.table_paired(R, list(R), "a", [("moving vehicle", lambda r: np.ones(len(r["err"]), bool))], S, boots, title, keys=("err", "al"))
        lag = {w: -np.mean([R[w][s]["al"].mean() for s in seeds]) for w in ways}
        res = A.paired(R, list(R), "a", lambda r: np.ones(len(r["err"]), bool), "err", S, boots)
        for w in ways:
            if w in ("b", "bp"):
                cut = 1 - lag[w] / lag["a"]
                A.say(f"{WAYS[w]}: lag {lag['a']:.2f} -> {lag[w]:.2f} m ({100 * cut:.0f} % removed), ADE diff upper {res[w][2]:+.3f} -> {'velocity at loss is the main source' if cut >= 0.5 and res[w][2] < 0 else 'criterion not met'}")
    A.say("\n| Velocity at the last detection (episodes) | seed | median error, m/s | median along-error | mean along-error | share too slow |\n|---|---|---|---|---|---|")
    for s in seeds:
        _, i = np.unique(D[s]["ep"], return_index=True); g = D[s]["vg"][i]; sp = np.linalg.norm(g, axis=1); ok = sp > 0.5
        for k, nm in (("vC", "filter, regime C"), ("vz", "CenterPoint, raw")):
            e = D[s][k][i] - g; al = (e[ok] * g[ok] / sp[ok, None]).sum(1)
            A.say(f"| {nm} ({ok.sum()}/{len(ok)} with GT speed > 0.5) | {s} | {np.median(np.linalg.norm(e, axis=1)):.2f} | {np.median(al):+.2f} | {al.mean():+.2f} | {(al < 0).mean():.2f} |")
    os.makedirs(os.path.join(A.RUNS, "v010_lag"), exist_ok=True)
    open(os.path.join(A.RUNS, "v010_lag", f"{a.split}.md"), "w", encoding="utf-8").write("\n".join(A.lines) + "\n")


if __name__ == "__main__":
    main()
