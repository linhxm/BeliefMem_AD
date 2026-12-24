"""v010 check A4 (docs/v010.md): can the velocity at the last detection be estimated better from the past detections alone?
Constant-velocity coasting from the filtered position, dev scenes only, no training.

  python scripts/check_velocity.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch

import analyze as A
from bgm.nusc import build_nusc
from bgm.readout import partial_view, past_velocity
from check_lag import filtered, hidden_long, moving_vehicle

V2 = {f"v2 k={k} drop={d}": dict(k=k, drop=d) for k in (1, 3, 5) for d in (0, 1, 2)}
V3 = {f"v3 W={w:g}s drop={d}": dict(window=w, drop=d) for w in (1.0, 2.0, 3.0) for d in (0, 1, 2)}
V4 = {f"v4 drop={d}": dict(window=2.0, drop=d) for d in (1, 2)}
NAMES = ["v1"] + list(V2) + list(V3) + list(V4)


def main():
    torch.set_num_threads(8)
    logs = build_nusc("train", 100, skip=600, cache_dir=os.path.join(A.ROOT, "data", "cache"))
    S = len(logs); rng = np.random.default_rng(0); boots = [rng.integers(0, S, S) for _ in range(1000)]
    rows = {n: dict(log=[], err=[], al=[]) for n in NAMES}; still = {n: [] for n in NAMES}; verr = {n: [] for n in NAMES}
    fall = {n: 0 for n in NAMES}; n_ep = partial = 0
    for li, L, idx, B, out, p, v, last, t in filtered(os.path.join(A.RUNS, "v009_dev", "BeliefMem", "model_BeliefMem_s0.pt"), logs):
        mv = moving_vehicle(B).numpy(); st = (hidden_long(B) & (B["gt_vel"].norm(dim=-1) < 0.5)).numpy()
        det, la, tt = B["det"].numpy(), last.numpy(), t.numpy()
        z, vz, sc, zr, gt, gv = (B[k].numpy() for k in ("z_loc", "vz", "score", "zrad", "gt", "gt_vel")); p, v = p.numpy(), v.numpy()
        for n, l in sorted({(int(n), int(la[n, k])) for n, k in zip(*np.where(mv | st))}):
            ep = la[n] == l; j = np.where(det[n, :l + 1])[0]; seen = (tt[n, j], z[n, j], vz[n, j])
            pv = partial_view(sc[n, j], zr[n, j]); r = np.where(mv[n] & ep)[0]; s = (st[n] & ep).any()
            n_ep += len(r) > 0; partial += len(r) > 0 and pv
            u = gv[n, r] / np.maximum(np.linalg.norm(gv[n, r], axis=1, keepdims=True), 1e-6)
            for name in NAMES:
                kw = V2.get(name) or V3.get(name) or (V4.get(name) if pv else None)
                e = past_velocity(*seen, **kw) if kw else None
                if e is None:
                    fall[name] += len(r) > 0; e = v[n, l]
                if s:
                    still[name].append(np.linalg.norm(e))
                if len(r):
                    d = p[n, l] + e * (tt[n, r] - tt[n, l])[:, None] - gt[n, r]; q = rows[name]
                    q["log"].append(np.full(len(r), li)); q["err"].append(np.linalg.norm(d, axis=1)); q["al"].append((d * u).sum(1))
                    verr[name].append(np.linalg.norm(e - gv[n, l]))
    R = {n: {0: {k: np.concatenate(x) for k, x in rows[n].items()}} for n in NAMES}
    al = lambda r: np.ones(len(r["err"]), bool)
    P = A.paired(R, NAMES, "v1", al, "err", S, boots); lag = {n: -R[n][0]["al"].mean() for n in NAMES}; med = {n: np.median(still[n]) for n in NAMES}
    A.say(f"## dev, seed 0: {len(R['v1'][0]['err'])} rows, {n_ep} episodes of hidden moving vehicles ({partial} with a partial-view last detection), {len(still['v1'])} standing episodes\n")
    A.say("| Velocity | ADE | lag, m | lag removed | ADE - v1 (95% CI) | median velocity error, m/s | standing: median speed, m/s | episodes using v1 instead | useful |\n" + "|---" * 9 + "|")
    for n in NAMES:
        d = P.get(n); cut = 1 - lag[n] / lag["v1"]
        ok = d is not None and cut >= 0.25 and d[2] < 0 and med[n] <= med["v1"] + 0.1
        A.say(f"| {n} | {R[n][0]['err'].mean():.2f} | {lag[n]:.2f} | {100 * cut:.0f} % | " + (f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]" if d else "") +
              f" | {np.median(verr[n]):.2f} | {med[n]:.2f} | {fall[n]}/{n_ep} | {'YES' if ok else ''} |")
    os.makedirs(os.path.join(A.RUNS, "v010_velocity"), exist_ok=True)
    open(os.path.join(A.RUNS, "v010_velocity", "dev.md"), "w", encoding="utf-8").write("\n".join(A.lines) + "\n")


if __name__ == "__main__":
    main()
