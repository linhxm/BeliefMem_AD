"""T4 headroom: does the visible traffic around a hidden vehicle tell how it moves? (dev fold A + val, no training)
For each hidden vehicle row (missed, tau >= 1 s): compare the GT velocity with
  (a) own last detected velocity (what every memory model extrapolates),
  (b) the score-weighted median velocity of detected vehicles near the CV anchor (radius R, score >= 0.3),
      restricted to similar heading when the own last speed is >= 1 m/s.
Reports how often (b) is closer, by GT motion state, and the along-track position error of the CV anchor
vs an anchor that moves with the neighbours from the last detection on (integrated flow)."""
import sys, numpy as np
sys.path.insert(0, "src")
from bgm.nusc import build_nusc

R_NB = 20.0
def run(logs, tag):
    out = []
    for L in logs:
        dets, t = L["dets"], L["t"]
        N, T = L["det"].shape
        for n in range(N):
            if L["cls"][n] != 0:
                continue
            last_f = -1; flow_pos = None
            for f in range(L["start"][n], L["end"][n] + 1):
                if L["det"][n, f]:
                    last_f = f; flow_pos = L["z"][n, f].copy(); continue
                if last_f < 0:
                    continue
                dt = t[f] - t[f - 1]
                v_own = L["vz"][n, last_f]
                anchor = L["z"][n, last_f] + v_own * (t[f] - t[last_f])
                D = dets[f]
                keep = (D["cls"] == 0) & (D["score"] >= 0.3) & (D["gt"] != n)
                d = np.linalg.norm(D["z"] - anchor, axis=1); keep &= d <= R_NB
                sp_own = np.linalg.norm(v_own)
                if sp_own >= 1.0:
                    vv = D["vz"]; cosang = (vv @ v_own) / (np.linalg.norm(vv, axis=1) * sp_own + 1e-6)
                    keep &= (cosang > 0.7) | (np.linalg.norm(vv, axis=1) < 0.5)
                v_nb = np.median(D["vz"][keep], 0) if keep.sum() >= 1 else None
                flow_pos = flow_pos + (v_nb if v_nb is not None else v_own) * dt
                tau = t[f] - t[last_f]
                if not L["exist"][n, f] or tau < 1.0:
                    continue
                vg = L["vel"][n, f]; pg = L["pos"][n, f]
                out.append(dict(tau=tau, sg=np.linalg.norm(vg), so=sp_own, has=v_nb is not None, nnb=int(keep.sum()),
                                e_own=np.linalg.norm(v_own - vg), e_nb=np.linalg.norm(v_nb - vg) if v_nb is not None else np.nan,
                                p_cv=np.linalg.norm(anchor - pg), p_flow=np.linalg.norm(flow_pos - pg)))
    import pandas as pd
    d = pd.DataFrame(out)
    print(f"\n== {tag}: hidden vehicle rows (tau >= 1 s) {len(d)}, with >= 1 visible neighbour {d.has.mean():.2f}")
    for name, s in (("all", d.sg >= 0), ("GT moving > 1 m/s", d.sg > 1), ("GT standing", d.sg <= 1),
                    ("started moving (last < 1, now > 2 m/s)", (d.so < 1) & (d.sg > 2)), ("GT moving, tau > 3 s", (d.sg > 1) & (d.tau > 3))):
        x = d[s & d.has]
        if len(x) == 0:
            continue
        print(f"  {name:40s} n {len(x):5d} | vel err own {x.e_own.mean():.2f} vs neighbours {x.e_nb.mean():.2f} m/s,"
              f" neighbours closer {np.mean(x.e_nb < x.e_own):.2f} | pos err CV {x.p_cv.mean():.2f} vs flow {x.p_flow.mean():.2f} m")
    return d

run(build_nusc("train", 100, skip=600, cache_dir="data/cache"), "dev fold A (train scenes 600-699)")
run(build_nusc("val", 150, cache_dir="data/cache"), "val (150 scenes)")
