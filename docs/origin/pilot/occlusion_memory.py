"""Pilot A: how long can a naive memory keep occluded road users alive?

Data: Argoverse 2 sensor val annotations (labels kept even when an object has
0 LiDAR points inside its box). Proxy detector: an object is "seen" in a frame
iff it has >= MIN_PTS interior points. When an object stops being seen, a
memory keeps it alive by constant-velocity extrapolation in the city frame
(velocity fitted on the last seen frames). For every hidden frame we measure
the distance between the extrapolated and the true centre.

Questions:
  1. How long are occlusion gaps, per class, and how many are near the ego car?
  2. How fast does a constant-velocity memory drift, per class?
     -> what fixed 'keep-alive' horizon T would be safe, and is one T enough?
"""
import sys, glob, os
import numpy as np
import pandas as pd

MIN_PTS = 5          # proxy detector threshold
SUBSET = os.environ.get("SUBSET") == "1"  # moving (>1 m/s) and near (<40 m) gaps only
NEAR_M = 30.0        # safety-relevant radius around ego
HIT_M = 2.0          # extrapolation counts as correct if within 2 m
CLASSES = {"REGULAR_VEHICLE": "vehicle", "LARGE_VEHICLE": "vehicle", "TRUCK": "vehicle",
           "BUS": "vehicle", "BOX_TRUCK": "vehicle", "PEDESTRIAN": "pedestrian",
           "BICYCLIST": "cyclist", "BICYCLE": "cyclist", "MOTORCYCLIST": "cyclist"}


def quat_to_R(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy - qz*qw), 2 * (qx*qz + qy*qw)],
        [2 * (qx*qy + qz*qw), 1 - 2 * (qx*qx + qz*qz), 2 * (qy*qz - qx*qw)],
        [2 * (qx*qz - qy*qw), 2 * (qy*qz + qx*qw), 1 - 2 * (qx*qx + qy*qy)]])


def load_log(d):
    a = pd.read_feather(os.path.join(d, "annotations.feather"))
    p = pd.read_feather(os.path.join(d, "city_SE3_egovehicle.feather")).set_index("timestamp_ns")
    a = a[a.category.isin(CLASSES)].copy()
    a["cls"] = a.category.map(CLASSES)
    city = np.zeros((len(a), 2))
    for i, (ts, x, y, z) in enumerate(zip(a.timestamp_ns, a.tx_m, a.ty_m, a.tz_m)):
        e = p.loc[ts]
        R = quat_to_R(e.qw, e.qx, e.qy, e.qz)
        c = R @ np.array([x, y, z]) + np.array([e.tx_m, e.ty_m, e.tz_m])
        city[i] = c[:2]
    a["cx"], a["cy"] = city[:, 0], city[:, 1]
    a["ego_dist"] = np.hypot(a.tx_m, a.ty_m)
    a["t"] = (a.timestamp_ns - a.timestamp_ns.min()) / 1e9
    return a


def gaps_for_track(tr):
    """Yield (cls, seen_hist, hidden_rows, reappears) for each occlusion gap."""
    tr = tr.sort_values("t")
    seen = (tr.num_interior_pts >= MIN_PTS).to_numpy()
    i, n = 0, len(tr)
    while i < n:
        if seen[i]:
            i += 1
            continue
        j = i
        while j < n and not seen[j]:
            j += 1
        if i > 0:                         # gap preceded by a sighting
            hist = tr.iloc[max(0, i - 5):i]
            hist = hist[hist.num_interior_pts >= MIN_PTS]
            yield tr.cls.iloc[0], hist, tr.iloc[i:j], j < n
        i = j


def main(root):
    logs = sorted(glob.glob(os.path.join(root, "*", "annotations.feather")))
    rec = []        # one row per hidden frame
    gaps = []       # one row per gap
    for f in logs:
        a = load_log(os.path.dirname(f))
        for _, tr in a.groupby("track_uuid"):
            for cls, hist, hid, back in gaps_for_track(tr):
                if len(hist) >= 2:
                    A = np.c_[hist.t.to_numpy(), np.ones(len(hist))]
                    vx, bx = np.linalg.lstsq(A, hist.cx.to_numpy(), rcond=None)[0]
                    vy, by = np.linalg.lstsq(A, hist.cy.to_numpy(), rcond=None)[0]
                else:
                    vx = vy = 0.0
                    bx, by = hist.cx.iloc[-1], hist.cy.iloc[-1]
                    hist = hist.assign(t=hist.t)
                t0 = hist.t.iloc[-1]
                px0, py0 = (vx * t0 + bx, vy * t0 + by) if len(hist) >= 2 else (bx, by)
                dur = hid.t.iloc[-1] - t0
                spd = np.hypot(vx, vy)
                d0 = hist.ego_dist.iloc[-1]
                if SUBSET and (spd < 1.0 or d0 > 40.0):
                    continue
                gaps.append((cls, dur, back, hid.ego_dist.min() < NEAR_M, spd))
                for t, cx, cy, ed in zip(hid.t, hid.cx, hid.cy, hid.ego_dist):
                    dt = t - t0
                    ex, ey = px0 + vx * dt, py0 + vy * dt
                    rec.append((cls, dt, np.hypot(ex - cx, ey - cy), np.hypot(px0 - cx, py0 - cy),
                                ed < NEAR_M))
    G = pd.DataFrame(gaps, columns=["cls", "dur", "reappears", "near", "speed"])
    R = pd.DataFrame(rec, columns=["cls", "dt", "err_cv", "err_static", "near"])
    print(f"logs {len(logs)}   occlusion gaps {len(G)}   hidden frames {len(R)}")
    print(f"hidden frames within {NEAR_M:.0f} m of ego: {R.near.mean():.0%}\n")

    print("1) Gap length (s) by class  [median / p90 / share that reappear]")
    for c, g in G.groupby("cls"):
        print(f"   {c:10s} n={len(g):5d}  med {g.dur.median():4.1f}  p90 {g.dur.quantile(.9):4.1f}"
              f"  reappear {g.reappears.mean():.0%}")

    print(f"\n2) Memory hit-rate (error < {HIT_M} m) vs time since last sighting")
    bins = [0, 0.5, 1, 2, 3, 5, 8, 16]
    R["bin"] = pd.cut(R.dt, bins)
    hdr = "   class       model   " + " ".join(f"{str(b):>10s}" for b in R.bin.cat.categories)
    print(hdr)
    for c, g in R.groupby("cls"):
        for col, lab in (("err_cv", "const-v"), ("err_static", "static")):
            hr = g.groupby("bin", observed=False)[col].apply(lambda e: (e < HIT_M).mean() if len(e) else np.nan)
            print(f"   {c:10s}  {lab:7s} " + " ".join(f"{v:10.0%}" if v == v else f"{'-':>10s}" for v in hr))
    print("\n   frame counts per bin:", R.bin.value_counts(sort=False).tolist())

    print(f"\n3) Longest horizon T with hit-rate >= 80% (const-v), per class")
    for c, g in R.groupby("cls"):
        ok = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = g[(g.dt > lo) & (g.dt <= hi)]
            if len(s) < 30 or (s.err_cv < HIT_M).mean() < 0.8:
                break
            ok = hi
        print(f"   {c:10s}  T ~ {ok:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1])
