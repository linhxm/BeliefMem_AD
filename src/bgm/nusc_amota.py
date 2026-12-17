"""nuScenes tracking AMOTA, re-implemented to follow devkit 1.1.11 (nuscenes/eval/tracking) closely, but fast enough
to bootstrap over scenes (v003 GĐ3b).

Followed from the devkit:
  * boxes outside the class range are dropped (GT and predictions); GT boxes without LiDAR/radar points are dropped;
  * each predicted box takes its track's average score (over the kept boxes);
  * GT and predicted tracks are linearly interpolated over missing frames between their first and last box
    (devkit's interpolate_tracks, including its right_ratio convention);
  * per class, motmetrics-style CLEAR-MOT accumulation (keep the last match of a GT if still < 2 m, then Hungarian;
    a new partner for a GT is a SWITCH, not a MATCH); recall thresholds 0.1..1 (40) placed on the scores of MATCH
    events without thresholding; MOTAR with the measured recall; unreached recall -> 0; AMOTA = class mean.
  * bicycle / motorcycle boxes whose centre lies in a bicycle rack are dropped (checked in BEV only; the devkit also
    checks z).
The 40 recall thresholds are computed as the devkit does on the full set of scenes and the counts are taken exactly
there; a scene bootstrap keeps these thresholds fixed (they move little with the resample).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

RANGE = np.array([40, 50, 50, 40, 40, 50, 50], float)   # Poly-MOT label order: bicycle bus car motorcycle pedestrian trailer truck
DIST, REC = 2.0, np.round(np.linspace(0.1, 1.0, 40), 12)


def _interp(frames, t):
    """frames: {frame: (ids, xy, score)} for one class of one scene -> list over all frames with track gaps filled."""
    T = len(t)
    by_id = {}
    for f in range(T):
        ids, xy, sc = frames[f]
        for i, p, s in zip(ids, xy, sc):
            by_id.setdefault(i, []).append((f, p, s))
    out = [[list(frames[f][0]), list(frames[f][1]), list(frames[f][2])] for f in range(T)]
    for i, boxes in by_id.items():
        fs = [b[0] for b in boxes]
        for f in range(fs[0] + 1, fs[-1]):
            if f in fs:
                continue
            k = np.searchsorted(fs, f)
            (fl, pl, sl), (fr, pr, sr) = boxes[k - 1], boxes[k]
            rr = (t[fr] - t[f]) / (t[fr] - t[fl])                 # devkit: weight of the right box
            out[f][0].append(i); out[f][1].append((1 - rr) * pl + rr * pr); out[f][2].append((1 - rr) * sl + rr * sr)
    return [(np.array(a), np.array(b).reshape(-1, 2), np.array(c, float)) for a, b, c in out]


def in_rack(xy, racks):
    """xy [n, 2] inside any rack box (racks [K, 5]: x, y, w, l, yaw), in BEV."""
    if not len(racks) or not len(xy):
        return np.zeros(len(xy), bool)
    d = xy[:, None] - racks[None, :, :2]
    c, s = np.cos(racks[:, 4]), np.sin(racks[:, 4])
    lx, ly = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    return ((np.abs(lx) <= racks[:, 3] / 2) & (np.abs(ly) <= racks[:, 2] / 2)).any(1)


def prepare_scene(t, ego, gt_frames, pred, racks=None):
    """One scene. gt_frames[f] = (inst ids, xy, label, n_pts); pred = dict(f, tid, xy, label, score) of written rows;
    racks[f] = bicycle-rack boxes [K, 5] (x, y, w, l, yaw) or None.
    Returns per class (gt list over frames, pred list over frames) after filtering, track scores and interpolation."""
    T = len(t); out = []
    racks = racks if racks is not None else [np.zeros((0, 5))] * T
    for c in range(7):
        bike = c in (0, 3)
        g = {}
        for f in range(T):
            ids, xy, lab, npts = gt_frames[f]
            k = (lab == c) & (npts > 0) & (np.linalg.norm(xy - ego[f], axis=-1) < RANGE[c])
            if bike:
                k &= ~in_rack(xy, racks[f])
            g[f] = (ids[k], xy[k], np.zeros(k.sum()))
        k = (pred["label"] == c) & (np.linalg.norm(pred["xy"] - ego[pred["f"]], axis=-1) < RANGE[c])
        if bike and k.any():
            kk = np.where(k)[0]
            k[kk] = [not in_rack(pred["xy"][i:i + 1], racks[pred["f"][i]])[0] for i in kk]
        tid, sc = pred["tid"][k], pred["score"][k]
        if len(tid):
            u, inv = np.unique(tid, return_inverse=True)
            avg = np.bincount(inv, sc) / np.bincount(inv)
            sc = avg[inv]
        p = {f: (tid[pred["f"][k] == f], pred["xy"][k][pred["f"][k] == f], sc[pred["f"][k] == f]) for f in range(T)}
        out.append((_interp(g, t), _interp(p, t)))
    return out


def counts(gt_f, pr_f, thr):
    """CLEAR-MOT counts over score thresholds. Returns [len(thr), 5] (gt, match, switch, miss, fp) and the scores of
    MATCH events at the lowest threshold (thr[0] must be -inf for that)."""
    C = np.zeros((len(thr), 5)); mscores = []
    for ki, th in enumerate(thr):
        m = {}
        for (gid, gxy, _), (hid, hxy, hs) in zip(gt_f, pr_f):
            k = hs >= th; hid, hxy, hs = hid[k], hxy[k], hs[k]
            if not len(gid) and not len(hid):
                continue
            D = np.linalg.norm(gxy[:, None] - hxy[None], axis=-1) if len(gid) and len(hid) else np.zeros((len(gid), len(hid)))
            ok = D < DIST
            mg, mh = np.zeros(len(gid), bool), np.zeros(len(hid), bool)
            nm = ns = 0
            for i, g in enumerate(gid):                      # 1. keep the last correspondence if still valid
                if g in m:
                    j = np.where(hid == m[g])[0]
                    if len(j) and ok[i, j[0]] and not mh[j[0]]:
                        mg[i] = mh[j[0]] = True; nm += 1
                        if ki == 0: mscores.append(hs[j[0]])
            ri, ci = np.where(~mg)[0], np.where(~mh)[0]       # 2. Hungarian on the rest
            if len(ri) and len(ci):
                cost = np.where(ok[np.ix_(ri, ci)], D[np.ix_(ri, ci)], 1e9)
                a, b = linear_sum_assignment(cost)
                for x, y in zip(a, b):
                    if cost[x, y] >= 1e9:
                        continue
                    i, j = ri[x], ci[y]; g, h = gid[i], hid[j]
                    mg[i] = mh[j] = True
                    if g in m and m[g] != h:
                        ns += 1
                    else:
                        nm += 1
                        if ki == 0: mscores.append(hs[j])
                    m[g] = h
            for i in np.where(mg)[0]:                         # step-1 matches keep m[g]; nothing to do
                pass
            C[ki] += (len(gid), nm, ns, len(gid) - mg.sum(), len(hid) - mh.sum())
    return C, np.array(mscores)


def thresholds(mscores, P):
    """Devkit compute_thresholds: score thresholds at recall 0.1..1 (40), NaN where the recall is never reached."""
    if not len(mscores) or P == 0:
        return np.full(len(REC), np.nan)
    s = np.sort(mscores)[::-1]
    rec = np.arange(1, len(s) + 1) / P
    th = np.interp(REC, rec, s, right=0)
    th[REC > rec.max()] = np.nan
    return th


def class_amota(C, th, grid):
    """C: counts [len(grid), 5] summed over scenes; th: the 40 thresholds (NaN = unreached -> MOTAR 0)."""
    if C[0, 0] == 0:
        return np.nan
    vals = []
    for x in th:
        if np.isnan(x):
            vals.append(0.0); continue
        gt, mt, sw, mi, fp = C[int(np.searchsorted(grid, x))]
        r = mt / gt
        vals.append(0.0 if r == 0 else max(0.0, 1 - ((mi + sw + fp) - (1 - r) * gt) / (r * gt)))
    return float(np.mean(vals))


def scene_tables(prepared):
    """prepared: list over scenes of prepare_scene output. Per class: (grid, counts [S, G, 5], 40 thresholds)."""
    S = len(prepared); out = []
    for c in range(7):
        ms, P = [], 0
        for s in range(S):
            C0, m = counts(*prepared[s][c], np.array([-np.inf])); ms.append(m); P += C0[0, 0]
        th = thresholds(np.concatenate(ms), P)
        grid = np.unique(th[~np.isnan(th)])
        Cs = np.zeros((S, max(len(grid), 1), 5))
        for s in range(S):
            if len(grid):
                Cs[s] = counts(*prepared[s][c], grid)[0]
            else:
                Cs[s, 0, 0] = sum(len(g[0]) for g in prepared[s][c][0])
        out.append((grid, Cs, th))
    return out


def amota(tables, idx):
    v = [class_amota(Cs[idx].sum(0), th, grid) for grid, Cs, th in tables]
    return float(np.nanmean(v)), v
