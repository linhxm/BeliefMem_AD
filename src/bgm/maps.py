"""Argoverse 2 vector map -> lane centerlines + a coarse grid index (for v002).

Centerline of a lane segment = mean of its left/right boundaries after resampling both to
the same number of points. For a query (point, heading) we return the nearest lane whose
direction agrees with the heading, its tangent, signed lateral offset, curvature ahead and
whether the segment is inside an intersection. v002 uses these to propagate vehicle
hypotheses along lanes instead of straight lines.
"""
import glob, json, os
import numpy as np


def _resample(p, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] == 0:
        return np.repeat(p[:1], n, 0)
    s = np.linspace(0, d[-1], n)
    return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]


def load_lanes(log_dir, step=1.0):
    f = glob.glob(os.path.join(log_dir, "map", "log_map_archive_*.json"))
    if not f:
        return None
    m = json.load(open(f[0]))
    ids, cls, succ, inter = [], [], {}, []
    for k, ls in m["lane_segments"].items():
        L = np.array([[q["x"], q["y"]] for q in ls["left_lane_boundary"]])
        R = np.array([[q["x"], q["y"]] for q in ls["right_lane_boundary"]])
        n = max(2, int(max(np.linalg.norm(np.diff(L, axis=0), axis=1).sum(),
                           np.linalg.norm(np.diff(R, axis=0), axis=1).sum()) / step) + 1)
        c = 0.5 * (_resample(L, n) + _resample(R, n))
        ids.append(int(k)); cls.append(c); inter.append(bool(ls.get("is_intersection", False)))
        succ[int(k)] = [int(s) for s in ls.get("successors", [])]
    pts = np.concatenate(cls)
    seg = np.concatenate([np.full(len(c), i) for i, c in enumerate(cls)])
    tan = np.concatenate([np.gradient(c, axis=0) / np.maximum(np.linalg.norm(np.gradient(c, axis=0), axis=1, keepdims=True), 1e-6)
                          for c in cls])
    return dict(ids=ids, centerlines=cls, succ=succ, inter=np.array(inter), pts=pts, seg=seg, tan=tan)


def lane_query(lanes, q, heading, max_dist=4.0, min_cos=0.5):
    """q [N,2], heading [N,2] unit -> features [N,5]:
    (found, lateral offset, cos(lane, heading), curvature ahead (1/m, 5 m), in_intersection)"""
    out = np.zeros((len(q), 5), np.float32)
    if lanes is None:
        return out
    d = np.linalg.norm(lanes["pts"][None] - q[:, None], axis=-1)          # [N, P]
    cos = (lanes["tan"][None] * heading[:, None]).sum(-1)
    d = np.where(cos >= min_cos, d, np.inf)
    j = d.argmin(1)
    for i in range(len(q)):
        if not np.isfinite(d[i, j[i]]) or d[i, j[i]] > max_dist:
            continue
        t = lanes["tan"][j[i]]; nrm = np.array([-t[1], t[0]])
        off = float((q[i] - lanes["pts"][j[i]]) @ nrm)
        s = lanes["seg"][j[i]]
        same = np.where(lanes["seg"] == s)[0]
        k = min(same[-1], j[i] + 5)
        t2 = lanes["tan"][k]
        curv = float(np.arctan2(t[0] * t2[1] - t[1] * t2[0], t @ t2)) / max(k - j[i], 1)
        out[i] = (1.0, off, cos[i, j[i]], curv, float(lanes["inter"][s]))
    return out
