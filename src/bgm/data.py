"""Argoverse 2 annotations -> per-log tensors + a simulated detector.

Per log we keep every annotated object as an occluder, and the road users of
CLASSES as tracks. A detector is simulated from ground truth with a fixed seed:

  p_det   = sigmoid(2 * (log1p(pts) - log1p(3)))       (pts = LiDAR points in box)
  z       = true centre + N(0, s_pos^2 I),  s_pos = 0.15 + 0.01 r + 0.5 / sqrt(1 + pts)
  v_obs   = true velocity + N(0, s_vel^2 I), s_vel = 0.3 + 0.02 r
  score   = clip(p_det + N(0, 0.05^2))

Only objects inside the ROI (50 m from ego) can be detected. Association is
oracle (detections carry the track id): v001 isolates the memory problem.

Labels per track and frame:
  exist[t] = annotated at t and inside ROI
A track's sequence starts at its first detection and ends H frames after its
last 'exist' frame (or at the end of the log) so that ghosts can be measured.
"""
import os, glob, zlib
import numpy as np
import pandas as pd
import torch

from .geometry import visibility, ROI

CLASS_MAP = {"REGULAR_VEHICLE": 0, "LARGE_VEHICLE": 0, "TRUCK": 0, "BUS": 0, "BOX_TRUCK": 0,
             "VEHICULAR_TRAILER": 0, "TRUCK_CAB": 0, "SCHOOL_BUS": 0, "ARTICULATED_BUS": 0,
             "PEDESTRIAN": 1, "WHEELCHAIR": 1, "STROLLER": 1,
             "BICYCLIST": 2, "MOTORCYCLIST": 2, "BICYCLE": 2, "MOTORCYCLE": 2}
CLASS_NAMES = ["vehicle", "pedestrian", "cyclist"]
H_AFTER = 50          # frames kept after the last exist frame (5 s)


def _quat_R(q):
    qw, qx, qy, qz = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz); R[:, 0, 1] = 2 * (qx * qy - qz * qw); R[:, 0, 2] = 2 * (qx * qz + qy * qw)
    R[:, 1, 0] = 2 * (qx * qy + qz * qw); R[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz); R[:, 1, 2] = 2 * (qy * qz - qx * qw)
    R[:, 2, 0] = 2 * (qx * qz - qy * qw); R[:, 2, 1] = 2 * (qy * qz + qx * qw); R[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)
    return R


def load_log(log_dir):
    a = pd.read_feather(os.path.join(log_dir, "annotations.feather"))
    p = pd.read_feather(os.path.join(log_dir, "city_SE3_egovehicle.feather")).set_index("timestamp_ns")
    ts = np.sort(a.timestamp_ns.unique())
    T = len(ts)
    tidx = {t: i for i, t in enumerate(ts)}
    pe = p.loc[ts]
    Re = _quat_R(pe[["qw", "qx", "qy", "qz"]].to_numpy())
    te = pe[["tx_m", "ty_m", "tz_m"]].to_numpy()
    fi = a.timestamp_ns.map(tidx).to_numpy()
    loc = a[["tx_m", "ty_m", "tz_m"]].to_numpy()
    city = np.einsum("nij,nj->ni", Re[fi], loc) + te[fi]
    a = a.assign(f=fi, cx=city[:, 0], cy=city[:, 1],
                 rad=0.5 * np.hypot(a.length_m.to_numpy(), a.width_m.to_numpy()))

    # occluders: every annotated object
    counts = np.bincount(fi, minlength=T)
    M = counts.max()
    occ = np.zeros((T, M, 3), np.float32); occ_valid = np.zeros((T, M), bool)
    slot = np.zeros(len(a), np.int64)
    order = np.argsort(fi, kind="stable")
    pos_in_frame = np.zeros(T, np.int64)
    for i in order:
        f = fi[i]; s = pos_in_frame[f]; pos_in_frame[f] += 1
        occ[f, s] = (a.cx.iat[i], a.cy.iat[i], a.rad.iat[i]); occ_valid[f, s] = True; slot[i] = s

    # tracks
    a = a.assign(slot=slot)
    tr = a[a.category.isin(CLASS_MAP)]
    uuids = tr.track_uuid.unique()
    N = len(uuids)
    uid = {u: i for i, u in enumerate(uuids)}
    ti = tr.track_uuid.map(uid).to_numpy()
    pos = np.full((N, T, 2), np.nan, np.float32)
    pts = np.zeros((N, T), np.float32)
    self_slot = np.full((N, T), -1, np.int64)
    pos[ti, tr.f] = tr[["cx", "cy"]].to_numpy()
    pts[ti, tr.f] = tr.num_interior_pts.to_numpy()
    self_slot[ti, tr.f] = tr.slot.to_numpy()
    cls = np.zeros(N, np.int64); rad = np.zeros(N, np.float32)
    first = tr.groupby(ti).first()
    cls[first.index] = first.category.map(CLASS_MAP).to_numpy()
    rad[first.index] = tr.groupby(ti).rad.median().to_numpy()
    present = ~np.isnan(pos[..., 0])

    t_sec = (ts - ts[0]) / 1e9
    vel = np.full_like(pos, np.nan)
    for n in range(N):
        idx = np.where(present[n])[0]
        if len(idx) >= 2:
            tt = t_sec[idx]
            vel[n, idx, 0] = np.gradient(pos[n, idx, 0], tt)
            vel[n, idx, 1] = np.gradient(pos[n, idx, 1], tt)
        elif len(idx) == 1:
            vel[n, idx] = 0.0
    ego = te[:, :2].astype(np.float32)
    ego_cs = np.stack([Re[:, 0, 0], Re[:, 1, 0]], 1)                       # cos, sin of ego yaw
    ego_cs = (ego_cs / np.linalg.norm(ego_cs, axis=1, keepdims=True)).astype(np.float32)
    rng_ = np.linalg.norm(np.nan_to_num(pos) - ego[None], axis=-1)
    exist = present & (rng_ <= ROI)
    return dict(name=os.path.basename(log_dir), T=T, t=t_sec.astype(np.float32), ego=ego, ego_cs=ego_cs, ts=ts,
                occ=occ, occ_valid=occ_valid, pos=pos, vel=vel.astype(np.float32), pts=pts,
                self_slot=self_slot, cls=cls, rad=rad, exist=exist, rng=rng_.astype(np.float32))


def subsample(L, stride):
    """Keep every stride-th frame of a loaded log (v004: AV2 at 2 Hz with stride 5), before the detector simulation."""
    if stride == 1:
        return L
    for k in ("t", "ego", "ego_cs", "ts", "occ", "occ_valid"):
        L[k] = L[k][::stride]
    for k in ("pos", "vel", "pts", "self_slot", "exist", "rng"):
        L[k] = L[k][:, ::stride]
    L["T"] = len(L["t"])
    return L


def simulate_detector(L, seed=0, after=H_AFTER, pd_coef=None):
    """pd_coef = (a, b): p_det = sigmoid(a + b log1p(pts)) instead of the AV2 curve (v004: fitted to CenterPoint on nuScenes)."""
    h = zlib.crc32(L["name"].encode()) ^ seed
    rs = np.random.default_rng(h)
    pts, exist, r = L["pts"], L["exist"], L["rng"]
    lg = 2.0 * (np.log1p(pts) - np.log1p(3.0)) if pd_coef is None else pd_coef[0] + pd_coef[1] * np.log1p(pts)
    pdet = 1.0 / (1.0 + np.exp(-lg))
    det = exist & (rs.random(pts.shape) < pdet)
    s_pos = 0.15 + 0.01 * r + 0.5 / np.sqrt(1.0 + pts)
    s_vel = 0.3 + 0.02 * r
    z = np.nan_to_num(L["pos"]) + rs.standard_normal(L["pos"].shape) * s_pos[..., None]
    vz = np.nan_to_num(L["vel"]) + rs.standard_normal(L["pos"].shape) * s_vel[..., None]
    score = np.clip(pdet + 0.05 * rs.standard_normal(pts.shape), 0, 1)
    L.update(det=det, z=z.astype(np.float32), vz=vz.astype(np.float32),
             score=score.astype(np.float32), pdet=pdet.astype(np.float32))
    # sequence window per track
    T = L["T"]
    start = np.full(len(det), -1); end = np.full(len(det), -1)
    for n in range(len(det)):
        d = np.where(det[n])[0]
        if len(d) == 0:
            continue
        e = np.where(exist[n])[0]
        start[n] = d[0]
        end[n] = min(T - 1, e[-1] + after)
    L.update(start=start, end=end)
    return L


@torch.no_grad()
def cv_features(L):
    """Per (track, frame) features computed at the constant-velocity extrapolation
    of the last detection. Shared by all learned sequence baselines."""
    N, T = L["det"].shape
    F = 14
    X = np.zeros((N, T, F), np.float32)
    anchor = np.zeros((N, T, 2), np.float32)
    valid = np.zeros((N, T), bool)
    occ = torch.from_numpy(L["occ"]); ov = torch.from_numpy(L["occ_valid"])
    ego = torch.from_numpy(L["ego"]); t = L["t"]
    z, vz, det = L["z"], L["vz"], L["det"]
    last_z = np.zeros((N, 2), np.float32); last_v = np.zeros((N, 2), np.float32)
    last_t = np.zeros(N, np.float32); ndet = np.zeros(N, np.float32)
    seen = np.zeros(N, bool)
    for f in range(T):
        on = (L["start"] <= f) & (f <= L["end"]) & (L["start"] >= 0)
        pred = last_z + last_v * (t[f] - last_t)[:, None]
        innov = np.where(det[:, f, None] & seen[:, None], (z[:, f] - pred) / 5.0, 0.0)
        upd = det[:, f]
        last_z[upd] = z[upd, f]; last_v[upd] = vz[upd, f]; last_t[upd] = t[f]
        ndet += upd; seen |= upd
        anc = last_z + last_v * (t[f] - last_t)[:, None]
        idx = np.where(on)[0]
        if len(idx) == 0:
            continue
        q = torch.from_numpy(anc[idx]); rho = torch.from_numpy(L["rad"][idx])
        ss = torch.from_numpy(L["self_slot"][idx, f])
        vis = visibility(q, rho, ego[f], occ[f], ov[f], self_idx=ss).numpy()
        tau = t[f] - last_t[idx]
        oh = np.eye(3, dtype=np.float32)[L["cls"][idx]]
        X[idx, f] = np.c_[det[idx, f], last_v[idx] / 10.0, tau / 5.0,
                          np.linalg.norm(last_v[idx], axis=1) / 10.0,
                          np.where(det[idx, f], L["score"][idx, f], 0.0),
                          vis, oh, np.log1p(ndet[idx]) / 5.0, np.linalg.norm(innov[idx], axis=1)]
        anchor[idx, f] = anc[idx]; valid[idx, f] = True
    L.update(X=X, anchor=anchor, valid=valid)
    return L


def slim(L, max_occ=64, radius=60.0):
    """Keep at most `max_occ` occluders per frame, nearest to ego within `radius`.
    Objects farther than the ROI (50 m) + margin cannot occlude anything inside the ROI,
    so visibility features are unchanged; memory and compute drop. X -> float16."""
    occ, ov, ego = L["occ"], L["occ_valid"], L["ego"]
    T, M, _ = occ.shape
    d = np.linalg.norm(occ[..., :2] - ego[:, None], axis=-1)
    d = np.where(ov & (d <= radius), d, np.inf)
    order = np.argsort(d, axis=1)[:, :max_occ]
    keep_n = min(max_occ, M)
    new_occ = np.take_along_axis(occ, order[..., None], 1)[:, :keep_n]
    new_ov = np.take_along_axis(d, order, 1)[:, :keep_n] < np.inf
    remap = np.full((T, M + 1), -1, np.int64)                 # last column handles slot -1
    remap[np.arange(T)[:, None], order[:, :keep_n]] = np.arange(keep_n)[None]
    ss = L["self_slot"]
    L["self_slot"] = remap[np.arange(T)[None, :], np.where(ss < 0, M, ss)]
    L["occ"], L["occ_valid"] = new_occ.astype(np.float32), new_ov
    if L["X"].dtype != np.float16:
        L["X"] = L["X"].astype(np.float16)
    return L


def build_split(root, split, max_logs=None, seed=0, cache=None, version="v1", cache_dir=None, skip=0, stride=1):
    """version 'v2' keeps only logs with lidar_depth.npz and adds LiDAR + lane features.
    skip drops the first eligible logs (dev split = train logs held out after the training logs).
    cache_dir names the cache after the logs actually used (<split>_<n>[_v2].pt, or <split>_<skip>+<n>...).
    A cache is used only if it holds exactly the eligible logs; otherwise it is rebuilt
    (adding LiDAR to more logs used to load a stale cache silently).
    stride > 1 keeps every stride-th frame (v004 frame-rate study; cache name gets _s<stride>)."""
    assert stride == 1 or version == "v1", "frame subsampling is implemented for v1 features only"
    dirs = sorted(glob.glob(os.path.join(root, split, "*")))
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "annotations.feather"))]
    if version == "v2":
        from .features_v2 import add_v2
        dirs = [d for d in dirs if os.path.exists(os.path.join(d, "lidar_depth.npz"))]
    dirs = dirs[skip:skip + max_logs] if max_logs else dirs[skip:]
    if cache_dir:
        n = f"{skip}+{len(dirs)}" if skip else f"{len(dirs)}"
        cache = os.path.join(cache_dir, f"{split}_{n}{'_v2' if version == 'v2' else ''}{f'_s{stride}' if stride > 1 else ''}.pt")
    if cache and os.path.exists(cache):
        logs = torch.load(cache, weights_only=False)
        if [L["name"] for L in logs] == [os.path.basename(d) for d in dirs]:
            return [slim(L) for L in logs]
        print(f"  cache {cache} does not match the eligible logs: rebuilding", flush=True)
        del logs
    logs = []
    for i, d in enumerate(dirs):
        L = cv_features(simulate_detector(subsample(load_log(d), stride), seed, after=H_AFTER // stride))
        if version == "v2":
            L = add_v2(L, d)
        keep = L["start"] >= 0
        for k in ("pos", "vel", "pts", "self_slot", "cls", "rad", "exist", "rng", "det", "z", "vz",
                  "score", "pdet", "start", "end", "X", "anchor", "valid"):
            L[k] = L[k][keep]
        logs.append(L)
        if (i + 1) % 50 == 0:
            print(f"  {split}: {i + 1}/{len(dirs)} logs", flush=True)
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        torch.save(logs, cache)
    return [slim(L) for L in logs]
