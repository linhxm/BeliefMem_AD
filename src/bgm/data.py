"""Per-track feature sequences shared by every memory model, and the memory-saving slimming of a log.

A log is a dict of per-track / per-frame arrays built by nusc.scene_log (tracks, detections, occluders, ego pose).
cv_features adds, for every (track, frame) of a track's window, the features read by the deep sequence models
(constant-velocity anchor from the last detection, time since detection, visibility, class, ...); slim keeps the
64 occluders nearest to the ego (memory) and stores X as float16.
"""
import numpy as np
import torch

from .geometry import visibility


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


def add_candidates(L, gate=4.0):
    """v009: the ignored detections. cand [N, T, 8]; on every window frame without a matched detection, the nearest
    detection within `gate` m of the CV anchor, of the same class group and matched to no track, as
    (present, dx / 5, dy / 5, score): slots 0-3 = other fine class (car / truck ...), 4-7 = same fine class.
    A same-class detection within 2 m of the object would have been matched (nusc.MATCH), so slots 4-7 carry label
    information (the object is NOT there); slots 0-3 do not."""
    N, T = L["det"].shape
    C = np.zeros((N, T, 8), np.float32)
    for f, D in enumerate(L["dets"]):
        n, j = np.where(L["valid"][:, f] & ~L["det"][:, f])[0], np.where(D["gt"] < 0)[0]
        if len(n) == 0 or len(j) == 0:
            continue
        off = D["z"][j][None] - L["anchor"][n, f][:, None]
        dist = np.linalg.norm(off, axis=-1)
        dist[(L["cls"][n][:, None] != D["cls"][j][None]) | (dist > gate)] = np.inf
        same = L["fcls"][n][:, None] == D["fcls"][j][None]
        for s, m in enumerate((~same, same)):
            d = np.where(m, dist, np.inf); b = d.argmin(1); ok = np.isfinite(d.min(1))
            C[n[ok], f, 4 * s:4 * s + 4] = np.c_[np.ones(ok.sum()), off[ok, b[ok]] / 5.0, D["score"][j][b[ok]]]
    L["cand"] = C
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
