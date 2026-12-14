"""v002 features shared by every model: LiDAR evidence and lane context.

LiDAR (per query point, K rays across the object's angular width, polar first-hit map):
  free  : ray passes beyond the object  -> evidence of absence
  occl  : ray stopped before the object -> no measurement
  hit   : first hit at the object range  -> evidence of presence
Lanes (nearest lane point whose direction agrees with the heading):
  found, lateral offset (m, /2), cos(lane, heading), curvature ahead (1/m, *10), in_intersection
"""
import math
import numpy as np
import torch

from .lidar import N_BINS
from .maps import load_lanes

LIDAR_DIM, LANE_DIM = 3, 5


SPREAD = 0.6   # rays span +-0.6 * half-diagonal: the full half-diagonal makes edge rays miss the object


def lidar_feats(q, rho, ego, ego_cs, depth, n_rays=8, margin=1.0, spread=SPREAD):
    """q [N,S,2] city, rho [N], ego [N,2], ego_cs [N,2] (cos, sin of ego yaw), depth [N,720] -> [N,S,3]
    Height band of the depth map 0.3-3.0 m kept after a check on re-downloaded sweeps
    (hit rate on objects with >50 LiDAR points: 0.64 vs 0.53 for 0.6-2.5 m and 0.23 for 1.0-2.5 m)."""
    rho = rho * spread
    d = q - ego[:, None]
    c, s = ego_cs[:, 0:1], ego_cs[:, 1:2]
    xe = c * d[..., 0] + s * d[..., 1]; ye = -s * d[..., 0] + c * d[..., 1]          # city -> ego
    r = torch.sqrt(xe * xe + ye * ye).clamp_min(1e-3)
    phi = torch.atan2(ye, xe)
    half = torch.atan(rho[:, None] / r)
    rays = phi[..., None] + half[..., None] * torch.linspace(-1, 1, n_rays)
    b = (((rays + math.pi) / (2 * math.pi) * N_BINS).long()) % N_BINS                 # [N,S,K]
    dd = torch.gather(depth[:, None, :].expand(-1, b.shape[1], -1), 2, b)
    rr = r[..., None]; rh = rho[:, None, None]
    free = dd > rr + rh + margin
    occl = dd < rr - rh - margin
    hit = ~free & ~occl
    return torch.stack([free.float().mean(-1), occl.float().mean(-1), hit.float().mean(-1)], -1)


def lane_arrays(log_dir):
    L = load_lanes(log_dir)
    if L is None:
        return None
    pts, tan, seg = L["pts"], L["tan"], L["seg"]
    curv = np.zeros(len(pts), np.float32)
    for sgi in np.unique(seg):
        idx = np.where(seg == sgi)[0]
        for j, i in enumerate(idx):
            k = idx[min(j + 5, len(idx) - 1)]
            t1, t2 = tan[i], tan[k]
            ang = math.atan2(t1[0] * t2[1] - t1[1] * t2[0], float(t1 @ t2))
            dist = max(float(np.linalg.norm(pts[k] - pts[i])), 1e-3)
            curv[i] = ang / dist if k != i else 0.0
    inter = L["inter"][seg].astype(np.float32)
    return dict(lp=pts.astype(np.float32), lt=tan.astype(np.float32), lc=curv, li=inter)


def lane_feats(q, heading, lanes, max_dist=4.0, min_cos=0.5):
    """q [N,2], heading [N,2] (zero vector = unknown), lanes dict of tensors -> [N,5]"""
    if lanes is None or lanes["lp"].shape[0] == 0:
        return torch.zeros(q.shape[0], LANE_DIM)
    d = torch.cdist(q, lanes["lp"])                                   # [N,P]
    hn = heading.norm(dim=-1, keepdim=True)
    known = hn[:, 0] > 0.5
    h = heading / hn.clamp_min(1e-6)
    cos = h @ lanes["lt"].T                                           # [N,P]
    ok = torch.where(known[:, None], cos >= min_cos, torch.ones_like(cos, dtype=torch.bool))
    d = torch.where(ok, d, torch.full_like(d, 1e9))
    dm, j = d.min(1)
    found = (dm <= max_dist).float()
    t = lanes["lt"][j]; nrm = torch.stack([-t[:, 1], t[:, 0]], -1)
    off = ((q - lanes["lp"][j]) * nrm).sum(-1)
    c = torch.where(known, (h * t).sum(-1), torch.zeros_like(off))
    out = torch.stack([found, off / 2.0, c, lanes["lc"][j] * 10.0, lanes["li"][j]], -1)
    return out * found[:, None]


@torch.no_grad()
def add_v2(L, log_dir):
    """Attach LiDAR depth, lanes and the 8 extra features at the CV anchor to a v1 log dict."""
    import os
    z = np.load(os.path.join(log_dir, "lidar_depth.npz"))
    pos = {int(t): i for i, t in enumerate(z["ts"])}
    idx = np.array([pos.get(int(t), -1) for t in L["ts"]])
    depth = np.full((L["T"], N_BINS), 1e4, np.float16)
    depth[idx >= 0] = z["depth"][idx[idx >= 0]]
    L["depth"] = depth
    la = lane_arrays(log_dir)
    L["lanes"] = la
    lt = None if la is None else {k: torch.from_numpy(v) for k, v in la.items()}
    N, T, _ = L["X"].shape
    extra = np.zeros((N, T, LIDAR_DIM + LANE_DIM), np.float32)
    dep = torch.from_numpy(depth.astype(np.float32)); ego = torch.from_numpy(L["ego"]); ecs = torch.from_numpy(L["ego_cs"])
    anc = torch.from_numpy(L["anchor"].astype(np.float32))
    lastv = torch.from_numpy(L["X"][..., 1:3].astype(np.float32) * 10.0)
    for f in range(T):
        idxs = np.where(L["valid"][:, f])[0]
        if len(idxs) == 0:
            continue
        ii = torch.from_numpy(idxs)
        q = anc[ii, f]
        lf = lidar_feats(q[:, None], torch.from_numpy(L["rad"][idxs]), ego[f].expand(len(idxs), 2),
                         ecs[f].expand(len(idxs), 2), dep[f].expand(len(idxs), N_BINS))[:, 0]
        nf = lane_feats(q, lastv[ii, f], lt)
        extra[idxs, f] = torch.cat([lf, nf], -1).numpy()
    L["X"] = np.concatenate([L["X"].astype(np.float32), extra], -1).astype(np.float16)
    return L
