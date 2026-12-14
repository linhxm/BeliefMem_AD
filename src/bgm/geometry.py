"""BEV visibility features for a query point, given the other objects as occluders.

Every object is approximated by a disk (radius = half of its BEV diagonal). For a
query point q seen from the ego position e, K rays are cast across the angular
extent of a nominal box of radius rho_q centred at q. A ray is blocked if some
other disk that is nearer than q intersects it. Features:

  range_n   : |q - e| / ROI
  occ_frac  : fraction of the K rays that are blocked
  in_roi    : 1 if |q - e| <= ROI

Only annotated road users act as occluders (no buildings, no LiDAR free space);
this is a stated limitation of v001.
"""
import math
import torch

ROI = 50.0
N_RAYS = 8


def visibility(q, rho_q, ego, occ, occ_valid, self_idx=None, n_rays=N_RAYS):
    """
    q        : [..., 2] query points (city frame)
    rho_q    : [...]    nominal radius of the queried object
    ego      : [2]      ego position for this frame
    occ      : [M, 3]   occluder disks (x, y, radius)
    occ_valid: [M] bool
    self_idx : [...] long, index of the queried object in `occ` (excluded), or None
    returns  : [..., 3] (range_n, occ_frac, in_roi)
    """
    d = q - ego                                    # [...,2]
    r = d.norm(dim=-1).clamp_min(1e-3)             # [...]
    phi = torch.atan2(d[..., 1], d[..., 0])        # [...]
    half = torch.atan(rho_q / r)                   # angular half width
    k = torch.linspace(-1.0, 1.0, n_rays, dtype=q.dtype)
    rays = phi[..., None] + half[..., None] * k    # [..., K]

    od = occ[:, :2] - ego                          # [M,2]
    orr = od.norm(dim=-1).clamp_min(1e-3)          # [M]
    oth = torch.atan2(od[:, 1], od[:, 0])          # [M]
    oal = torch.asin((occ[:, 2] / orr).clamp(max=1.0))  # angular radius [M]

    diff = rays[..., None] - oth                   # [..., K, M]
    diff = torch.remainder(diff + math.pi, 2 * math.pi) - math.pi
    hit = diff.abs() < oal
    nearer = (orr + occ[:, 2]) < r[..., None]      # occluder fully in front [..., M]
    ok = occ_valid & nearer
    if self_idx is not None:
        m = occ.shape[0]
        not_self = torch.arange(m) != self_idx[..., None]
        ok = ok & not_self
    blocked = (hit & ok[..., None, :]).any(-1)     # [..., K]
    occ_frac = blocked.to(q.dtype).mean(-1)
    return torch.stack([r / ROI, occ_frac, (r <= ROI).to(q.dtype)], dim=-1)
