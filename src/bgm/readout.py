"""v010 (docs/v010.md): point readouts of a Gaussian-mixture belief, and the distance between two oriented boxes."""
import numpy as np
import torch


def geo_median(pi, mu, cov, n=1024, iters=200, seed=0):
    """Geometric median of each mixture (Bayes point estimate for the Euclidean error): Weiszfeld on n samples per row,
    started at the mixture mean. pi [N,M], mu [N,M,2], cov [N,M,2,2] -> [N,2]."""
    g = torch.Generator().manual_seed(seed)
    c = torch.multinomial(pi, n, replacement=True, generator=g)                          # [N,n]
    A = torch.linalg.cholesky(cov)
    row = torch.arange(len(pi))[:, None]
    x = mu[row, c] + (A[row, c] @ torch.randn(len(pi), n, 2, 1, generator=g))[..., 0]
    y = (pi[..., None] * mu).sum(1)
    for _ in range(iters):
        w = 1 / (x - y[:, None]).norm(dim=-1).clamp_min(1e-4)
        y1 = (w[..., None] * x).sum(1) / w.sum(1, keepdim=True)
        done = (y1 - y).norm(dim=-1).max() < 1e-4
        y = y1
        if done:
            break
    return y


def corners(c, length, width, yaw):
    """Corners of oriented boxes, in order. c [N,2], length / width / yaw [N] -> [N,4,2]."""
    s = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) / 2
    loc = np.stack([s[None, :, 0] * np.asarray(length)[:, None], s[None, :, 1] * np.asarray(width)[:, None]], -1)
    co, si = np.cos(yaw), np.sin(yaw)
    R = np.stack([np.stack([co, si], -1), np.stack([-si, co], -1)], 1)                    # rows: the box axes
    return np.asarray(c)[:, None] + loc @ R


def box_dist(P, Q):
    """Distance between boxes P and Q ([N,4,2] corners); 0 when they overlap."""
    sep = np.zeros(len(P), bool)
    for A in (P, Q):
        for e in (0, 1):
            ax = A[:, e + 1] - A[:, e]
            p, q = (P * ax[:, None]).sum(-1), (Q * ax[:, None]).sum(-1)
            sep |= (p.max(1) < q.min(1)) | (q.max(1) < p.min(1))
    d = np.full(len(P), np.inf)
    for A, B in ((P, Q), (Q, P)):                                                         # corners of A to edges of B
        for i in range(4):
            a, ab = B[:, i][:, None], (B[:, (i + 1) % 4] - B[:, i])[:, None]
            t = np.clip(((A - a) * ab).sum(-1) / (ab ** 2).sum(-1), 0, 1)
            d = np.minimum(d, np.linalg.norm(A - a - t[..., None] * ab, axis=-1).min(1))
    return np.where(sep, d, 0.0)


def last_seen(det):
    """Index of the latest detected step at or before every step. det [N,K] bool, det[:, 0] True -> [N,K] long."""
    return torch.where(det, torch.arange(det.shape[1]), 0).cummax(1).values


def coast(p, v, last, t):
    """Constant-velocity position from the state at step `last`. p, v [N,K,2], last [N,K], t [N,K] times -> [N,K,2]."""
    i = last[..., None].expand_as(p)
    return p.gather(1, i) + v.gather(1, i) * (t - t.gather(1, last))[..., None]


def past_velocity(t, z, vz, k=None, window=None, drop=0):
    """Velocity from the detections of one track (oldest first: times t [n], positions z [n,2], velocities vz [n,2]),
    without the last `drop`: median of the last k detected velocities, or slope of the positions over the last `window`
    seconds. None when too few detections are left."""
    n = len(t) - drop
    if n < (1 if k else 2):
        return None
    t, z, vz = t[:n], z[:n], vz[:n]
    if k:
        return np.median(vz[-k:], 0)
    s = t >= t[-1] - window - 0.05                                                       # key frames are not exactly 0.5 s apart
    if s.sum() < 2:
        return None
    c = t[s] - t[s].mean()
    return (c[:, None] * z[s]).sum(0) / (c ** 2).sum()


def partial_view(score, radius):
    """Is the last detection of a track weak or small against the earlier ones (score [n], box radius [n])?"""
    return len(score) > 1 and bool(score[-1] < 0.5 * np.median(score[:-1]) or radius[-1] < 0.8 * np.median(radius[:-1]))
