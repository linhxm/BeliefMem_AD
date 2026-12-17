"""Learned existence on a tracker's own tracks (v003 GĐ3b).

Rows come from scripts/polymot_dump.py: one row per (frame, live Poly-MOT track). Each row gets causal features and,
if it is written out (tsu <= 1, as Poly-MOT's punish_num = 1), a label: 1 when Hungarian matching of the frame's
written rows to devkit-valid GT (>= 1 LiDAR/radar point, inside the class range, same class, centre <= 2 m) pairs it.
Models score every written row; boxes, ids and association stay Poly-MOT's.
  BGMT : Bernoulli existence with learned birth, survival P_S, detection P_D (visibility), detection likelihood
         ratio Lambda, a small GRU context, and an output factor q (P(row is scoreable | object real)).
  GRUT : free-form GRU on the same features (the unstructured control).
  BFT  : classical Bernoulli: per-class constants, Lambda from the detection score only, no visibility or context.
"""
import json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.optimize import linear_sum_assignment

from .geometry import visibility
from .nusc_amota import RANGE   # devkit class_range, Poly-MOT label order

NAMES = ["bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck"]   # Poly-MOT labels
PM2META = np.array([6, 2, 0, 5, 4, 3, 1])     # Poly-MOT label -> class index of prepared/meta.pkl
DIST = 2.0
# feature layout
F_M, F_S, F_SLAST, F_TSU, F_AGE, F_HIT, F_SPD, F_INN, F_BIRTH = range(9)
F_VIS = slice(9, 12)                 # range_n, occ_frac, in_roi
F_CLS = slice(12, 19)                # one-hot, Poly-MOT label order
NF = 19


def build_rows(dump_dir, logs, gtf):
    """Features, labels and track structure for every row of one dump. logs: {scene name: cached nuScenes log};
    gtf: {scene name: list over frames of (ids, xy, label)} of devkit-valid GT (scripts/gd3b.py: eval_gt)."""
    scenes = json.load(open(os.path.join(dump_dir, "scenes.json")))
    D = dict(np.load(os.path.join(dump_dir, "polymot_dump.npz")))
    n = len(D["tid"])
    tok_f = {t: f for sc in scenes for f, t in enumerate(sc["samples"])}
    f_of = np.array([tok_f[t] for t in D["sample"]])
    X = np.zeros((n, NF), np.float32); y = np.full(n, -1, np.int8)
    for si, sc in enumerate(scenes):
        L = logs[sc["name"]]
        idx = np.where(D["scene"] == si)[0]
        # ---- per-track history features (rows of a track are consecutive frames)
        for t in np.unique(D["tid"][idx]):
            i = idx[D["tid"][idx] == t]; i = i[np.argsort(f_of[i])]
            m = D["matched"][i]
            X[i, F_M] = m; X[i, F_S] = np.where(m, D["det_score"][i], 0)
            k = np.maximum.accumulate(np.where(m, np.arange(len(i)), 0))
            X[i, F_SLAST] = D["det_score"][i][k]
            X[i, F_TSU] = np.minimum(D["tsu"][i], 10) / 10
            X[i, F_AGE] = np.arange(len(i)) / 40
            X[i, F_HIT] = np.cumsum(m) / np.arange(1, len(i) + 1)
            X[i, F_SPD] = np.linalg.norm(D["vel"][i], axis=-1) / 10
            X[i[0], F_BIRTH] = 1
            if len(i) > 1:
                dt = np.diff(L["t"][f_of[i]])
                pred = D["trans"][i[:-1], :2] + D["vel"][i[:-1]] * dt[:, None]
                inn = np.linalg.norm(D["det_xy"][i[1:]] - pred, axis=-1) / 2
                X[i[1:], F_INN] = np.where(m[1:], np.minimum(inn, 5), 0)
        X[idx, F_CLS] = np.eye(7, dtype=np.float32)[D["label"][idx]]
        # ---- per-frame visibility and labels
        for f in range(L["T"]):
            j = idx[f_of[idx] == f]
            if not len(j):
                continue
            q = torch.as_tensor(D["trans"][j, :2], dtype=torch.float32)
            rad = torch.as_tensor(0.5 * np.hypot(D["size"][j, 0], D["size"][j, 1]), dtype=torch.float32)
            occ, ov = torch.as_tensor(L["occ"][f]), torch.as_tensor(L["occ_valid"][f])
            d = torch.cdist(q, occ[:, :2]); d[:, ~ov] = np.inf
            sd, si_ = d.min(1)
            self_idx = torch.where(sd < rad + 1.0, si_, torch.full_like(si_, -1))
            X[j, F_VIS] = visibility(q, rad, torch.as_tensor(L["ego"][f]), occ, ov, self_idx).numpy()
            # labels for the written rows (tsu <= 1), devkit-valid GT only
            w = j[D["tsu"][j] <= 1]
            y[w] = 0
            gid, gxy, gl = gtf[sc["name"]][f]
            if not len(gid) or not len(w):
                continue
            dd = np.linalg.norm(D["trans"][w, None, :2] - gxy[None], axis=-1)
            cost = np.where((dd < DIST) & (D["label"][w][:, None] == gl[None]), dd, 1e6)
            r, c = linear_sum_assignment(cost)
            y[w[r[cost[r, c] < 1e6]]] = 1
    return dict(X=X, y=y, scene=D["scene"], tid=D["tid"], f=f_of, tsu=D["tsu"], matched=D["matched"], score=D["score"])


def to_tracks(R):
    """Pad rows into [tracks, T] sequences. Returns tensors and the row index of each (track, step)."""
    key = R["scene"].astype(np.int64) * 10_000_000 + R["tid"].astype(np.int64)
    o = np.lexsort((R["f"], key)); ks = key[o]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; ends = np.r_[starts[1:], len(ks)]
    N, T = len(starts), int((ends - starts).max())
    ridx = np.full((N, T), -1, np.int64)
    for n, (a, b) in enumerate(zip(starts, ends)):
        ridx[n, :b - a] = o[a:b]
    valid = ridx >= 0
    X = np.zeros((N, T, NF), np.float32); X[valid] = R["X"][ridx[valid]]
    y = np.full((N, T), -1, np.int8); y[valid] = R["y"][ridx[valid]]
    return dict(X=torch.as_tensor(X), y=torch.as_tensor(y), valid=torch.as_tensor(valid), ridx=ridx)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def _bern(rm, pd, lam, det):
    """Bernoulli existence update with an associated detection (likelihood ratio lam) or a miss."""
    hit = rm * (pd * lam + 1 - pd) / (rm * pd * lam + 1 - rm * pd).clamp_min(1e-6)
    miss = rm * (1 - pd) / (1 - rm * pd).clamp_min(1e-6)
    return torch.where(det, hit, miss)


class BGMT(nn.Module):
    def __init__(self, hid=16):
        super().__init__()
        self.hid = hid
        self.gru = nn.GRUCell(NF, hid)
        self.f_b = mlp(NF, 32, 1)
        self.f_s = mlp(3 + 7 + 2 + hid, 32, 1)            # vis, class, age, speed, h
        self.f_d = mlp(3 + 7 + hid, 32, 1)                # vis, class, h
        self.f_l = mlp(2 + 7 + 1 + hid, 32, 1)            # score, innovation, class, range, h
        self.f_q = mlp(3 + 1 + 1 + 7, 16, 1)              # vis, tsu, matched, class
        nn.init.constant_(self.f_s[-1].bias, 3.0)

    def forward(self, X):
        N, T, _ = X.shape
        h = torch.zeros(N, self.hid); r = None; out = []
        for t in range(T):
            x = X[:, t]
            vis, cls = x[:, F_VIS], x[:, F_CLS]
            if t == 0:
                r = torch.sigmoid(self.f_b(x)[:, 0])
            else:
                ps = torch.sigmoid(self.f_s(torch.cat([vis, cls, x[:, F_AGE:F_AGE + 1], x[:, F_SPD:F_SPD + 1], h], -1))[:, 0])
                pd = torch.sigmoid(self.f_d(torch.cat([vis, cls, h], -1))[:, 0])
                lam = torch.exp(self.f_l(torch.cat([x[:, F_S:F_S + 1], x[:, F_INN:F_INN + 1], cls, vis[:, :1], h], -1))[:, 0].clamp(-10, 10))
                r = _bern(ps * r, pd, lam, x[:, F_M] > 0.5)
            r = r.clamp(1e-5, 1 - 1e-5)
            h = self.gru(x, h)
            q = torch.sigmoid(self.f_q(torch.cat([vis, x[:, F_TSU:F_TSU + 1], x[:, F_M:F_M + 1], cls], -1))[:, 0])
            out.append(r * q)
        return torch.stack(out, 1).clamp(1e-6, 1 - 1e-6)


class GRUT(nn.Module):
    def __init__(self, hid=32):
        super().__init__()
        self.hid = hid
        self.gru = nn.GRUCell(NF, hid)
        self.head = mlp(hid + NF, 32, 1)

    def forward(self, X):
        N, T, _ = X.shape
        h = torch.zeros(N, self.hid); out = []
        for t in range(T):
            h = self.gru(X[:, t], h)
            out.append(torch.sigmoid(self.head(torch.cat([h, X[:, t]], -1))[:, 0]))
        return torch.stack(out, 1).clamp(1e-6, 1 - 1e-6)


class BFT(nn.Module):
    """Classical Bernoulli filter on tracker tracks: per-class constants fitted to the data."""
    def __init__(self):
        super().__init__()
        z = lambda v: nn.Parameter(torch.full((7,), float(v)))
        self.b_a, self.b_c, self.ps, self.pd, self.l_a, self.l_c = z(1.0), z(0.0), z(3.0), z(1.0), z(1.0), z(0.0)
        self.q_hit, self.q_miss = z(2.0), z(0.0)

    def forward(self, X):
        N, T, _ = X.shape
        c = X[:, 0, F_CLS].argmax(-1)
        lg = lambda s: torch.log(s.clamp(1e-4, 1 - 1e-4)) - torch.log1p(-s.clamp(1e-4, 1 - 1e-4))
        r = None; out = []
        for t in range(T):
            x = X[:, t]
            det = x[:, F_M] > 0.5
            if t == 0:
                r = torch.sigmoid(self.b_a[c] * lg(x[:, F_S]) + self.b_c[c])
            else:
                lam = torch.exp((self.l_a[c] * lg(x[:, F_S]) + self.l_c[c]).clamp(-10, 10))
                r = _bern(torch.sigmoid(self.ps[c]) * r, torch.sigmoid(self.pd[c]), lam, det)
            r = r.clamp(1e-5, 1 - 1e-5)
            q = torch.sigmoid(torch.where(det, self.q_hit[c], self.q_miss[c]))
            out.append(r * q)
        return torch.stack(out, 1).clamp(1e-6, 1 - 1e-6)


MODELS = {"BGM-T": BGMT, "GRU-T": GRUT, "BF-T": BFT}


def train(name, S, epochs=15, bs=256, lr=3e-3, seed=0, log=print):
    torch.manual_seed(seed)
    m = MODELS[name]()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    N = len(S["X"]); rng = np.random.default_rng(seed)
    for ep in range(epochs):
        perm = rng.permutation(N); tot = cnt = 0.0
        for a in range(0, N, bs):
            b = torch.as_tensor(perm[a:a + bs])
            X, y = S["X"][b], S["y"][b]
            T = int(S["valid"][b].sum(1).max())
            p = m(X[:, :T]); y = y[:, :T]
            lab = y >= 0
            loss = Fn.binary_cross_entropy(p[lab], y[lab].float())
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * lab.sum().item(); cnt += lab.sum().item()
        log(f"  {name} epoch {ep + 1}/{epochs}: BCE {tot / cnt:.4f}")
    return m.eval()


@torch.no_grad()
def predict(m, S, n_rows, bs=2048):
    """Score for every row (NaN for rows outside the sequences, which does not happen)."""
    out = np.full(n_rows, np.nan)
    for a in range(0, len(S["X"]), bs):
        p = m(S["X"][a:a + bs]).numpy()
        ri = S["ridx"][a:a + bs]
        out[ri[ri >= 0]] = p[:, :ri.shape[1]][ri >= 0]
    return out
