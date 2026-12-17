"""Tracking without oracle association (v002 GĐ2).

Detections per frame come from the simulated detector of data.py (true detections, no track id)
plus Poisson clutter. Every memory model runs through the same loop:
  predict all live tracks -> associate (same class, Mahalanobis gate, Hungarian) -> update
  -> births from unassigned detections -> deletions.
Bernoulli models update existence with the clutter-aware Bernoulli rule; decay models keep their own.
Every track is scored existence x mean matched-detection score (AB3DMOT style), the same rule for all models.
assoc='oracle' uses the true track ids and must reproduce BeliefFilter.forward (tested).
"""
import math, zlib
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .geometry import ROI

GATE = 9.21            # chi2, 2 dof, 99%
DIST2 = np.array([3.0, 1.0, 2.0])   # second-stage Euclidean gate per class (vehicle, pedestrian, cyclist), m
NO_BIRTH = 1.0         # no new track from a detection this close to a live track of the same class (m)
R_MIN = 0.01           # delete below this output score
ROI_AREA = math.pi * ROI ** 2


def make_detections(L, lam=0.0, seed=0):
    """Per frame: dict(z [M,2], vz [M,2], score [M], cls [M], rad [M], gt [M] (track index or -1))."""
    rs = np.random.default_rng(zlib.crc32(L["name"].encode()) * 1000 + seed)
    T = L["T"]; det = L["det"]
    cls_freq = np.bincount(L["cls"], minlength=3) / max(len(L["cls"]), 1)
    rad_c = np.array([np.median(L["rad"][L["cls"] == c]) if (L["cls"] == c).any() else 1.0 for c in range(3)])
    out = []
    for f in range(T):
        n = np.where(det[:, f])[0]
        z, vz, sc = L["z"][n, f], L["vz"][n, f], L["score"][n, f]
        cl, rd, gt = L["cls"][n], L["rad"][n], n
        m = rs.poisson(lam) if lam > 0 else 0
        if m:
            ego = L["ego"][f]
            near = rs.random(m) < 0.5
            ang = rs.uniform(0, 2 * np.pi, m); rr = ROI * np.sqrt(rs.random(m))
            fz = ego + np.c_[rr * np.cos(ang), rr * np.sin(ang)]
            if len(n) and near.any():                                 # duplicates around real objects
                k = rs.integers(0, len(n), near.sum())
                fz[near] = z[k] + rs.normal(0, 1.5, (near.sum(), 2))
            fcl = rs.choice(3, m, p=cls_freq)
            z = np.r_[z, fz]; vz = np.r_[vz, rs.normal(0, 1.0, (m, 2))]
            sc = np.r_[sc, np.clip(rs.beta(2, 5, m), 0, 1)]
            cl = np.r_[cl, fcl]; rd = np.r_[rd, rad_c[fcl]]; gt = np.r_[gt, -np.ones(m, int)]
        out.append(dict(z=z.astype(np.float32), vz=vz.astype(np.float32), score=sc.astype(np.float32),
                        cls=cl.astype(np.int64), rad=rd.astype(np.float32), gt=gt.astype(np.int64)))
    return out


class Tracker:
    def __init__(self, model, lam=0.0, assoc="hungarian", immortal=False):
        self.m, self.lam, self.assoc, self.immortal = model.eval(), lam, assoc, immortal
        self.bern = model.exist_mode == "bernoulli"

    def _self_slot(self, L, f, T_, pos):
        """Occluder slot of the tracked object itself, so its own body does not occlude its belief.
        Oracle: the true slot. Otherwise: the occluder nearest to the current estimate, if within rad + 1 m."""
        if self.assoc == "oracle":
            return torch.as_tensor(np.where(T_["gt"] >= 0, L["self_slot"][np.maximum(T_["gt"], 0), f], -1))
        occ, ov = L["occ"][f], L["occ_valid"][f]
        d = np.linalg.norm(occ[None, :, :2] - pos[:, None], axis=-1)
        d = np.where(ov[None], d, np.inf)
        j = d.argmin(1)
        ok = d[np.arange(len(pos)), j] < T_["rad"].numpy() + 1.0
        return torch.as_tensor(np.where(ok, j, -1))

    def _frame_obs(self, L, f, T_, pos):
        N = len(T_["cls"])
        o = dict(origin=T_["origin"], rad=T_["rad"], ego=torch.as_tensor(L["ego"][f])[None].expand(N, 2),
                 occ=torch.as_tensor(L["occ"][f])[None].expand(N, -1, -1),
                 ov=torch.as_tensor(L["occ_valid"][f])[None].expand(N, -1), self=self._self_slot(L, f, T_, pos),
                 lanes=None if L.get("lanes") is None else self._lanes)
        if self.m.lidar:
            o.update(ego_cs=torch.as_tensor(L["ego_cs"][f])[None].expand(N, 2),
                     depth=torch.as_tensor(L["depth"][f].astype(np.float32))[None].expand(N, -1))
        return o

    @torch.no_grad()
    def run(self, L, dets):
        """Returns a list of per-frame outputs: dict(id, pos [K,2], cov [K,2,2], score [K], cls [K], gt [K])."""
        m = self.m
        self._lanes = None if L.get("lanes") is None else {k: torch.as_tensor(v) for k, v in L["lanes"].items()}
        t = L["t"]
        T_ = None                     # live tracks: dict of tensors + numpy ids
        next_id, outs = 0, []
        for f in range(L["T"]):
            D = dets[f]; M = len(D["score"])
            dt = float(t[f] - t[f - 1]) if f > 0 else 0.1
            assigned = np.full(M, -1)
            if T_ is not None and len(T_["cls"]):
                N = len(T_["cls"])
                o = self._frame_obs(L, f, T_, T_["pos"]); o["dt"] = torch.full((N,), dt)
                Sp, A = m.predict(T_["S"], o, first=False)
                pos = Sp["mu"][:, :2] + T_["origin"]
                row = np.full(N, -1)
                if M:
                    if self.assoc == "oracle":
                        for j in range(M):
                            i = np.where(T_["gt"] == D["gt"][j])[0]
                            if D["gt"][j] >= 0 and len(i):
                                row[i[0]] = j
                    else:
                        row = self._hungarian(Sp, A, pos, T_, D)
                d = torch.as_tensor(row >= 0)
                jj = np.where(row >= 0, row, 0)
                o.update(det=d, z=torch.as_tensor(D["z"][jj]) - T_["origin"] if M else torch.zeros(N, 2),
                         vz=torch.as_tensor(D["vz"][jj]) if M else torch.zeros(N, 2),
                         score=torch.as_tensor(D["score"][jj]) if M else torch.zeros(N))
                if self.bern and self.lam > 0 and M:
                    o["r_det"] = self._r_det(Sp, A, o, T_)
                T_["S"], out = m.update(Sp, A, o, first=False)
                assigned[row[row >= 0]] = np.where(row >= 0)[0]
                T_["ssum"] = T_["ssum"] + np.where(row >= 0, D["score"][jj] if M else 0, 0)
                T_["hits"] = T_["hits"] + (row >= 0)
                T_["r_out"] = out["r"].clamp(1e-4, 1 - 1e-4).numpy()
                T_["pos"], T_["cov"] = (out["mu"] + T_["origin"]).numpy(), out["cov"].numpy()
            # ---- births
            new = np.where(assigned < 0)[0]
            if self.assoc == "oracle":
                new = new[D["gt"][new] >= 0]
                if T_ is not None:
                    new = new[~np.isin(D["gt"][new], T_["gt"])]
            elif T_ is not None and len(T_["cls"]) and len(new):
                # no duplicate births next to a live track of the same class
                e = np.linalg.norm(D["z"][new][:, None] - T_["pos"][None], axis=-1)
                dup = ((e < NO_BIRTH) & (D["cls"][new][:, None] == T_["cls"].numpy()[None])).any(1)
                new = new[~dup]
            if len(new):
                B_ = dict(cls=torch.as_tensor(D["cls"][new]), origin=torch.as_tensor(D["z"][new]),
                          rad=torch.as_tensor(D["rad"][new]), gt=D["gt"][new])
                S0 = m.init_state(torch.zeros(len(new), 2), torch.as_tensor(D["vz"][new]),
                                  torch.as_tensor(D["score"][new]), B_["cls"])
                o = self._frame_obs(L, f, B_, D["z"][new])
                o.update(dt=torch.full((len(new),), 0.1), det=torch.ones(len(new), dtype=torch.bool),
                         z=torch.zeros(len(new), 2), vz=torch.as_tensor(D["vz"][new]), score=torch.as_tensor(D["score"][new]))
                if self.bern and self.lam > 0:
                    o["r_det"] = torch.as_tensor(D["score"][new])
                S1, out = m.step(S0, o, first=True)
                nb = dict(S=S1, cls=B_["cls"], origin=B_["origin"], rad=B_["rad"], gt=B_["gt"],
                          id=np.arange(next_id, next_id + len(new)), ssum=D["score"][new].astype(np.float64),
                          hits=np.ones(len(new)),
                          r_out=out["r"].clamp(1e-4, 1 - 1e-4).numpy(), pos=(out["mu"] + B_["origin"]).numpy(), cov=out["cov"].numpy())
                next_id += len(new)
                T_ = nb if T_ is None or not len(T_["cls"]) else self._concat(T_, nb)
            # ---- merge duplicates, output, deletion
            if T_ is None:
                outs.append(None); continue
            if self.assoc != "oracle" and len(T_["cls"]) > 1:
                # two live tracks of one class within NO_BIRTH m: keep the older one (smaller id)
                e = np.linalg.norm(T_["pos"][:, None] - T_["pos"][None], axis=-1)
                c = T_["cls"].numpy()
                dup = (e < NO_BIRTH) & (c[:, None] == c[None]) & (T_["id"][:, None] < T_["id"][None])
                if dup.any():
                    T_ = self._select(T_, np.where(~dup.any(0))[0])
            # same rule for every model, so trackers differ only in their memory: existence x mean matched-detection score
            score = T_["r_out"] * T_["ssum"] / T_["hits"]
            outs.append(dict(id=T_["id"].copy(), pos=T_["pos"].copy(), cov=T_["cov"].copy(), score=score.copy(), r=T_["r_out"].copy(),
                             cls=T_["cls"].numpy().copy(), gt=T_["gt"].copy()))
            if self.assoc != "oracle" and not self.immortal:
                keep = score >= R_MIN
                if not keep.all():
                    T_ = self._select(T_, np.where(keep)[0])
        return outs

    def _hungarian(self, Sp, A, pos, T_, D):
        N, M = len(T_["cls"]), len(D["score"])
        oh = T_["S"]["oh"]
        Rs = self.m._R(A["vis_m"][:, None].expand(-1, M, -1).reshape(N * M, -1),
                       torch.as_tensor(D["score"])[None].expand(N, M).reshape(-1),
                       oh[:, None].expand(-1, M, -1).reshape(N * M, -1)).reshape(N, M, 2)
        S = Sp["P"][:, None, :2, :2] + (Rs[..., 0] ** 2)[..., None, None] * torch.eye(2)
        y = torch.as_tensor(D["z"])[None] - pos[:, None]
        d2 = (y[..., None, :] @ torch.linalg.solve(S, y[..., None]))[..., 0, 0].numpy()
        same = T_["cls"].numpy()[:, None] == D["cls"][None]
        cost = np.where(same & (d2 < GATE), d2, 1e6)
        r, c = linear_sum_assignment(cost)
        row = np.full(N, -1)
        ok = cost[r, c] < 1e6
        row[r[ok]] = c[ok]
        # second stage: leftovers by centre distance with a per-class gate (large jumps after occlusion)
        ti, dj = np.where(row < 0)[0], np.setdiff1d(np.arange(M), row[row >= 0])
        if len(ti) and len(dj):
            e = np.linalg.norm(y[ti][:, dj].numpy(), axis=-1)
            gate = DIST2[T_["cls"].numpy()[ti]][:, None]
            cost2 = np.where(same[ti][:, dj] & (e < gate), e, 1e6)
            r2, c2 = linear_sum_assignment(cost2)
            ok2 = cost2[r2, c2] < 1e6
            row[ti[r2[ok2]]] = dj[c2[ok2]]
        return row

    def _r_det(self, Sp, A, o, T_):
        """Bernoulli existence after an associated detection with Poisson clutter (intensity lam / ROI area)."""
        N = len(T_["cls"])
        Rs = self.m._R(A["vis_m"], o["score"], T_["S"]["oh"])
        S = Sp["P"][:, :2, :2] + (Rs[:, 0] ** 2)[:, None, None] * torch.eye(2)
        y = o["z"] - Sp["mu"][:, :2]
        m2 = (y[:, None, :] @ torch.linalg.solve(S, y[..., None]))[:, 0, 0]
        g = torch.exp(-0.5 * m2) / (2 * math.pi * torch.linalg.det(S).sqrt())
        kappa = self.lam / ROI_AREA
        delta = A["pd_bar"] * (1 - g / kappa)
        r = A["r_pred"] * (1 - delta) / (1 - A["r_pred"] * delta).clamp_min(1e-9)
        return r.clamp(1e-4, 1.0)

    @staticmethod
    def _select(T_, idx):
        ti = torch.as_tensor(idx, dtype=torch.long)
        out = {}
        for k, v in T_.items():
            if k == "S":
                out[k] = {kk: vv[ti] for kk, vv in v.items()}
            elif torch.is_tensor(v):
                out[k] = v[ti]
            else:
                out[k] = v[idx]
        return out

    @staticmethod
    def _concat(a, b):
        out = {}
        for k in a:
            if k == "S":
                out[k] = {kk: torch.cat([a[k][kk], b[k][kk]]) for kk in a[k]}
            elif torch.is_tensor(a[k]):
                out[k] = torch.cat([a[k], b[k]])
            else:
                out[k] = np.concatenate([a[k], b[k]])
        return out
