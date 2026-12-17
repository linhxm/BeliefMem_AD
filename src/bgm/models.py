"""Memory models. Every model maps one log batch to, for each track and step k of
its aligned window:  mu [N,K,2] (position), cov [N,K,2,2], r [N,K] (P(exist)).

Families
  * Bayes-structured (class BeliefFilter): one Kalman/Bernoulli recursion whose
    components are switched by flags. Classical baselines are this recursion with
    per-class constant parameters; BGM (proposed) makes the components learned
    functions of a context state h and of visibility evaluated at sigma points.
  * Deep sequence models (GRU / Transformer / Mamba-style S6): read the shared
    CV-anchored feature sequence X and emit a Gaussian + existence logit.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .geometry import ROI, N_RAYS
from .features_v2 import lidar_feats, lane_feats, LIDAR_DIM, LANE_DIM

EPS = 1e-4
Q_CAP = torch.tensor([3.0, 1.5, 3.0])    # v004 q_cap: physical bound on sigma_acc per class (m/s^2)


# ------------------------------------------------------------------ batched visibility
def visibility_b(q, rho, ego, occ, ov, self_idx, n_rays=N_RAYS):
    """q [N,S,2], rho [N], ego [N,2], occ [N,M,3], ov [N,M], self_idx [N] -> [N,S,3]"""
    d = q - ego[:, None]
    r = d.norm(dim=-1).clamp_min(1e-3)
    phi = torch.atan2(d[..., 1], d[..., 0])
    half = torch.atan(rho[:, None] / r)
    k = torch.linspace(-1.0, 1.0, n_rays, dtype=q.dtype)
    rays = phi[..., None] + half[..., None] * k                       # [N,S,K]
    od = occ[..., :2] - ego[:, None]
    orr = od.norm(dim=-1).clamp_min(1e-3)                              # [N,M]
    oth = torch.atan2(od[..., 1], od[..., 0])
    oal = torch.asin((occ[..., 2] / orr).clamp(max=1.0))
    diff = rays[..., None] - oth[:, None, None, :]                     # [N,S,K,M]
    diff = torch.remainder(diff + math.pi, 2 * math.pi) - math.pi
    hit = diff.abs() < oal[:, None, None, :]
    M = occ.shape[1]
    not_self = torch.arange(M)[None] != self_idx[:, None]
    nearer = (orr + occ[..., 2])[:, None, :] < r[..., None]            # [N,S,M]
    ok = (ov & not_self)[:, None, :] & nearer
    blocked = (hit & ok[:, :, None, :]).any(-1)
    occ_frac = blocked.to(q.dtype).mean(-1)
    return torch.stack([r / ROI, occ_frac, (r <= ROI).to(q.dtype)], -1)


def sigma_points(m, C, kappa=1.0):
    """2-D unscented points: m [N,2], C [N,2,2] -> pts [N,5,2], w [5]"""
    Lc = torch.linalg.cholesky(C + EPS * torch.eye(2))
    s = math.sqrt(2 + kappa)
    cols = Lc.transpose(-1, -2) * s                                    # rows = scaled columns
    pts = torch.stack([m, m + cols[:, 0], m - cols[:, 0], m + cols[:, 1], m - cols[:, 1]], 1)
    w = torch.tensor([kappa / (2 + kappa)] + [1 / (2 * (2 + kappa))] * 4)
    return pts, w


def _rot(u):
    """u [N,2] unit heading -> R [N,2,2] with columns (u, u_perp)"""
    return torch.stack([torch.stack([u[:, 0], -u[:, 1]], -1), torch.stack([u[:, 1], u[:, 0]], -1)], -2).transpose(-1, -2)


def mlp(i, h, o, bias_init=None):
    net = nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))
    if bias_init is not None:
        nn.init.zeros_(net[-1].weight); nn.init.constant_(net[-1].bias, bias_init)
    return net


# ------------------------------------------------------------------ Bayes-structured family
class BeliefFilter(nn.Module):
    """
    Flags
      learned   : process noise / accel / R / P_S / P_D are functions of context h
      ctx       : keep a GRU context h (needed for learned components to adapt)
      accel     : learned maneuver mean (otherwise constant velocity)
      pd_mode   : 'const' | 'analytic' | 'learned'   (detection probability on misses)
      pd_vis    : learned P_D sees visibility features (else only h, cls)
      expect_pd : average P_D over sigma points (else evaluate at the mean)
      neg_info  : on a miss, re-weight the position belief by (1 - P_D) (Bayes)
      exist_mode: 'bernoulli' | 'decay' | 'fixedT'
      lidar     : (v002) visibility also carries LiDAR free / occluded / hit fractions
      lanes     : (v002) lane context (offset, heading agreement, curvature, intersection)
                  conditions the maneuver mean and the process noise
      neg_mode  : (v002) how negative information enters the position belief on a miss
                  'full' : mean and covariance moment-matched to the re-weighted sigma points
                  'cov'  : mean kept; covariance = second moment of the re-weighted points about it
                  'gate' : 'full' scaled by g = sigmoid((gate_v0 - speed) / 0.25), slow objects only
      learn_q   : (v002) process noise has a learned residual (else per-class constants only)
      motion_ctx: (v002) the motion model (process noise, maneuver) reads the context h; if False,
                  h only drives existence / P_D / P_S and motion uses class, speed and lanes
      meas      : (v004) 'gauss' or 'mix': the detection is an inlier (noise R) or, with probability
                  pi(vis, score, class), an outlier (R plus a learned wide position term); the update is the
                  two-component Gaussian-sum update collapsed by moment matching. Real detection errors are
                  heavy-tailed (CenterPoint: excess kurtosis 9.9) and a single Gaussian absorbs them into Q.
      q_cap     : (v004) sigma_acc = cap_class * sigmoid(.) with physical caps (vehicle 3, pedestrian 1.5,
                  two-wheeler 3 m/s^2) instead of an unbounded softplus
    """

    def __init__(self, learned=True, ctx=True, accel=True, pd_mode="learned", pd_vis=True,
                 expect_pd=True, neg_info=True, exist_mode="bernoulli", hid=32, lidar=False, lanes=False,
                 neg_mode="full", learn_q=True, gate_v0=1.0, motion_ctx=True, meas="gauss", q_cap=False):
        super().__init__()
        self.learned, self.ctx, self.accel = learned, ctx, accel
        self.pd_mode, self.pd_vis, self.expect_pd, self.neg_info = pd_mode, pd_vis, expect_pd, neg_info
        self.neg_mode, self.learn_q, self.gate_v0 = neg_mode, learn_q, gate_v0
        self.motion_ctx = motion_ctx and ctx
        self.meas, self.q_cap = meas, q_cap
        self.exist_mode, self.hid = exist_mode, hid
        self.lidar, self.lanes = lidar, lanes
        V = 3 + (LIDAR_DIM if lidar else 0); LN = LANE_DIM if lanes else 0
        self.V, self.LN = V, LN
        C = 3
        # per-class constants (used by classical variants and as residual priors)
        self.q_c = nn.Parameter(torch.full((C, 2), math.log(math.expm1(1.0))))   # softplus -> sigma_acc
        self.rp_c = nn.Parameter(torch.full((C,), math.log(math.expm1(0.5))))
        self.rv_c = nn.Parameter(torch.full((C,), math.log(math.expm1(0.8))))
        self.ps_c = nn.Parameter(torch.full((C,), 5.0))
        self.pd_c = nn.Parameter(torch.full((C,), 0.0))
        self.decay_a = nn.Parameter(torch.full((C,), 4.0)); self.decay_b = nn.Parameter(torch.full((C,), 1.0))
        self.fixed_T = torch.tensor([1.0, 1.0, 1.0])                  # set from train data for 'fixedT'
        if ctx:
            self.gru = nn.GRUCell(9 + V + LN, hid)
        hd = hid if ctx else 0
        if learned:
            if learn_q:
                self.f_q = mlp((hd if self.motion_ctx else 0) + 3 + 1 + LN, 32, 2, bias_init=0.0) # residual on log sigma_acc
            self.f_r = mlp(3 + 2, 16, 2, bias_init=0.0)               # residual on R (pos, vel)
            self.f_ps = mlp(hd + V + 3, 32, 1, bias_init=0.0)         # residual on survival logit
            if accel and self.motion_ctx:
                self.f_a = mlp(hd + LN, 32, 2, bias_init=0.0)
        if pd_mode == "learned":
            self.f_pd = mlp((V if pd_vis else 0) + hd + 3, 32, 1, bias_init=0.0)
        if meas == "mix":
            self.f_out = mlp(3 + 1 + 3, 16, 1, bias_init=0.0)                 # vis, score, class -> outlier logit
            self.po_c = nn.Parameter(torch.full((C,), -3.0))                   # prior outlier share ~5%
            self.so_c = nn.Parameter(torch.full((C,), math.log(math.expm1(2.0))))  # outlier extra std ~2 m

    # -- components ---------------------------------------------------------
    def _sigma_acc(self, h, oh, speed, lf):
        base = self.q_c[oh.argmax(-1)]
        if self.learned and self.learn_q:
            inp = torch.cat(([h] if self.motion_ctx else []) + [oh, speed[:, None] / 10, lf], -1)
            base = base + self.f_q(inp)
        if self.q_cap:
            return Q_CAP.to(base)[oh.argmax(-1)][:, None] * torch.sigmoid(base) + 0.02
        return Fn.softplus(base) + 0.02

    def _R(self, vis, score, oh):
        c = oh.argmax(-1)
        b = torch.stack([self.rp_c[c], self.rv_c[c]], -1)
        if self.learned:
            b = b + self.f_r(torch.cat([vis[:, :3], score[:, None], oh[:, :1]], -1))
        return Fn.softplus(b) + 0.03                                    # std devs [N,2]

    def _logit_ps(self, h, vis, oh):
        b = self.ps_c[oh.argmax(-1)]
        if self.learned:
            inp = torch.cat([h, vis, oh], -1) if self.ctx else torch.cat([vis, oh], -1)
            b = b + self.f_ps(inp)[:, 0]
        return b

    def _pd(self, vis, h, oh):
        """vis [N,S,3] -> P_D [N,S]"""
        c = oh.argmax(-1)
        if self.pd_mode == "const":
            return torch.sigmoid(self.pd_c[c])[:, None].expand(vis.shape[:2])
        if self.pd_mode == "analytic":
            return torch.sigmoid(self.pd_c[c])[:, None] * (1 - vis[..., 1]) * vis[..., 2]
        if self.pd_mode == "analytic_lidar":   # EPoD-style with LiDAR: visible unless the rays are blocked
            return torch.sigmoid(self.pd_c[c])[:, None] * (1 - vis[..., 4]) * vis[..., 2]
        S = vis.shape[1]
        parts = []
        if self.pd_vis:
            parts.append(vis)
        if self.ctx:
            parts.append(h[:, None].expand(-1, S, -1))
        parts.append(oh[:, None].expand(-1, S, -1))
        return torch.sigmoid(self.f_pd(torch.cat(parts, -1))[..., 0] + self.pd_c[c][:, None])

    # -- recursion ----------------------------------------------------------
    def init_state(self, z0, vz0, score0, cls):
        """Belief at a track's first detection (local frame: z0 relative to the track origin)."""
        N = len(cls)
        oh = Fn.one_hot(cls, 3).float()
        Rs = self._R(torch.zeros(N, self.V), score0, oh)
        P = torch.diag_embed(torch.cat([Rs[:, :1].expand(-1, 2), Rs[:, 1:].expand(-1, 2)], -1) ** 2)
        h = torch.zeros(N, self.hid) if self.ctx else torch.zeros(N, 0)
        return dict(mu=torch.cat([z0, vz0], -1), P=P, r=torch.ones(N), h=h, tau=torch.zeros(N), cls=cls, oh=oh)

    def step(self, S, o, first=False):
        """One filter step for N tracks. S: state from init_state / step. o: per-track observation of this frame:
        dt, det [bool], z / vz (z in the track's local frame), score, origin, rad, ego, occ, ov, self,
        and if used: ego_cs, depth (LiDAR), lanes (lane index of the log); optionally r_det, the existence
        after a detection (default 1; the tracker passes the clutter-aware Bernoulli value).
        first: the step at the first detection (no prediction, no survival). Returns (state, outputs)."""
        Sp, A = self.predict(S, o, first)
        return self.update(Sp, A, o, first)

    def predict(self, S, o, first=False):
        """Prediction half of step(): needs no detection, so a tracker can associate on its output.
        Returns the predicted state (mu, P, tau moved) and the intermediates update() needs."""
        mu, P, r, h, tau, oh, cls = S["mu"], S["P"], S["r"], S["h"], S["tau"], S["oh"], S["cls"]
        N = len(cls)
        I4 = torch.eye(4)
        dt = o["dt"]
        if self.lanes:
            with torch.no_grad():
                lf = lane_feats(mu[:, :2].detach() + o["origin"], mu[:, 2:].detach(), o["lanes"])
        else:
            lf = torch.zeros(N, 0)
        if not first:
            # ---- predict
            Fm = I4.expand(N, 4, 4).clone(); Fm[:, 0, 2] = dt; Fm[:, 1, 3] = dt
            G = torch.zeros(N, 4, 2)
            G[:, 0, 0] = G[:, 1, 1] = 0.5 * dt ** 2; G[:, 2, 0] = G[:, 3, 1] = dt
            v = mu[:, 2:]; sp = v.norm(dim=-1)
            u = torch.where(sp[:, None] > 0.5, v / sp.clamp_min(1e-3)[:, None], torch.tensor([1.0, 0.0]))
            Rot = _rot(u)
            sa = self._sigma_acc(h, oh, sp, lf)                         # [N,2] (along, across)
            Qa = Rot @ torch.diag_embed(sa ** 2) @ Rot.transpose(-1, -2)
            a = torch.zeros(N, 2)
            if self.learned and self.accel and self.motion_ctx:
                a = (Rot @ (3.0 * torch.tanh(self.f_a(torch.cat([h, lf], -1))))[..., None])[..., 0]
            mu = (Fm @ mu[..., None])[..., 0] + (G @ a[..., None])[..., 0]
            P = Fm @ P @ Fm.transpose(-1, -2) + G @ Qa @ G.transpose(-1, -2)
            P = 0.5 * (P + P.transpose(-1, -2))
            tau = tau + dt
        # ---- visibility of the predicted belief (stop-gradient geometry)
        with torch.no_grad():
            cpos = mu[:, :2].detach() + o["origin"]
            if self.expect_pd or self.neg_info:
                sp_pts, w = sigma_points(cpos, P[:, :2, :2].detach())
            else:
                sp_pts = cpos[:, None]
            vis_s = visibility_b(sp_pts, o["rad"], o["ego"], o["occ"], o["ov"], o["self"])
            if self.lidar:
                vis_s = torch.cat([vis_s, lidar_feats(sp_pts, o["rad"], o["ego"], o["ego_cs"], o["depth"])], -1)
            vis_m = vis_s[:, 0]
        if not first:
            ps = torch.sigmoid(self._logit_ps(h, vis_m, oh))
            r_pred = ps * r
        else:
            r_pred = r
        pd_s = pd_bar = None
        if self.exist_mode == "bernoulli":
            if self.expect_pd or self.neg_info:
                pd_s = self._pd(vis_s, h, oh)                           # [N,5]
                pd_bar = (pd_s * w).sum(-1) if self.expect_pd else pd_s[:, 0]
            else:
                pd_bar = self._pd(vis_m[:, None], h, oh)[:, 0]
            pd_bar = pd_bar.clamp(0.0, 0.999)
        Sp = dict(S, mu=mu, P=P, tau=tau)
        A = dict(lf=lf, cpos=cpos, sp_pts=sp_pts, w=w if (self.expect_pd or self.neg_info) else None,
                 vis_s=vis_s, vis_m=vis_m, r_pred=r_pred, pd_s=pd_s, pd_bar=pd_bar)
        return Sp, A

    def update(self, S, A, o, first=False):
        """Update half of step(): detection (o['det'], o['z'], o['vz'], o['score']) or miss."""
        mu, P, h, tau, oh, cls = S["mu"], S["P"], S["h"], S["tau"], S["oh"], S["cls"]
        lf, cpos, sp_pts, w, vis_s, vis_m = A["lf"], A["cpos"], A["sp_pts"], A["w"], A["vis_s"], A["vis_m"]
        r_pred, pd_s, pd_bar = A["r_pred"], A["pd_s"], A["pd_bar"]
        N = len(cls)
        I4 = torch.eye(4)
        d, score = o["det"], o["score"]
        # ---- update
        Rs = self._R(vis_m, score, oh)
        Rm = torch.diag_embed(torch.cat([Rs[:, :1].expand(-1, 2), Rs[:, 1:].expand(-1, 2)], -1) ** 2)
        y = torch.cat([o["z"], o["vz"]], -1) - mu

        def kf(Rx):
            Kx = P @ torch.linalg.inv(P + Rx)
            IK = I4 - Kx
            return mu + (Kx @ y[..., None])[..., 0], IK @ P @ IK.transpose(-1, -2) + Kx @ Rx @ Kx.transpose(-1, -2)
        mu_upd, P_upd = kf(Rm)
        if self.meas == "mix":
            c = oh.argmax(-1)
            so2 = (Fn.softplus(self.so_c[c]) + 0.5) ** 2
            Ro = Rm.clone(); Ro[:, 0, 0] = Ro[:, 0, 0] + so2; Ro[:, 1, 1] = Ro[:, 1, 1] + so2
            mu_o, P_o = kf(Ro)
            lpi = self.f_out(torch.cat([vis_m[:, :3], score[:, None], oh], -1))[:, 0] + self.po_c[c]
            def ll(Rx):                                                   # log N(position innovation; 0, S)
                S2 = P[:, :2, :2] + Rx[:, :2, :2]
                d2 = y[:, :2, None]
                return -0.5 * ((d2.transpose(-1, -2) @ torch.linalg.solve(S2, d2))[:, 0, 0] + torch.logdet(S2))
            w_in = torch.sigmoid(Fn.logsigmoid(-lpi) + ll(Rm) - Fn.logsigmoid(lpi) - ll(Ro))   # P(inlier | y)
            mu_m = w_in[:, None] * mu_upd + (1 - w_in)[:, None] * mu_o
            di, do = (mu_upd - mu_m)[..., None], (mu_o - mu_m)[..., None]
            P_upd = (w_in[:, None, None] * (P_upd + di @ di.transpose(-1, -2))
                     + (1 - w_in)[:, None, None] * (P_o + do @ do.transpose(-1, -2)))
            mu_upd = mu_m
        innov = torch.where(d[:, None], y[:, :2] / 5.0, torch.zeros(N, 2))
        # miss branch
        mu_miss, P_miss = mu, P
        if self.exist_mode == "bernoulli":
            r_miss = r_pred * (1 - pd_bar) / (1 - r_pred * pd_bar).clamp_min(1e-6)
            if self.neg_info and not first:
                ww = w * (1 - pd_s).clamp_min(1e-4)
                ww = ww / ww.sum(-1, keepdim=True)
                loc = mu[:, None, :2] + (sp_pts - cpos[:, None])        # sigma points in local frame
                m2 = (ww[..., None] * loc).sum(1)
                # 'cov' keeps the mean, so the spread is the second moment about the old mean
                c2 = mu[:, :2] if self.neg_mode == "cov" else m2
                dv = loc - c2[:, None]
                C2 = (ww[..., None, None] * dv[..., :, None] * dv[..., None, :]).sum(1)  # moment matched
                C1 = P[:, :2, :2]
                L1 = torch.linalg.cholesky(C1 + EPS * torch.eye(2))
                L2 = torch.linalg.cholesky(0.5 * (C2 + C2.transpose(-1, -2)) + EPS * torch.eye(2))
                A = L2 @ torch.linalg.inv(L1)
                if self.neg_mode == "gate":
                    g = torch.sigmoid((self.gate_v0 - mu[:, 2:].norm(dim=-1)) / 0.25)
                    A = torch.eye(2) + g[:, None, None] * (A - torch.eye(2))
                    m2 = mu[:, :2] + g[:, None] * (m2 - mu[:, :2])
                elif self.neg_mode == "cov":
                    m2 = mu[:, :2]
                Tm = I4.expand(N, 4, 4).clone(); Tm[:, :2, :2] = A
                P_miss = Tm @ P @ Tm.transpose(-1, -2)
                mu_miss = torch.cat([m2, mu[:, 2:]], -1)
        else:
            r_miss = r_pred
        mu = torch.where(d[:, None], mu_upd, mu_miss)
        P = torch.where(d[:, None, None], P_upd, P_miss)
        P = 0.5 * (P + P.transpose(-1, -2))
        r = torch.where(d, o.get("r_det", torch.ones_like(r_pred)), r_miss)
        tau = torch.where(d, torch.zeros_like(tau), tau)
        if self.exist_mode == "decay":
            r_out = torch.sigmoid(self.decay_a[cls] - Fn.softplus(self.decay_b[cls]) * tau)
            r_out = torch.where(d, torch.ones_like(r_out), r_out)
        elif self.exist_mode == "fixedT":
            r_out = (tau <= self.fixed_T[cls]).float().clamp(0.001, 0.999)
        else:
            r_out = r
        # ---- context update
        if self.ctx:
            inp = torch.cat([d.float()[:, None], innov, score[:, None] * d.float()[:, None],
                             vis_m, tau[:, None] / 5.0, oh, mu[:, 2:].norm(dim=-1, keepdim=True) / 10, lf], -1)
            h = self.gru(inp, h)
        S = dict(mu=mu, P=P, r=r, h=h, tau=tau, cls=cls, oh=oh)
        return S, dict(mu=mu[:, :2], cov=P[:, :2, :2] + EPS * torch.eye(2), r=r_out, pd=pd_bar)

    def forward(self, B):
        N, K = B["mask"].shape
        S = self.init_state(B["z_loc"][:, 0], B["vz"][:, 0], B["score"][:, 0], B["cls"])
        out_mu, out_cov, out_r = [], [], []
        for k in range(K):
            f = B["frame"][:, k]
            o = dict(dt=B["dt"][:, k], det=B["det"][:, k], z=B["z_loc"][:, k], vz=B["vz"][:, k], score=B["score"][:, k],
                     origin=B["origin"], rad=B["rad"], ego=B["ego"][f], occ=B["occ"][f], ov=B["ov"][f], self=B["self"][:, k],
                     lanes=B.get("lanes"))
            if self.lidar:
                o.update(ego_cs=B["ego_cs"][f], depth=B["depth"][f])
            S, out = self.step(S, o, first=(k == 0))
            out_mu.append(out["mu"]); out_cov.append(out["cov"]); out_r.append(out["r"])
        return dict(mu=torch.stack(out_mu, 1) + B["origin"][:, None], cov=torch.stack(out_cov, 1),
                    r=torch.stack(out_r, 1).clamp(1e-4, 1 - 1e-4))


# ------------------------------------------------------------------ deep sequence baselines
class _Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.o = nn.Linear(d, 6)

    def forward(self, x, B):
        o = self.o(x)
        mu = B["anchor"] + 5.0 * o[..., :2]
        l11 = Fn.softplus(o[..., 2]) + 0.05; l22 = Fn.softplus(o[..., 3]) + 0.05; l21 = o[..., 4]
        Lc = torch.zeros(*o.shape[:-1], 2, 2)
        Lc[..., 0, 0] = l11; Lc[..., 1, 1] = l22; Lc[..., 1, 0] = l21
        cov = Lc @ Lc.transpose(-1, -2) + EPS * torch.eye(2)
        return dict(mu=mu, cov=cov, r=torch.sigmoid(o[..., 5]).clamp(1e-4, 1 - 1e-4))


def purify(B):
    """'Pure memory' inputs: no constant-velocity extrapolation is handed to the model.
    The anchor becomes the last detected position (hold) and the remembered velocity is
    only shown on detection frames, so extrapolation must happen inside the model."""
    X = B["X"].clone()
    last_v = X[..., 1:3] * 10.0; tau = X[..., 3:4] * 5.0
    hold = B["anchor"] - last_v * tau
    X[..., 1:3] = X[..., 1:3] * X[..., :1]
    X[..., 4:5] = X[..., 4:5] * X[..., :1]
    return dict(B, X=X, anchor=hold)


class GRUModel(nn.Module):
    def __init__(self, F=14, d=64, pure=False):
        super().__init__()
        self.pure = pure
        self.inp = nn.Linear(F, d); self.rnn = nn.GRU(d, d, num_layers=2, batch_first=True); self.head = _Head(d)

    def forward(self, B):
        B = purify(B) if self.pure else B
        return self.head(self.rnn(Fn.silu(self.inp(B["X"])))[0], B)


class TransformerModel(nn.Module):
    def __init__(self, F=14, d=64, layers=2, heads=4, kmax=512, pure=False):
        super().__init__()
        self.pure = pure
        self.inp = nn.Linear(F, d)
        pe = torch.zeros(kmax, d); pos = torch.arange(kmax)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = _Head(d)

    def forward(self, B):
        B = purify(B) if self.pure else B
        K = B["X"].shape[1]
        x = self.inp(B["X"]) + self.pe[:K]
        mask = torch.triu(torch.full((K, K), float("-inf")), 1)
        return self.head(self.enc(x, mask=mask), B)


class S6Block(nn.Module):
    """Minimal Mamba-style selective SSM block (diagonal A, input-dependent dt, B, C)."""

    def __init__(self, d=64, expand=2, d_state=16, d_conv=4):
        super().__init__()
        di = expand * d
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, 1 + 2 * d_state)
        self.dt_proj = nn.Linear(1, di)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out = nn.Linear(di, d)
        self.ds = d_state

    def forward(self, x):
        Bn, K, _ = x.shape
        xz = self.in_proj(self.norm(x))
        u, zg = xz.chunk(2, -1)
        u = Fn.silu(self.conv(u.transpose(1, 2))[..., :K].transpose(1, 2))
        p = self.x_proj(u)
        dt = Fn.softplus(self.dt_proj(p[..., :1]))                      # [B,K,di]
        Bm, Cm = p[..., 1:1 + self.ds], p[..., 1 + self.ds:]
        A = -torch.exp(self.A_log)                                     # [di,ds]
        h = torch.zeros(Bn, u.shape[-1], self.ds)
        ys = []
        for k in range(K):
            dA = torch.exp(dt[:, k, :, None] * A)
            h = dA * h + dt[:, k, :, None] * Bm[:, k, None, :] * u[:, k, :, None]
            ys.append((h * Cm[:, k, None, :]).sum(-1))
        y = torch.stack(ys, 1) + u * self.D
        return x + self.out(y * Fn.silu(zg))


class MambaModel(nn.Module):
    def __init__(self, F=14, d=64, layers=2, pure=False):
        super().__init__()
        self.pure = pure
        self.inp = nn.Linear(F, d); self.blocks = nn.ModuleList([S6Block(d) for _ in range(layers)])
        self.norm = nn.LayerNorm(d); self.head = _Head(d)

    def forward(self, B):
        B = purify(B) if self.pure else B
        x = self.inp(B["X"])
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x), B)


def _bgm3(**kw):
    from .bgm3 import BeliefFilter3        # imported lazily: bgm3 builds on this module
    return BeliefFilter3(**kw)


def _with(model, **attrs):
    """Attach training options to a zoo entry (v004: beta_nll), read by train.train_model."""
    for k, v in attrs.items():
        setattr(model, k, v)
    return model


def build(name, F=14):
    zoo = {
        # classical (per-class constants fitted by gradient on the same loss)
        "KF-T":        lambda: BeliefFilter(learned=False, ctx=False, exist_mode="fixedT", pd_mode="const", expect_pd=False, neg_info=False),
        "KF-Decay":    lambda: BeliefFilter(learned=False, ctx=False, exist_mode="decay", pd_mode="const", expect_pd=False, neg_info=False),
        "BF-Const":    lambda: BeliefFilter(learned=False, ctx=False, pd_mode="const", expect_pd=False, neg_info=False),
        "BF-Vis":      lambda: BeliefFilter(learned=False, ctx=False, pd_mode="analytic", expect_pd=True, neg_info=False),
        # deep sequence models
        "GRU":         lambda: GRUModel(F=F),
        "Transformer": lambda: TransformerModel(F=F),
        "Mamba":       lambda: MambaModel(F=F),
        "GRU-pure":    lambda: GRUModel(F=F, pure=True),
        "Transformer-pure": lambda: TransformerModel(F=F, pure=True),
        "Mamba-pure":  lambda: MambaModel(F=F, pure=True),
        # proposed + ablations
        "BGM":         lambda: BeliefFilter(),
        "BGM-noNeg":   lambda: BeliefFilter(neg_info=False),
        "BGM-meanPD":  lambda: BeliefFilter(expect_pd=False, neg_info=False),
        "BGM-noVisPD": lambda: BeliefFilter(pd_vis=False, neg_info=False),
        "BGM-noCtx":   lambda: BeliefFilter(ctx=False, accel=False),
        "BGM-Decay":   lambda: BeliefFilter(exist_mode="decay", neg_info=False, pd_mode="const", expect_pd=False),
        # v002: LiDAR evidence (L) and lane context (M)
        "BF-VisL":     lambda: BeliefFilter(learned=False, ctx=False, pd_mode="analytic_lidar", lidar=True,
                                            expect_pd=True, neg_info=False),
        "BGM-L":       lambda: BeliefFilter(lidar=True),
        "BGM-M":       lambda: BeliefFilter(lanes=True),
        "BGM-LM":      lambda: BeliefFilter(lidar=True, lanes=True),
        "BGM-LM-noNeg":   lambda: BeliefFilter(lidar=True, lanes=True, neg_info=False),
        "BGM-LM-meanPD":  lambda: BeliefFilter(lidar=True, lanes=True, expect_pd=False, neg_info=False),
        "BGM-LM-noVisPD": lambda: BeliefFilter(lidar=True, lanes=True, pd_vis=False, neg_info=False),
        "BGM-LM-Decay":   lambda: BeliefFilter(lidar=True, lanes=True, exist_mode="decay", neg_info=False,
                                               pd_mode="const", expect_pd=False),
        "BGM-LM-noCtx":   lambda: BeliefFilter(lidar=True, lanes=True, ctx=False, accel=False),
        # v002: forms of negative information, and the learned-noise / learned-maneuver split
        "BGM-LM-negCov":  lambda: BeliefFilter(lidar=True, lanes=True, neg_mode="cov"),
        "BGM-LM-negGate": lambda: BeliefFilter(lidar=True, lanes=True, neg_mode="gate"),
        "BGM-LM-constQ":  lambda: BeliefFilter(lidar=True, lanes=True, learn_q=False),
        "BGM-LM-noAccel": lambda: BeliefFilter(lidar=True, lanes=True, accel=False),
        "BGM-LM-motionNoCtx": lambda: BeliefFilter(lidar=True, lanes=True, motion_ctx=False),
        "BGM-motionNoCtx": lambda: BeliefFilter(motion_ctx=False),
        # v004 BGM-2 step 1: heavy-tailed detections (H32); base = BGM-motionNoCtx (nuScenes default after H25)
        "BGM-robust": lambda: BeliefFilter(motion_ctx=False, meas="mix", q_cap=True),
        "BGM-mix": lambda: BeliefFilter(motion_ctx=False, meas="mix"),
        "BGM-qcap": lambda: BeliefFilter(motion_ctx=False, q_cap=True),
        "BGM-robust-beta": lambda: _with(BeliefFilter(motion_ctx=False, meas="mix", q_cap=True), beta_nll=0.5),
        # v005 BGM-3 (src/bgm/bgm3.py) and its pre-registered ablations; beta-NLL 0.5 fixed in docs/v005.md Part IV
        "BGM3": lambda: _with(_bgm3(), beta_nll=0.5),
        "BGM3-noS": lambda: _with(_bgm3(static_mode=False), beta_nll=0.5),
        "BGM3-fixPi": lambda: _with(_bgm3(ctx_pi=False), beta_nll=0.5),
        "BGM3-noPartial": lambda: _with(_bgm3(partial=False), beta_nll=0.5),
        "BGM3-noCal": lambda: _with(_bgm3(calib=False), beta_nll=0.5),
        "BGM-noAccel":     lambda: BeliefFilter(accel=False),
    }
    return zoo[name]()
