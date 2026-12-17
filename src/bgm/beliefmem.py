"""BeliefMem: Bernoulli existence + interacting-multiple-model Gaussian memory with three motion regimes.

Designed from the nuScenes analysis of docs/v005.md (Part I) and fixed before any run (Part IV):
  * regimes S (standing: v = 0), C (cruising: constant velocity, low process noise), K (manoeuvring: constant
    velocity, high process noise); each has its own Gaussian over [x, y, vx, vy];
  * regime switches are allowed at every step, also while hidden (start / stop / turn inside an occlusion):
    an IMM whose transition matrix is predicted from the context h, the class, the time since detection and the
    visibility (recurrent-switching style), mixed by moment matching before the regime-wise prediction;
  * the detected velocity is evidence on the regime: S expects vz ~ N(0, s_vS^2), C and K measure the velocity,
    so the regime posterior learns "standing vs moving" from the velocity history (v005 I.3: AUROC 0.96);
  * measurement noise depends on partial-view cues (score, visibility, size of the detection relative to the
    track, |vz|), so a half-seen box (centre shifted, velocity wrong) is trusted less;
  * process noise is capped per regime and class (v004: unbounded learned noise runs away under NLL);
  * existence is BGM's Bernoulli filter with learned P_S and visibility-dependent P_D (no negative information:
    v004 F3); output = mixture of the regime Gaussians, each covariance rescaled by a learned calibration term.
Options (paper ablations / baseline): static_mode / maneuver_mode switch regimes S / K off; ctx_pi=False uses
a per-class constant transition matrix; partial=False drops the partial-view cues of R; calib=False drops the
output calibration; learned=False is the classical IMM-Bernoulli filter (IMM-Bern): same regimes and updates,
but every learned function is replaced by its per-class constant (no context, no visibility-dependent P_D).
Interface as models.BeliefFilter: forward(B) -> dict(mu, cov, r, mix_pi, mix_mu, mix_cov).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .models import mlp, visibility_b, sigma_points, EPS

CAP_S = 0.3                                   # m / sqrt(s): random walk of a standing object's position
CAP_C = torch.tensor([2.0, 1.0, 2.0])         # m/s^2, cruising (vehicle, pedestrian, two-wheeler)
CAP_K = torch.tensor([6.0, 3.0, 6.0])         # m/s^2, manoeuvring
LOG2PI = math.log(2 * math.pi)


def _isp(x):
    return math.log(math.expm1(x))


def gauss_logpdf(y, S):
    """log N(y; 0, S) for y [..., d], S [..., d, d]."""
    d = y.shape[-1]
    sol = torch.linalg.solve(S, y[..., None])
    return -0.5 * ((y[..., None, :] @ sol)[..., 0, 0] + torch.logdet(S) + d * LOG2PI)


class BeliefMem(nn.Module):
    exist_mode = "bernoulli"
    def __init__(self, hid=32, static_mode=True, ctx_pi=True, partial=True, calib=True, maneuver_mode=True, learned=True):
        super().__init__()
        C = 3
        if not learned:
            ctx_pi, partial, calib = False, False, False
        self.hid, self.static_mode, self.ctx_pi, self.partial, self.calib = hid, static_mode, ctx_pi, partial, calib
        self.maneuver_mode, self.learned = maneuver_mode, learned
        self.off = ([0] if not static_mode else []) + ([2] if not maneuver_mode else [])   # regimes switched off
        self.gru = nn.GRUCell(1 + 2 + 1 + 3 + 1 + 3 + 1 + 1 + 3, hid)
        # regimes
        self.pi_bias = nn.Parameter(4.0 * torch.eye(3).repeat(C, 1, 1))          # [class, from, to]
        if ctx_pi:
            self.f_pi = mlp(hid + 3 + 1 + 3, 32, 9, bias_init=0.0)
        self.f_pi0 = mlp(1 + 1 + 3 + 1, 16, 3, bias_init=0.0)
        # process noise (raw, before the capped sigmoid) + context residuals
        self.q_c = nn.Parameter(torch.zeros(C, 3))
        self.f_q = mlp(hid + 3 + 1, 32, 3, bias_init=0.0)
        # measurement noise (std of position, velocity) and the standing regime's velocity spread
        self.rp_c = nn.Parameter(torch.full((C,), _isp(0.3))); self.rv_c = nn.Parameter(torch.full((C,), _isp(0.8)))
        self.f_r = mlp(3 + 1 + 3 + (2 if partial else 0), 32, 2, bias_init=0.0)
        self.sv_c = nn.Parameter(torch.full((C,), _isp(0.2)))
        # existence
        self.ps_c = nn.Parameter(torch.full((C,), 5.0)); self.f_ps = mlp(hid + 3 + 3, 32, 1, bias_init=0.0)
        self.pd_c = nn.Parameter(torch.zeros(C)); self.f_pd = mlp(3 + hid + 3, 32, 1, bias_init=0.0)
        # output calibration per regime
        if calib:
            self.f_cal = mlp(1 + 3 + 1, 16, 3, bias_init=0.0)
        if not learned:
            self.pi0_c = nn.Parameter(torch.zeros(C, 3))                         # constant initial regime prior

    # ------------------------------------------------------------------ pieces
    def _mask_s(self, logit_or_p, is_prob):
        """Switch off the disabled regimes (last axis = regime)."""
        if not self.off:
            return logit_or_p
        x = logit_or_p.clone()
        if is_prob:
            x[..., self.off] = 0.0
            return x / x.sum(-1, keepdim=True).clamp_min(1e-9)
        x[..., self.off] = -1e9
        return x

    def _R(self, vis, score, oh, size_ratio, speed):
        c = oh.argmax(-1)
        b = torch.stack([self.rp_c[c], self.rv_c[c]], -1)
        if self.learned:
            inp = [vis[:, :3], score[:, None], oh] + ([size_ratio[:, None] - 1.0, speed[:, None] / 10] if self.partial else [])
            b = b + self.f_r(torch.cat(inp, -1))
        return Fn.softplus(b) + 0.03                                           # [N, 2] std (position, velocity)

    def init_state(self, z0, vz0, score0, cls, zrad0=None, rad=None):
        N = len(cls)
        oh = Fn.one_hot(cls, 3).float()
        ratio = torch.ones(N) if zrad0 is None else (zrad0 / rad.clamp_min(0.1)).clamp(0, 3)
        Rs = self._R(torch.zeros(N, 3), score0, oh, ratio, vz0.norm(dim=-1))
        Pd = torch.diag_embed(torch.cat([Rs[:, :1].expand(-1, 2), Rs[:, 1:].expand(-1, 2)], -1) ** 2)
        mu = torch.stack([torch.cat([z0, torch.zeros_like(vz0)], -1), torch.cat([z0, vz0], -1), torch.cat([z0, vz0], -1)], 1)
        P = Pd[:, None].repeat(1, 3, 1, 1)
        P[:, 0, 2:, :] = 0; P[:, 0, :, 2:] = 0; P[:, 0, 2, 2] = P[:, 0, 3, 3] = 1e-4
        if self.learned:
            pi = torch.softmax(self.f_pi0(torch.cat([torch.log1p(vz0.norm(dim=-1))[:, None], score0[:, None], oh,
                                                     (rad if rad is not None else torch.ones(N))[:, None] / 3], -1)), -1)
        else:
            pi = torch.softmax(self.pi0_c[oh.argmax(-1)], -1)
        pi = self._mask_s(pi, True)
        return dict(mu=mu, P=P, pi=pi, r=torch.ones(N), h=torch.zeros(N, self.hid), tau=torch.zeros(N),
                    cls=cls, oh=oh, vis=torch.zeros(N, 3))

    @staticmethod
    def _collapse(pi, m, C):
        """Moment matching of the regime mixture: pi [N,3], m [N,3,2], C [N,3,2,2] -> [N,2], [N,2,2]."""
        mm = (pi[..., None] * m).sum(1)
        d = m - mm[:, None]
        CC = (pi[..., None, None] * (C + d[..., :, None] * d[..., None, :])).sum(1)
        return mm, 0.5 * (CC + CC.transpose(-1, -2))

    def predict(self, S, o, first=False):
        mu, P, pi, r, h, tau, oh, cls = S["mu"], S["P"], S["pi"], S["r"], S["h"], S["tau"], S["oh"], S["cls"]
        N = len(cls); c = oh.argmax(-1); dt = o["dt"]
        if not first:
            # ---- regime transition (context-dependent IMM)
            logits = self.pi_bias[c]
            if self.ctx_pi:
                logits = logits + self.f_pi(torch.cat([h, oh, tau[:, None] / 5, S["vis"]], -1)).view(N, 3, 3)
            Pi = torch.softmax(self._mask_s(logits, False), -1)                  # rows: from, cols: to
            cj = torch.einsum("ni,nij->nj", pi, Pi).clamp_min(1e-9)
            w = pi[:, :, None] * Pi / cj[:, None, :]                             # w[i, j] = P(from i | to j)
            mu0 = torch.einsum("nij,nik->njk", w, mu)
            d = mu[:, :, None, :] - mu0[:, None, :, :]
            P0 = torch.einsum("nij,nikl->njkl", w, P) + torch.einsum("nij,nijk,nijl->njkl", w, d, d)
            mu0 = mu0.clone(); P0 = P0.clone()
            mu0[:, 0, 2:] = 0.0                                                  # standing regime: no velocity
            P0[:, 0, 2:, :] = 0.0; P0[:, 0, :, 2:] = 0.0; P0[:, 0, 2, 2] = P0[:, 0, 3, 3] = 1e-4
            # ---- regime-wise motion
            spd = mu0[:, 1, 2:].norm(dim=-1)
            q = self.q_c[c] + (self.f_q(torch.cat([h, oh, spd[:, None] / 10], -1)) if self.learned else 0.0)
            sS = CAP_S * torch.sigmoid(q[:, 0]) + 0.01
            sC = CAP_C.to(q)[c] * torch.sigmoid(q[:, 1]) + 0.02
            sK = CAP_K.to(q)[c] * torch.sigmoid(q[:, 2]) + 0.02
            I4 = torch.eye(4)
            Fm = I4.expand(N, 4, 4).clone(); Fm[:, 0, 2] = dt; Fm[:, 1, 3] = dt
            G = torch.zeros(N, 4, 2); G[:, 0, 0] = G[:, 1, 1] = 0.5 * dt ** 2; G[:, 2, 0] = G[:, 3, 1] = dt
            GGt = G @ G.transpose(-1, -2)
            muS = mu0[:, 0]
            PS = P0[:, 0].clone(); PS[:, 0, 0] = PS[:, 0, 0] + sS ** 2 * dt; PS[:, 1, 1] = PS[:, 1, 1] + sS ** 2 * dt
            muC = (Fm @ mu0[:, 1, :, None])[..., 0]; PC = Fm @ P0[:, 1] @ Fm.transpose(-1, -2) + sC[:, None, None] ** 2 * GGt
            muK = (Fm @ mu0[:, 2, :, None])[..., 0]; PK = Fm @ P0[:, 2] @ Fm.transpose(-1, -2) + sK[:, None, None] ** 2 * GGt
            mu = torch.stack([muS, muC, muK], 1)
            P = torch.stack([PS, PC, PK], 1); P = 0.5 * (P + P.transpose(-1, -2))
            pi = cj
            tau = tau + dt
        # ---- visibility of the collapsed predicted belief
        with torch.no_grad():
            m2, C2 = self._collapse(pi, mu[..., :2], P[..., :2, :2])
            cpos = m2.detach() + o["origin"]
            sp_pts, wsp = sigma_points(cpos, C2.detach())
            vis_s = visibility_b(sp_pts, o["rad"], o["ego"], o["occ"], o["ov"], o["self"])
            vis_m = vis_s[:, 0]
        if self.learned:
            r_pred = r if first else torch.sigmoid(self.ps_c[c] + self.f_ps(torch.cat([h, vis_m, oh], -1))[:, 0]) * r
            pd_s = torch.sigmoid(self.f_pd(torch.cat([vis_s, h[:, None].expand(-1, 5, -1), oh[:, None].expand(-1, 5, -1)], -1))[..., 0]
                                 + self.pd_c[c][:, None])
        else:                                                                     # classical: constant P_S, P_D
            r_pred = r if first else torch.sigmoid(self.ps_c[c]) * r
            pd_s = torch.sigmoid(self.pd_c[c])[:, None].expand(-1, 5)
        pd_bar = (pd_s * wsp).sum(-1).clamp(0.0, 0.999)
        return dict(S, mu=mu, P=P, pi=pi, tau=tau), dict(vis_m=vis_m, r_pred=r_pred, pd_bar=pd_bar)

    def update(self, S, A, o, first=False):
        mu, P, pi, h, tau, oh, cls = S["mu"], S["P"], S["pi"], S["h"], S["tau"], S["oh"], S["cls"]
        N = len(cls); c = oh.argmax(-1)
        d, score, vis_m = o["det"], o["score"], A["vis_m"]
        vz = o["vz"]; vspeed = vz.norm(dim=-1)
        ratio = (o["zrad"] / o["rad"].clamp_min(0.1)).clamp(0, 3) if "zrad" in o else torch.ones(N)
        ratio = torch.where(d, ratio, torch.ones_like(ratio))
        Rs = self._R(vis_m, score, oh, ratio, torch.where(d, vspeed, torch.zeros_like(vspeed)))
        rp2, rv2 = Rs[:, 0] ** 2, Rs[:, 1] ** 2
        I4 = torch.eye(4)
        # ---- moving regimes (C, K): position + velocity measurement
        Rm = torch.diag_embed(torch.stack([rp2, rp2, rv2, rv2], -1))
        zfull = torch.cat([o["z"], vz], -1)
        mus, Ps, lls = [], [], []
        for j in (1, 2):
            y = zfull - mu[:, j]
            Sj = P[:, j] + Rm
            K = P[:, j] @ torch.linalg.inv(Sj)
            IK = I4 - K
            mus.append(mu[:, j] + (K @ y[..., None])[..., 0])
            Ps.append(IK @ P[:, j] @ IK.transpose(-1, -2) + K @ Rm @ K.transpose(-1, -2))
            lls.append(gauss_logpdf(y, Sj))
        # ---- standing regime: position measurement, velocity evidence vz ~ N(0, s_vS^2 + R_v)
        H = torch.zeros(N, 2, 4); H[:, 0, 0] = H[:, 1, 1] = 1.0
        yS = o["z"] - mu[:, 0, :2]
        SS = P[:, 0, :2, :2] + rp2[:, None, None] * torch.eye(2)
        KS = P[:, 0] @ H.transpose(-1, -2) @ torch.linalg.inv(SS)
        IKS = I4 - KS @ H
        muS = mu[:, 0] + (KS @ yS[..., None])[..., 0]
        PS = IKS @ P[:, 0] @ IKS.transpose(-1, -2) + KS @ (rp2[:, None, None] * torch.eye(2)) @ KS.transpose(-1, -2)
        sv2 = (Fn.softplus(self.sv_c[c]) + 0.02) ** 2 + rv2
        llS = gauss_logpdf(yS, SS) + gauss_logpdf(vz, sv2[:, None, None] * torch.eye(2))
        mu_u = torch.stack([muS] + mus, 1); P_u = torch.stack([PS] + Ps, 1)
        ll = torch.stack([llS] + lls, 1)
        lp = self._mask_s(torch.log(pi.clamp_min(1e-9)) + ll, False)
        pi_u = torch.softmax(lp, -1)
        if first:
            pi_u = pi                                                             # the prior already saw this detection
            mu_u, P_u = mu, P
        mu = torch.where(d[:, None, None], mu_u, mu)
        P = torch.where(d[:, None, None, None], P_u, P); P = 0.5 * (P + P.transpose(-1, -2))
        pi = torch.where(d[:, None], pi_u, pi)
        # ---- existence (Bernoulli; associated detection -> exists)
        r_pred, pd = A["r_pred"], A["pd_bar"]
        r_miss = r_pred * (1 - pd) / (1 - r_pred * pd).clamp_min(1e-6)
        r = torch.where(d, torch.ones_like(r_pred), r_miss)
        tau = torch.where(d, torch.zeros_like(tau), tau)
        # ---- context
        innov = torch.where(d[:, None], (o["z"] - S["mu"][:, 1, :2]) / 5.0, torch.zeros(N, 2))
        df = d.float()[:, None]
        inp = torch.cat([df, innov, score[:, None] * df, vis_m, tau[:, None] / 5.0, oh,
                         (vspeed[:, None] / 10) * df, ratio[:, None] * df, pi], -1)
        if self.learned:
            h = self.gru(inp, h)
        # ---- outputs: regime mixture with calibrated covariances
        cov = P[..., :2, :2]
        if self.calib:
            cal = self.f_cal(torch.cat([tau[:, None] / 5.0, oh, df], -1)).clamp(-3, 3)
            cov = cov * torch.exp(cal)[..., None, None]
        cov = cov + EPS * torch.eye(2)
        m2, C2 = self._collapse(pi, mu[..., :2], cov)
        S = dict(mu=mu, P=P, pi=pi, r=r, h=h, tau=tau, cls=cls, oh=oh, vis=vis_m)
        return S, dict(mu=m2, cov=C2 + EPS * torch.eye(2), r=r, mix_pi=pi, mix_mu=mu[..., :2], mix_cov=cov)

    def step(self, S, o, first=False):
        Sp, A = self.predict(S, o, first)
        return self.update(Sp, A, o, first)

    def forward(self, B):
        N, K = B["mask"].shape
        zrad = B["zrad"] if "zrad" in B else B["rad"][:, None].expand(N, K)
        S = self.init_state(B["z_loc"][:, 0], B["vz"][:, 0], B["score"][:, 0], B["cls"], zrad[:, 0], B["rad"])
        outs = {k: [] for k in ("mu", "cov", "r", "mix_pi", "mix_mu", "mix_cov")}
        for k in range(K):
            f = B["frame"][:, k]
            o = dict(dt=B["dt"][:, k], det=B["det"][:, k], z=B["z_loc"][:, k], vz=B["vz"][:, k], score=B["score"][:, k],
                     origin=B["origin"], rad=B["rad"], ego=B["ego"][f], occ=B["occ"][f], ov=B["ov"][f], self=B["self"][:, k],
                     zrad=zrad[:, k])
            S, out = self.step(S, o, first=(k == 0))
            for kk in outs:
                outs[kk].append(out[kk])
        o = {k: torch.stack(v, 1) for k, v in outs.items()}
        return dict(mu=o["mu"] + B["origin"][:, None], cov=o["cov"], r=o["r"].clamp(1e-4, 1 - 1e-4),
                    mix_pi=o["mix_pi"], mix_mu=o["mix_mu"] + B["origin"][:, None, None], mix_cov=o["mix_cov"])
