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
v007 pilot (B3): ctx="conv" replaces the recurrent GRU context by a causal convolution over the input features X
(no dependence on the filter's own posterior); vis_src="input" takes the visibility from X (at the constant-velocity
extrapolation of the last detection) instead of the sigma points of the belief.
v007 pilot (B5, scannable core): mix=False drops the IMM mixing (a bank of regime-wise Kalman filters whose weights
follow the regime chain, so no step depends on the filter's posterior); q_src="input" reads the speed for the process
noise from X (last detected speed) instead of the cruising mean; ps_regime=True makes existence and regime one chain
(survival per regime); detectability=True adds a present-but-undetectable state (IPDA "Markov chain two", Musicki
et al.): joint weights q[regime, detectable / undetectable] given existence, and P_D only acts on the detectable state.
roi_out=True: the label "present" means exists AND inside the 50 m ROI, so the output probability is
P(exists) x P(position inside the ROI | belief) (roi_prob); the survival no longer has to absorb ROI exits.
ex_head=True (needs roi_out): a learned residual on that posterior, logit r = logit(P(exists) P(in ROI)) + f_ex(features),
features read elementwise from the filter output and the inputs (X, tau, regime weights, belief spread, range, context),
last layer zero-initialised so training starts from the Bayesian posterior; still parallel in time.
r_age=True: the measurement noise also reads the track's detection count (X[..., 12] = log1p(n_det) / 5): CenterPoint's
velocity on a track's first detection is 2-3x less accurate (mean error 0.68 vs 0.20-0.30 m/s later, v007 Bước 15).
along_across=True (v009): the process noise of C and K has separate levels along and across the regime's velocity.
neg_info=True (v009): a miss is evidence on where the object is. P_D is evaluated at the sigma points of every regime;
the regime weights are multiplied by P(miss | regime) and the C and K Gaussians are re-weighted by 1 - P_D (moment
matching, as BeliefFilter's neg_mode='full'); S keeps its Gaussian (v004 F3: the shift hurts standing objects).
r_floor: lower clamp of the output probability (1e-4 by default; ties at the floor lose ranking information).
Interface as models.BeliefFilter: forward(B) -> dict(mu, cov, r, mix_pi, mix_mu, mix_cov).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .models import mlp, visibility_b, visibility_z, zbuffer, sigma_points, EPS
from .geometry import ROI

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
    def __init__(self, hid=32, static_mode=True, ctx_pi=True, partial=True, calib=True, maneuver_mode=True, learned=True,
                 ctx="gru", vis_src="belief", F=14, kernel=5, mix=True, q_src="belief", ps_regime=False,
                 detectability=False, roi_out=False, ex_head=False, r_age=False, r_floor=1e-4,
                 along_across=False, neg_info=False):
        super().__init__()
        self.ctx, self.vis_src = ctx, vis_src
        self.mix, self.q_src, self.ps_regime, self.detect = mix, q_src, ps_regime, detectability
        self.roi_out = roi_out
        self.r_age, self.r_floor = r_age, r_floor
        if ex_head:
            assert roi_out and ctx == "conv"
            self.f_ex = mlp(F + 1 + 1 + 1 + 3 + 1 + 1 + hid, 32, 1, bias_init=0.0)
        self.joint = ps_regime or detectability                                   # existence x regime (x detectability)
        self.lx, self.neg = along_across, neg_info
        self.hold_miss = False                                                    # v010 A2, inference only: no regime transition on a miss
        assert not neg_info or (learned and vis_src == "belief" and not self.joint)
        C = 3
        nq = 5 if along_across else 3                                             # S, C, K (+ C, K across the heading)
        if not learned:
            ctx_pi, partial, calib = False, False, False
        self.hid, self.static_mode, self.ctx_pi, self.partial, self.calib = hid, static_mode, ctx_pi, partial, calib
        self.maneuver_mode, self.learned = maneuver_mode, learned
        self.off = ([0] if not static_mode else []) + ([2] if not maneuver_mode else [])   # regimes switched off
        if ctx == "gru":
            self.gru = nn.GRUCell(1 + 2 + 1 + 3 + 1 + 3 + 1 + 1 + 3, hid)
        else:                                                                     # input-only context
            self.enc_in = nn.Linear(F, hid)
            self.enc_conv = nn.Conv1d(hid, hid, kernel, groups=hid)
            self.enc_out = nn.Linear(hid, hid)
        # regimes
        self.pi_bias = nn.Parameter(4.0 * torch.eye(3).repeat(C, 1, 1))          # [class, from, to]
        if ctx_pi:
            self.f_pi = mlp(hid + 3 + 1 + 3, 32, 9, bias_init=0.0)
        self.f_pi0 = mlp(1 + 1 + 3 + 1, 16, 3, bias_init=0.0)
        # process noise (raw, before the capped sigmoid) + context residuals
        self.q_c = nn.Parameter(torch.zeros(C, nq))
        self.f_q = mlp(hid + 3 + 1, 32, nq, bias_init=0.0)
        # measurement noise (std of position, velocity) and the standing regime's velocity spread
        self.rp_c = nn.Parameter(torch.full((C,), _isp(0.3))); self.rv_c = nn.Parameter(torch.full((C,), _isp(0.8)))
        self.f_r = mlp(3 + 1 + 3 + (2 if partial else 0) + (1 if r_age else 0), 32, 2, bias_init=0.0)
        self.sv_c = nn.Parameter(torch.full((C,), _isp(0.2)))
        # existence
        self.ps_c = nn.Parameter(torch.full((C,), 5.0)); self.f_ps = mlp(hid + 3 + 3, 32, 3 if ps_regime else 1, bias_init=0.0)
        if detectability:
            self.dt_c = nn.Parameter(torch.tensor([-3.0, -2.0]).repeat(C, 1))      # logits of D -> U, U -> D
            self.f_dt = mlp(hid + 3 + 1 + 3, 16, 2, bias_init=0.0)
            self.psu_c = nn.Parameter(torch.zeros(C))                            # survival logit offset while undetectable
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

    def _R(self, vis, score, oh, size_ratio, speed, age=None):
        c = oh.argmax(-1)
        b = torch.stack([self.rp_c[c], self.rv_c[c]], -1)
        if self.learned:
            inp = [vis[:, :3], score[:, None], oh] + ([size_ratio[:, None] - 1.0, speed[:, None] / 10] if self.partial else [])
            inp = inp + ([age[:, None]] if getattr(self, "r_age", False) else [])
            b = b + self.f_r(torch.cat(inp, -1))
        return Fn.softplus(b) + 0.03                                           # [N, 2] std (position, velocity)

    def init_state(self, z0, vz0, score0, cls, zrad0=None, rad=None, age0=None):
        N = len(cls)
        oh = Fn.one_hot(cls, 3).float()
        ratio = torch.ones(N) if zrad0 is None else (zrad0 / rad.clamp_min(0.1)).clamp(0, 3)
        Rs = self._R(torch.zeros(N, 3), score0, oh, ratio, vz0.norm(dim=-1), age0)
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
        S = dict(mu=mu, P=P, pi=pi, r=torch.ones(N), h=torch.zeros(N, self.hid), tau=torch.zeros(N),
                 cls=cls, oh=oh, vis=torch.zeros(N, 3))
        if self.joint:                                                            # just detected: detectable
            S["q"] = torch.stack([pi, torch.zeros_like(pi)], -1) if self.detect else pi[..., None]
        return S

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
            if self.joint:
                Dm = torch.ones(N, 1, 1)
                if self.detect:
                    a = torch.sigmoid(self.dt_c[c] + self.f_dt(torch.cat([h, oh, tau[:, None] / 5, S["vis"]], -1)))
                    Dm = torch.stack([torch.stack([1 - a[:, 0], a[:, 0]], -1), torch.stack([a[:, 1], 1 - a[:, 1]], -1)], -2)
                qj = torch.einsum("nie,nij,nef->njf", S["q"], Pi, Dm)
            if self.mix:
                w = pi[:, :, None] * Pi / cj[:, None, :]                         # w[i, j] = P(from i | to j)
                mu0 = torch.einsum("nij,nik->njk", w, mu)
                d = mu[:, :, None, :] - mu0[:, None, :, :]
                P0 = torch.einsum("nij,nikl->njkl", w, P) + torch.einsum("nij,nijk,nijl->njkl", w, d, d)
            else:                                                                 # bank of regime-wise filters
                mu0, P0 = mu, P
            if self.hold_miss:                                                    # transition matrix = identity on a miss
                d = o["det"]
                mu0 = torch.where(d[:, None, None], mu0, mu); P0 = torch.where(d[:, None, None, None], P0, P)
                cj = torch.where(d[:, None], cj, pi)
            mu0 = mu0.clone(); P0 = P0.clone()
            mu0[:, 0, 2:] = 0.0                                                  # standing regime: no velocity
            P0[:, 0, 2:, :] = 0.0; P0[:, 0, :, 2:] = 0.0; P0[:, 0, 2, 2] = P0[:, 0, 3, 3] = 1e-4
            # ---- regime-wise motion
            spd = o["xspd"] if self.q_src == "input" else mu0[:, 1, 2:].norm(dim=-1)
            q = self.q_c[c] + (self.f_q(torch.cat([h, oh, spd[:, None] / 10], -1)) if self.learned else 0.0)
            sS = CAP_S * torch.sigmoid(q[:, 0]) + 0.01
            sC = CAP_C.to(q)[c] * torch.sigmoid(q[:, 1]) + 0.02
            sK = CAP_K.to(q)[c] * torch.sigmoid(q[:, 2]) + 0.02
            I4 = torch.eye(4)
            Fm = I4.expand(N, 4, 4).clone(); Fm[:, 0, 2] = dt; Fm[:, 1, 3] = dt
            G = torch.zeros(N, 4, 2); G[:, 0, 0] = G[:, 1, 1] = 0.5 * dt ** 2; G[:, 2, 0] = G[:, 3, 1] = dt
            GGt = G @ G.transpose(-1, -2)
            QC, QK = sC[:, None, None] ** 2 * GGt, sK[:, None, None] ** 2 * GGt
            if self.lx:                                                           # across^2 I + (along^2 - across^2) u u^T
                def split(s_al, cap, raw, v):
                    s2 = (cap.to(q)[c] * torch.sigmoid(raw) + 0.02)[:, None, None] ** 2
                    u = v / torch.sqrt((v * v).sum(-1, keepdim=True) + 0.25)      # -> 0 (isotropic) when nearly standing
                    return G @ (s2 * torch.eye(2) + (s_al[:, None, None] ** 2 - s2) * u[:, :, None] * u[:, None]) @ G.transpose(-1, -2)
                QC, QK = split(sC, CAP_C, q[:, 3], mu0[:, 1, 2:]), split(sK, CAP_K, q[:, 4], mu0[:, 2, 2:])
            muS = mu0[:, 0]
            PS = P0[:, 0].clone(); PS[:, 0, 0] = PS[:, 0, 0] + sS ** 2 * dt; PS[:, 1, 1] = PS[:, 1, 1] + sS ** 2 * dt
            muC = (Fm @ mu0[:, 1, :, None])[..., 0]; PC = Fm @ P0[:, 1] @ Fm.transpose(-1, -2) + QC
            muK = (Fm @ mu0[:, 2, :, None])[..., 0]; PK = Fm @ P0[:, 2] @ Fm.transpose(-1, -2) + QK
            mu = torch.stack([muS, muC, muK], 1)
            P = torch.stack([PS, PC, PK], 1); P = 0.5 * (P + P.transpose(-1, -2))
            pi = cj
            tau = tau + dt
        if self.joint and first:
            qj = S["q"]
        # ---- visibility of the collapsed predicted belief
        with torch.no_grad():
            m2, C2 = self._collapse(pi, mu[..., :2], P[..., :2, :2])
            cpos = m2.detach() + o["origin"]
            sp_pts, wsp = sigma_points(cpos, C2.detach())
            if self.vis_src == "input":                                           # same visibility at every point
                vis_s = o["xvis"][:, None].expand(-1, 5, -1)
            elif "zb" in o:
                vis_s = visibility_z(sp_pts, o["rad"], o["ego"], o["zb"], o["f"], o["self"])
            else:
                vis_s = visibility_b(sp_pts, o["rad"], o["ego"], o["occ"], o["ov"], o["self"])
            vis_m = vis_s[:, 0]
        if self.joint:                                                            # survival per (regime, detectability)
            r_pred = r
            if not first:
                lg = (self.ps_c[c][:, None] + self.f_ps(torch.cat([h, vis_m, oh], -1))).expand(N, 3)[..., None]
                if self.detect:
                    lg = torch.cat([lg, lg + self.psu_c[c][:, None, None]], -1)
                sq = torch.sigmoid(lg) * qj
                sur = sq.sum((1, 2)).clamp_min(1e-9)
                r_pred = sur * r; qj = sq / sur[:, None, None]; pi = qj.sum(-1)
            pd_s = torch.sigmoid(self.f_pd(torch.cat([vis_s, h[:, None].expand(-1, 5, -1), oh[:, None].expand(-1, 5, -1)], -1))[..., 0]
                                 + self.pd_c[c][:, None])
        elif self.learned:
            r_pred = r if first else torch.sigmoid(self.ps_c[c] + self.f_ps(torch.cat([h, vis_m, oh], -1))[:, 0]) * r
            pd_s = torch.sigmoid(self.f_pd(torch.cat([vis_s, h[:, None].expand(-1, 5, -1), oh[:, None].expand(-1, 5, -1)], -1))[..., 0]
                                 + self.pd_c[c][:, None])
        else:                                                                     # classical: constant P_S, P_D
            r_pred = r if first else torch.sigmoid(self.ps_c[c]) * r
            pd_s = torch.sigmoid(self.pd_c[c])[:, None].expand(-1, 5)
        pd_bar = (pd_s * wsp).sum(-1).clamp(0.0, 0.999)
        A = dict(vis_m=vis_m, r_pred=r_pred, pd_bar=pd_bar)
        if self.neg:                                                              # P_D at the sigma points of each regime
            with torch.no_grad():
                pts, _ = sigma_points(mu[..., :2].flatten(0, 1) + o["origin"].repeat_interleave(3, 0), P[..., :2, :2].flatten(0, 1))
                vis_g = visibility_b(pts.view(N, 15, 2), o["rad"], o["ego"], o["occ"], o["ov"], o["self"])
                A["off"] = pts.view(N, 3, 5, 2) - (mu[..., :2] + o["origin"][:, None])[:, :, None]
            pd_g = torch.sigmoid(self.f_pd(torch.cat([vis_g, h[:, None].expand(-1, 15, -1), oh[:, None].expand(-1, 15, -1)], -1))[..., 0]
                                 + self.pd_c[c][:, None]).view(N, 3, 5)
            A["w_miss"] = wsp * (1 - pd_g).clamp_min(1e-3)                        # [N,3,5], sums to P(miss | regime)
            A["pd_bar"] = 1 - (pi * A["w_miss"].sum(-1)).sum(-1)
        S = dict(S, mu=mu, P=P, pi=pi, tau=tau)
        if self.joint:
            S["q"] = qj
        return S, A

    @staticmethod
    def _miss(mu, P, pi, A):
        """Bayes update of the regime mixture on a miss: weights x P(miss | regime); C and K moment-matched to their
        sigma points re-weighted by 1 - P_D."""
        lm = A["w_miss"].sum(-1)                                                  # [N,3]
        pi = pi * lm; pi = pi / pi.sum(-1, keepdim=True)
        ww = (A["w_miss"] / lm[..., None])[:, 1:]; off = A["off"][:, 1:]
        dm = (ww[..., None] * off).sum(2)
        d = off - dm[:, :, None]
        C2 = (ww[..., None, None] * d[..., :, None] * d[..., None, :]).sum(2)
        L1 = torch.linalg.cholesky(P[:, 1:, :2, :2] + EPS * torch.eye(2))
        L2 = torch.linalg.cholesky(C2 + EPS * torch.eye(2))
        T = torch.eye(4).repeat(len(mu), 2, 1, 1); T[..., :2, :2] = L2 @ torch.linalg.inv(L1)
        mu = torch.cat([mu[:, :1], mu[:, 1:] + Fn.pad(dm, (0, 2))], 1)
        P = torch.cat([P[:, :1], T @ P[:, 1:] @ T.transpose(-1, -2)], 1)
        return mu, P, pi

    def update(self, S, A, o, first=False):
        mu, P, pi, h, tau, oh, cls = S["mu"], S["P"], S["pi"], S["h"], S["tau"], S["oh"], S["cls"]
        N = len(cls); c = oh.argmax(-1)
        d, score, vis_m = o["det"], o["score"], A["vis_m"]
        vz = o["vz"]; vspeed = vz.norm(dim=-1)
        ratio = (o["zrad"] / o["rad"].clamp_min(0.1)).clamp(0, 3) if "zrad" in o else torch.ones(N)
        ratio = torch.where(d, ratio, torch.ones_like(ratio))
        Rs = self._R(vis_m, score, oh, ratio, torch.where(d, vspeed, torch.zeros_like(vspeed)), o.get("xage"))
        rp2, rv2 = Rs[:, 0] ** 2, Rs[:, 1] ** 2
        # ---- moving regimes (C, K) in one batch: position + velocity measurement
        Rm = torch.diag_embed(torch.stack([rp2, rp2, rv2, rv2], -1))[:, None]           # [N,1,4,4]
        y = torch.cat([o["z"], vz], -1)[:, None] - mu[:, 1:]                            # [N,2,4]
        Pm = P[:, 1:]
        Lc = torch.linalg.cholesky(Pm + Rm)
        Si = torch.cholesky_inverse(Lc)
        K = Pm @ Si
        IK = torch.eye(4) - K
        muM = mu[:, 1:] + (K @ y[..., None])[..., 0]
        PM = IK @ Pm @ IK.transpose(-1, -2) + K @ Rm @ K.transpose(-1, -2)
        llM = -0.5 * ((y[..., None, :] @ Si @ y[..., None])[..., 0, 0]
                      + 2 * torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1) + 4 * LOG2PI)
        # ---- standing regime: position measurement (2x2, closed form), velocity evidence vz ~ N(0, s_vS^2 + R_v)
        yS = o["z"] - mu[:, 0, :2]
        a, b, e = P[:, 0, 0, 0] + rp2, P[:, 0, 0, 1], P[:, 0, 1, 1] + rp2
        det = a * e - b * b
        SSi = torch.stack([torch.stack([e, -b], -1), torch.stack([-b, a], -1)], -2) / det[:, None, None]
        KS = P[:, 0, :, :2] @ SSi                                                       # [N,4,2]
        IKS = torch.eye(4) - Fn.pad(KS, (0, 2))
        muS = mu[:, 0] + (KS @ yS[..., None])[..., 0]
        PS = IKS @ P[:, 0] @ IKS.transpose(-1, -2) + rp2[:, None, None] * (KS @ KS.transpose(-1, -2))
        sv2 = (Fn.softplus(self.sv_c[c]) + 0.02) ** 2 + rv2
        llS = (-0.5 * ((yS[:, None, :] @ SSi @ yS[..., None])[:, 0, 0] + torch.log(det)) - LOG2PI
               - 0.5 * (vz * vz).sum(-1) / sv2 - torch.log(sv2) - LOG2PI)
        mu_u = torch.cat([muS[:, None], muM], 1); P_u = torch.cat([PS[:, None], PM], 1)
        ll = torch.cat([llS[:, None], llM], 1)
        lp = self._mask_s(torch.log(pi.clamp_min(1e-9)) + ll, False)
        pi_u = torch.softmax(lp, -1)
        if first:
            pi_u = pi                                                             # the prior already saw this detection
            mu_u, P_u = mu, P
        if self.neg and not first:
            mu, P, pi = self._miss(mu, P, pi, A)
        mu = torch.where(d[:, None, None], mu_u, mu)
        P = torch.where(d[:, None, None, None], P_u, P); P = 0.5 * (P + P.transpose(-1, -2))
        pi = torch.where(d[:, None], pi_u, pi)
        # ---- existence (Bernoulli; associated detection -> exists)
        r_pred, pd = A["r_pred"], A["pd_bar"]
        if self.joint:
            q = S["q"]
            qd = pi_u if first else torch.softmax(self._mask_s(torch.log(q[..., 0].clamp_min(1e-12)) + ll, False), -1)
            q_det = torch.cat([qd[..., None], torch.zeros_like(q[..., 1:])], -1)
            qm = torch.cat([q[..., :1] * (1 - pd)[:, None, None], q[..., 1:]], -1)
            pm = qm.sum((1, 2)).clamp_min(1e-9)                                   # P(miss | exists)
            r_miss = r_pred * pm / (1 - r_pred * (1 - pm)).clamp_min(1e-6)
            q = torch.where(d[:, None, None], q_det, qm / pm[:, None, None])
            pi = q.sum(-1)
        else:
            r_miss = r_pred * (1 - pd) / (1 - r_pred * pd).clamp_min(1e-6)
        r = torch.where(d, torch.ones_like(r_pred), r_miss)
        tau = torch.where(d, torch.zeros_like(tau), tau)
        # ---- context
        innov = torch.where(d[:, None], (o["z"] - S["mu"][:, 1, :2]) / 5.0, torch.zeros(N, 2))
        df = d.float()[:, None]
        inp = torch.cat([df, innov, score[:, None] * df, vis_m, tau[:, None] / 5.0, oh,
                         (vspeed[:, None] / 10) * df, ratio[:, None] * df, pi], -1)
        if self.learned:
            h = self.gru(inp, h) if self.ctx == "gru" else o["hc"]
        # ---- outputs: regime mixture with calibrated covariances
        cov = P[..., :2, :2]
        if self.calib:
            cal = self.f_cal(torch.cat([tau[:, None] / 5.0, oh, df], -1)).clamp(-3, 3)
            cov = cov * torch.exp(cal)[..., None, None]
        cov = cov + EPS * torch.eye(2)
        m2, C2 = self._collapse(pi, mu[..., :2], cov)
        S = dict(mu=mu, P=P, pi=pi, r=r, h=h, tau=tau, cls=cls, oh=oh, vis=vis_m)
        if self.joint:
            S["q"] = q
        return S, dict(mu=m2, cov=C2 + EPS * torch.eye(2), r=r, mix_pi=pi, mix_mu=mu[..., :2], mix_cov=cov)

    def step(self, S, o, first=False):
        Sp, A = self.predict(S, o, first)
        return self.update(Sp, A, o, first)

    def forward(self, B):
        if getattr(self, "use_scan", False):                                     # same numbers, parallel in time
            from .scanmem import scan_forward
            return scan_forward(self, B)
        N, K = B["mask"].shape
        zrad = B["zrad"] if "zrad" in B else B["rad"][:, None].expand(N, K)
        S = self.init_state(B["z_loc"][:, 0], B["vz"][:, 0], B["score"][:, 0], B["cls"], zrad[:, 0], B["rad"],
                            B["X"][:, 0, 12] if self.r_age else None)
        outs = {k: [] for k in ("mu", "cov", "r", "mix_pi", "mix_mu", "mix_cov")}
        zb = zbuffer(B["ego"], B["occ"], B["ov"]) if getattr(self, "zbuf", False) else None
        if self.ctx == "conv":                                                    # causal, from the inputs only
            u = Fn.silu(self.enc_in(B["X"])).transpose(1, 2)
            u = self.enc_conv(Fn.pad(u, (self.enc_conv.kernel_size[0] - 1, 0)))
            hc = torch.tanh(self.enc_out(Fn.silu(u).transpose(1, 2)))           # [N,K,hid]
        for k in range(K):
            f = B["frame"][:, k]
            o = dict(dt=B["dt"][:, k], det=B["det"][:, k], z=B["z_loc"][:, k], vz=B["vz"][:, k], score=B["score"][:, k],
                     origin=B["origin"], rad=B["rad"], ego=B["ego"][f], occ=B["occ"][f], ov=B["ov"][f], self=B["self"][:, k],
                     zrad=zrad[:, k])
            if self.r_age:
                o["xage"] = B["X"][:, k, 12]
            if zb is not None:
                o.update(zb=zb, f=f)
            if self.ctx == "conv":
                o["hc"] = hc[:, k]
            if self.vis_src == "input":
                o["xvis"] = B["X"][:, k, 6:9]
            if self.q_src == "input":
                o["xspd"] = B["X"][:, k, 4] * 10
            S, out = self.step(S, o, first=(k == 0))
            for kk in outs:
                outs[kk].append(out[kk])
        o = {k: torch.stack(v, 1) for k, v in outs.items()}
        out = dict(mu=o["mu"] + B["origin"][:, None], cov=o["cov"], r=o["r"].clamp(self.r_floor, 1 - 1e-4),
                   mix_pi=o["mix_pi"], mix_mu=o["mix_mu"] + B["origin"][:, None, None], mix_cov=o["mix_cov"])
        return roi_output(self, out, B)


_ROI_PTS = torch.randn(32, 2, generator=torch.Generator().manual_seed(0))       # fixed standard-normal samples


def roi_prob(mu, cov, ego, roi=ROI, soft=0.5):
    """P(|x - ego| <= roi) for x ~ N(mu, cov): fixed reparameterised samples, soft edge (soft m) for gradients."""
    L = torch.linalg.cholesky(cov)
    x = mu[..., None, :] + (L[..., None, :, :] @ _ROI_PTS.to(L)[:, :, None])[..., 0]
    return torch.sigmoid((roi - (x - ego[..., None, :]).norm(dim=-1)) / soft).mean(-1)


def _logit(p, floor=1e-4):
    p = p.clamp(floor, 1 - 1e-4)
    return torch.log(p) - torch.log1p(-p)


def roi_output(model, out, B):
    if getattr(model, "roi_out", False):
        ego = B["ego"][B["frame"]]
        out["r_exist"] = out["r"]
        pin = roi_prob(out["mu"], out["cov"], ego)
        fl = getattr(model, "r_floor", 1e-4)
        out["r"] = (out["r"] * pin).clamp(fl, 1 - 1e-4)
        if hasattr(model, "f_ex"):
            u = Fn.silu(model.enc_in(B["X"])).transpose(1, 2)
            u = model.enc_conv(Fn.pad(u, (model.enc_conv.kernel_size[0] - 1, 0)))
            hc = torch.tanh(model.enc_out(Fn.silu(u).transpose(1, 2)))
            spread = torch.log(out["cov"].diagonal(dim1=-2, dim2=-1).sum(-1))[..., None] / 5
            rng = (out["mu"] - ego).norm(dim=-1)[..., None] / ROI
            feat = torch.cat([B["X"], B["tau"][..., None] / 5, _logit(out["r_exist"], fl)[..., None] / 5,
                              _logit(pin, fl)[..., None] / 5, out["mix_pi"], spread, rng, hc], -1)
            out["r_bayes"] = out["r"]
            out["r"] = torch.sigmoid(_logit(out["r"], fl) + model.f_ex(feat)[..., 0]).clamp(fl, 1 - 1e-4)
    return out
