"""v007 B4: the scannable BeliefMem variants (BeliefMem-SC / -SCE / -SCED) computed in parallel over time.

Every parameter of these models is a function of the inputs X, the detections and dt only, so the recursion of
BeliefMem.forward factorises into
  1. all parameters for every (track, step) at once (batched MLPs, causal convolution);
  2. one Kalman filter per regime as an associative scan (scan.kalman_filter_scan): S on the 2-D position
     (velocity held at 0), C and K on [x, y, vx, vy] with position + velocity measurements;
  3. each regime's one-step predictive likelihood of the detection, elementwise from the scanned posteriors;
  4. the chain {absent} + regime x {detectable, undetectable} as a log-space HMM scan (scan.hmm_filter_scan);
  5. the regime mixture with calibrated covariances, elementwise.
scan_forward(model, B) returns what model(B) returns (same numbers up to float32 rounding; tests/test_scan.py).
"""
import math
import torch
import torch.nn.functional as Fn

from .beliefmem import CAP_S, CAP_C, CAP_K, LOG2PI, roi_output
from .models import EPS
from .scan import kalman_filter_scan, hmm_filter_scan

NEG = -1e4                                                                        # log of an impossible event


def _gauss_ll(y, S):
    L = torch.linalg.cholesky(S)
    sol = torch.cholesky_solve(y[..., None], L)[..., 0]
    return -0.5 * ((y * sol).sum(-1) + 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) + y.shape[-1] * LOG2PI)


def _predictive_ll(m, P, F, Q, H, R, y):
    """log N(y_t; H F_t m_{t-1}, H (F_t P_{t-1} F_t^T + Q_t) H^T + R_t) for every step; m, P = filtered at t-1."""
    mp = (F @ m[..., None])[..., 0]
    Pp = F @ P @ F.transpose(-1, -2) + Q
    S = H @ Pp @ H.transpose(-1, -2) + R
    return _gauss_ll(y - (H @ mp[..., None])[..., 0], 0.5 * (S + S.transpose(-1, -2)))


def scan_forward(model, B):
    M = model
    assert not M.mix and M.q_src == "input" and M.vis_src == "input" and M.ctx == "conv" and not M.off
    N, K = B["mask"].shape
    c = B["cls"]; oh = Fn.one_hot(c, 3).float()
    X = B["X"]; dt = B["dt"]; det = B["det"]; tau = B["tau"]
    zrad = B["zrad"] if "zrad" in B else B["rad"][:, None].expand(N, K)
    S0 = M.init_state(B["z_loc"][:, 0], B["vz"][:, 0], B["score"][:, 0], c, zrad[:, 0], B["rad"], X[:, 0, 12])
    # ---- 1. parameters (step k reads the context of step k - 1, as the sequential update stores it)
    u = Fn.silu(M.enc_in(X)).transpose(1, 2)
    u = M.enc_conv(Fn.pad(u, (M.enc_conv.kernel_size[0] - 1, 0)))
    hc = torch.tanh(M.enc_out(Fn.silu(u).transpose(1, 2)))                        # [N,K,hid]
    xvis = X[..., 6:9]
    h1, oh1 = hc[:, :-1], oh[:, None].expand(N, K - 1, 3)                          # for steps 1..K-1
    vis_prev, tau_prev, vis_k = xvis[:, :-1], tau[:, :-1, None] / 5, xvis[:, 1:]
    T = K - 1
    Pi = torch.softmax(M.pi_bias[c][:, None] + M.f_pi(torch.cat([h1, oh1, tau_prev, vis_prev], -1)).view(N, T, 3, 3), -1)
    qn = M.q_c[c][:, None] + M.f_q(torch.cat([h1, oh1, X[:, 1:, 4:5]], -1))      # X[...,4] = |v_last| / 10
    sS = CAP_S * torch.sigmoid(qn[..., 0]) + 0.01
    sC = CAP_C[c][:, None] * torch.sigmoid(qn[..., 1]) + 0.02
    sK = CAP_K[c][:, None] * torch.sigmoid(qn[..., 2]) + 0.02
    lg = (M.ps_c[c][:, None, None] + M.f_ps(torch.cat([h1, vis_k, oh1], -1))).expand(N, T, 3)[..., None]
    if M.detect:
        lg = torch.cat([lg, lg + M.psu_c[c][:, None, None, None]], -1)
        a = torch.sigmoid(M.dt_c[c][:, None] + M.f_dt(torch.cat([h1, oh1, tau_prev, vis_prev], -1)))
        Dm = torch.stack([torch.stack([1 - a[..., 0], a[..., 0]], -1), torch.stack([a[..., 1], 1 - a[..., 1]], -1)], -2)
    else:
        Dm = torch.ones(N, T, 1, 1)
    sur = torch.sigmoid(lg)                                                        # [N,T,3,E]
    pd = torch.sigmoid(M.f_pd(torch.cat([vis_k, h1, oh1], -1))[..., 0] + M.pd_c[c][:, None]).clamp(0.0, 0.999)
    dk = det[:, 1:]
    vspeed = B["vz"][:, 1:].norm(dim=-1)
    ratio = torch.where(dk, (zrad[:, 1:] / B["rad"][:, None].clamp_min(0.1)).clamp(0, 3), torch.ones_like(vspeed))
    Rs = M._R(vis_k.reshape(-1, 3), B["score"][:, 1:].reshape(-1), oh1.reshape(-1, 3), ratio.reshape(-1),
              torch.where(dk, vspeed, torch.zeros_like(vspeed)).reshape(-1), X[:, 1:, 12].reshape(-1)).view(N, T, 2)
    rp2, rv2 = Rs[..., 0] ** 2, Rs[..., 1] ** 2
    # ---- 2. regime-wise Kalman scans
    I2, I4 = torch.eye(2), torch.eye(4)
    d1 = dt[:, 1:]
    F4 = I4.expand(N, T, 4, 4).clone(); F4[..., 0, 2] = d1; F4[..., 1, 3] = d1
    G = torch.zeros(N, T, 4, 2); G[..., 0, 0] = G[..., 1, 1] = 0.5 * d1 ** 2; G[..., 2, 0] = G[..., 3, 1] = d1
    GG = G @ G.transpose(-1, -2)
    H4 = I4.expand(N, T, 4, 4)
    R4 = torch.diag_embed(torch.stack([rp2, rp2, rv2, rv2], -1))
    y4 = torch.cat([B["z_loc"][:, 1:], B["vz"][:, 1:]], -1)
    F2, H2 = I2.expand(N, T, 2, 2), I2.expand(N, T, 2, 2)
    Q2 = (sS ** 2 * d1)[..., None, None] * I2
    R2 = rp2[..., None, None] * I2
    y2 = B["z_loc"][:, 1:]
    mS0, PS0 = S0["mu"][:, 0, :2], S0["P"][:, 0, :2, :2]
    mS, PS = kalman_filter_scan(mS0, PS0, F2, Q2, H2, R2, y2, dk)
    QM = torch.stack([sC, sK], 2)[..., None, None] ** 2 * GG[:, :, None]           # [N,T,2,4,4]
    mM, PM = kalman_filter_scan(S0["mu"][:, 1:].flatten(0, 1),
                                S0["P"][:, 1:].flatten(0, 1),
                                F4.repeat_interleave(2, 0), QM.transpose(1, 2).flatten(0, 1),
                                H4.repeat_interleave(2, 0), R4.repeat_interleave(2, 0), y4.repeat_interleave(2, 0),
                                dk.repeat_interleave(2, 0))
    mM, PM = mM.view(N, 2, T, 4), PM.view(N, 2, T, 4, 4)
    # ---- 3. predictive likelihoods (filtered state of the previous step, the init for step 1)
    mSp = torch.cat([mS0[:, None], mS[:, :-1]], 1); PSp = torch.cat([PS0[:, None], PS[:, :-1]], 1)
    llS = _predictive_ll(mSp, PSp, F2, Q2, H2, R2, y2)
    sv2 = (Fn.softplus(M.sv_c[c])[:, None] + 0.02) ** 2 + rv2
    vz = B["vz"][:, 1:]
    llS = llS - 0.5 * (vz * vz).sum(-1) / sv2 - torch.log(sv2) - LOG2PI
    mMp = torch.cat([S0["mu"][:, 1:, None], mM[:, :, :-1]], 2); PMp = torch.cat([S0["P"][:, 1:, None], PM[:, :, :-1]], 2)
    llM = _predictive_ll(mMp, PMp, F4[:, None], QM.transpose(1, 2), H4[:, None], R4[:, None], y4[:, None])   # [N,2,T]
    ll = torch.cat([llS[:, None], llM], 1).transpose(1, 2)                           # [N,T,3]
    # ---- 4. existence x regime x detectability chain
    E = sur.shape[-1]
    trans = torch.einsum("ntij,ntef->ntiejf", Pi, Dm) * sur[:, :, None, None]      # [N,T,i,e',j,e]
    trans = trans.reshape(N, T, 3 * E, 3 * E)
    die = (1 - trans.sum(-1)).clamp_min(1e-12)
    Kn = 1 + 3 * E
    log_M = torch.cat([torch.cat([torch.zeros(N, T, 1, 1), torch.full((N, T, 1, 3 * E), NEG)], -1),   # absent stays absent
                       torch.log(torch.cat([die[..., None], trans], -1).clamp_min(1e-30))], -2)
    ld = torch.where(dk[..., None], ll, torch.log1p(-pd)[..., None].expand(N, T, 3))  # detectable states
    lu = torch.where(dk[..., None], torch.full_like(ll, NEG), torch.zeros_like(ll))  # undetectable states
    la = torch.where(dk, torch.full_like(pd, NEG), torch.zeros_like(pd))             # absent
    lpresent = torch.stack([ld, lu], -1)[..., :E].reshape(N, T, 3 * E)
    log_e = torch.cat([la[..., None], lpresent], -1)
    q0 = S0["q"] if M.joint else S0["pi"][..., None]
    log_a0 = torch.cat([torch.full((N, 1), NEG), torch.log(q0.clamp_min(1e-30)).reshape(N, 3 * E)], -1)
    la = hmm_filter_scan(log_a0, log_M, log_e)                                       # [N,T,Kn], normalised log
    r = torch.cat([torch.ones(N, 1), -torch.expm1(la[..., 0])], 1)
    pi = torch.softmax(torch.logsumexp(la[..., 1:].view(N, T, 3, E), -1), -1)       # regime given existence
    pi = torch.cat([S0["pi"][:, None], pi], 1)
    # ---- 5. outputs
    mix_mu = torch.cat([torch.stack([mS0, S0["mu"][:, 1, :2], S0["mu"][:, 2, :2]], 1)[:, None],
                        torch.stack([mS, mM[:, 0, :, :2], mM[:, 1, :, :2]], 2)], 1)               # [N,K,3,2]
    cov = torch.cat([torch.stack([PS0, S0["P"][:, 1, :2, :2], S0["P"][:, 2, :2, :2]], 1)[:, None],
                     torch.stack([PS, PM[:, 0, :, :2, :2], PM[:, 1, :, :2, :2]], 2)], 1)
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    if M.calib:
        cal = M.f_cal(torch.cat([tau[..., None] / 5.0, oh[:, None].expand(N, K, 3), det.float()[..., None]], -1)).clamp(-3, 3)
        cov = cov * torch.exp(cal)[..., None, None]
    cov = cov + EPS * torch.eye(2)
    mm = (pi[..., None] * mix_mu).sum(2)
    dd = mix_mu - mm[:, :, None]
    CC = (pi[..., None, None] * (cov + dd[..., :, None] * dd[..., None, :])).sum(2)
    CC = 0.5 * (CC + CC.transpose(-1, -2)) + EPS * torch.eye(2)
    o = B["origin"][:, None]
    out = dict(mu=mm + o, cov=CC, r=r.clamp(M.r_floor, 1 - 1e-4), mix_pi=pi, mix_mu=mix_mu + o[:, :, None], mix_cov=cov)
    return roi_output(M, out, B)
