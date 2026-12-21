"""Compiled (numba) inference of a trained BeliefMem: the same recursion as BeliefMem.forward with the z-buffer
visibility, one fused loop per track instead of one PyTorch call per small tensor operation. Used for the
deployment cost; the outputs match the PyTorch model to float precision.

  run = FastBeliefMem(model)      # copies the weights once
  out = run(B)                    # same keys as model(B): mu [N,K,2], cov [N,K,2,2], r [N,K]
Only the full BeliefMem configuration (all regimes, context Pi, partial cues, calibration on or off).
"""
import math
import numpy as np
import numba as nb
import torch

from .models import zbuffer, ROI, N_RAYS, EPS
from .beliefmem import CAP_S, CAP_C, CAP_K

LOG2PI = math.log(2 * math.pi)
JIT = dict(cache=True, fastmath=True)


@nb.njit(inline="always", **JIT)
def _sig(x):
    return 1.0 / (1.0 + math.exp(-x))


@nb.njit(inline="always", **JIT)
def _softplus(x):
    return x if x > 20.0 else math.log1p(math.exp(x))


@nb.njit(**JIT)
def _mlp(x, W1, b1, W2, b2, out, hid):
    """Linear -> SiLU -> Linear, written into out (hid: scratch of size >= hidden width)."""
    H = W1.shape[0]
    for i in range(H):
        s = b1[i]
        for j in range(x.shape[0]):
            s += W1[i, j] * x[j]
        hid[i] = s * _sig(s)
    for i in range(W2.shape[0]):
        s = b2[i]
        for j in range(H):
            s += W2[i, j] * hid[j]
        out[i] = s


@nb.njit(**JIT)
def _gru(x, h, Wi, Wh, bi, bh, gi, gh):
    """GRUCell, h updated in place (gi, gh: scratch of size 3H)."""
    H = h.shape[0]
    for i in range(3 * H):
        s = bi[i]
        for j in range(x.shape[0]):
            s += Wi[i, j] * x[j]
        gi[i] = s
        s = bh[i]
        for j in range(H):
            s += Wh[i, j] * h[j]
        gh[i] = s
    for i in range(H):
        r = _sig(gi[i] + gh[i])
        z = _sig(gi[H + i] + gh[H + i])
        n = math.tanh(gi[2 * H + i] + r * gh[2 * H + i])
        h[i] = (1 - z) * n + z * h[i]


@nb.njit(**JIT)
def _inv4(A, out, L, Li):
    """inverse of a symmetric positive-definite 4x4 by Cholesky (L, Li: scratch); returns log det"""
    ld = 0.0
    for i in range(4):
        for j in range(4):
            L[i, j] = 0.0; Li[i, j] = 0.0
    for i in range(4):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = math.sqrt(max(s, 1e-12)); ld += 2 * math.log(L[i, i])
            else:
                L[i, j] = s / L[j, j]
    for i in range(4):
        Li[i, i] = 1.0 / L[i, i]
        for j in range(i):
            s = 0.0
            for k in range(j, i):
                s -= L[i, k] * Li[k, j]
            Li[i, j] = s / L[i, i]
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(max(i, j), 4):
                s += Li[k, i] * Li[k, j]
            out[i, j] = s
    return ld


@nb.njit(**JIT)
def _kf4(m, P, zf, Rd, S, Si, K, T, L, Li):
    """Kalman update with H = I (Joseph form), m [4] and P [4,4] in place; returns the log-likelihood."""
    for a in range(4):
        for b in range(4):
            S[a, b] = P[a, b]
        S[a, a] += Rd[a]
    ld = _inv4(S, Si, L, Li)
    for a in range(4):
        for b in range(4):
            s = 0.0
            for c in range(4):
                s += P[a, c] * Si[c, b]
            K[a, b] = s
    y0 = zf[0] - m[0]; y1 = zf[1] - m[1]; y2 = zf[2] - m[2]; y3 = zf[3] - m[3]
    q = 0.0
    for a in range(4):
        ya = zf[a] - m[a]
        q += ya * (Si[a, 0] * y0 + Si[a, 1] * y1 + Si[a, 2] * y2 + Si[a, 3] * y3)
    for a in range(4):
        m[a] += K[a, 0] * y0 + K[a, 1] * y1 + K[a, 2] * y2 + K[a, 3] * y3
    for a in range(4):                                  # T = (I - K) P
        for b in range(4):
            s = P[a, b]
            for c in range(4):
                s -= K[a, c] * P[c, b]
            T[a, b] = s
    for a in range(4):                                  # P = T (I - K)^T + K R K^T
        for b in range(4):
            s = T[a, b]
            for c in range(4):
                s += -T[a, c] * K[b, c] + K[a, c] * Rd[c] * K[b, c]
            S[a, b] = s
    for a in range(4):
        for b in range(4):
            P[a, b] = 0.5 * (S[a, b] + S[b, a])
    return -0.5 * (q + ld + 4 * LOG2PI)


@nb.njit(**JIT)
def _collapse(pi, mu, P, scale, add, out_m, out_C):
    """moment matching of the 2-D regime mixture; covariances scaled by scale[j], add on the diagonal"""
    out_m[0] = 0.0; out_m[1] = 0.0
    for j in range(3):
        out_m[0] += pi[j] * mu[j, 0]; out_m[1] += pi[j] * mu[j, 1]
    c00 = 0.0; c01 = 0.0; c10 = 0.0; c11 = 0.0
    for j in range(3):
        d0 = mu[j, 0] - out_m[0]; d1 = mu[j, 1] - out_m[1]
        c00 += pi[j] * (P[j, 0, 0] * scale[j] + add + d0 * d0)
        c01 += pi[j] * (P[j, 0, 1] * scale[j] + d0 * d1)
        c10 += pi[j] * (P[j, 1, 0] * scale[j] + d1 * d0)
        c11 += pi[j] * (P[j, 1, 1] * scale[j] + add + d1 * d1)
    out_C[0, 0] = c00; out_C[1, 1] = c11
    out_C[0, 1] = 0.5 * (c01 + c10); out_C[1, 0] = out_C[0, 1]


@nb.njit(**JIT)
def _vis(qx, qy, rho, ex, ey, depth, slot, nbins, f, self_idx, out):
    dx = qx - ex; dy = qy - ey
    r = max(math.sqrt(dx * dx + dy * dy), 1e-3)
    phi = math.atan2(dy, dx); half = math.atan(rho / r)
    blocked = 0
    for k in range(N_RAYS):
        a = phi + half * (-1.0 + 2.0 * k / (N_RAYS - 1))
        b = int(math.floor((a + math.pi) * (nbins / (2 * math.pi)))) % nbins + f * nbins
        near = depth[b, 1] if slot[b, 0] == self_idx else depth[b, 0]
        if near < r:
            blocked += 1
    out[0] = r / ROI; out[1] = blocked / N_RAYS; out[2] = 1.0 if r <= ROI else 0.0


@nb.njit(**JIT)
def zbuffer_nb(ego, occ, ov, nbins):
    """models.zbuffer in one pass per occluder over the bins it covers: (depth [T*nb,2], slot [T*nb,2])"""
    T, M = ov.shape
    depth = np.full((T * nbins, 2), np.inf); slot = np.zeros((T * nbins, 2), np.int64)
    w = 2 * math.pi / nbins
    for t in range(T):
        for m in range(M):
            if not ov[t, m]:
                continue
            dx = occ[t, m, 0] - ego[t, 0]; dy = occ[t, m, 1] - ego[t, 1]
            orr = max(math.sqrt(dx * dx + dy * dy), 1e-3)
            th = math.atan2(dy, dx); al = math.asin(min(occ[t, m, 2] / orr, 1.0)); far = orr + occ[t, m, 2]
            b0 = int(math.floor((th - al + math.pi) / w - 0.5)) - 1
            b1 = int(math.ceil((th + al + math.pi) / w - 0.5)) + 1
            if b1 - b0 >= nbins:
                b0 = 0; b1 = nbins - 1
            for bb in range(b0, b1 + 1):
                b = bb % nbins
                df = ((b + 0.5) * w - math.pi - th + math.pi) % (2 * math.pi) - math.pi
                if abs(df) < al:
                    i = t * nbins + b
                    if far < depth[i, 0]:
                        depth[i, 1] = depth[i, 0]; slot[i, 1] = slot[i, 0]; depth[i, 0] = far; slot[i, 0] = m
                    elif far < depth[i, 1]:
                        depth[i, 1] = far; slot[i, 1] = m
    return depth, slot


@nb.njit(**JIT)
def _softmax3(x, out):
    mx = max(x[0], max(x[1], x[2]))
    e0 = math.exp(x[0] - mx); e1 = math.exp(x[1] - mx); e2 = math.exp(x[2] - mx); s = e0 + e1 + e2
    out[0] = e0 / s; out[1] = e1 / s; out[2] = e2 / s


@nb.njit(**JIT)
def _run(dt, det, z, vz, score, frame, selfi, zrad, rad, cls, origin, ego, depth, slot, nbins,
         pi_bias, fpi, fpi0, q_c, fq, rp_c, rv_c, fr, sv_c, ps_c, fps, pd_c, fpd, fcal, use_cal,
         gWi, gWh, gbi, gbh, capc, capk, cap_s, eps, mu_out, cov_out, r_out):
    N, K = det.shape
    hid = gWh.shape[1]
    sp = math.sqrt(3.0)
    wsp = np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6])
    one3 = np.ones(3)
    # per-track state and scratch, allocated once
    oh = np.zeros(3); mu = np.zeros((3, 4)); P = np.zeros((3, 4, 4)); pi = np.zeros(3)
    mu0 = np.zeros((3, 4)); P0 = np.zeros((3, 4, 4)); Pi = np.zeros((3, 3)); cj = np.zeros(3)
    h = np.zeros(hid); vis = np.zeros(3); vis_m = np.zeros(3)
    hb = np.zeros(64); hb2 = np.zeros(64); gi = np.zeros(3 * hid); gh = np.zeros(3 * hid)
    o1 = np.zeros(1); o2 = np.zeros(2); o3 = np.zeros(3); o9 = np.zeros(9); lp = np.zeros(3)
    m2 = np.zeros(2); C2 = np.zeros((2, 2)); vis_s = np.zeros((5, 3)); pts = np.zeros((5, 2))
    xr = np.zeros(9); x0 = np.zeros(6); xp = np.zeros(hid + 7); xq = np.zeros(hid + 4)
    xh = np.zeros(hid + 6); xd = np.zeros(hid + 6); xg = np.zeros(16); xc = np.zeros(5)
    zf = np.zeros(4); Rd = np.zeros(4); cal = np.ones(3)
    S4 = np.zeros((4, 4)); Si4 = np.zeros((4, 4)); K4 = np.zeros((4, 4)); T4 = np.zeros((4, 4))
    L4 = np.zeros((4, 4)); Li4 = np.zeros((4, 4))
    for n in range(N):
        c = cls[n]
        oh[:] = 0.0; oh[c] = 1.0
        mu[:] = 0.0; P[:] = 0.0; h[:] = 0.0; vis[:] = 0.0; cal[:] = 1.0
        r = 1.0; tau = 0.0
        for k in range(K):
            first = k == 0
            d = det[n, k]; f = frame[n, k]
            zr = min(max(zrad[n, k] / max(rad[n], 0.1), 0.0), 3.0)
            if first:
                # ---- init_state
                spd0 = math.sqrt(vz[n, 0, 0] ** 2 + vz[n, 0, 1] ** 2)
                xr[0] = 0.0; xr[1] = 0.0; xr[2] = 0.0; xr[3] = score[n, 0]
                xr[4] = oh[0]; xr[5] = oh[1]; xr[6] = oh[2]; xr[7] = zr - 1.0; xr[8] = spd0 / 10
                _mlp(xr, fr[0], fr[1], fr[2], fr[3], o2, hb)
                rp = _softplus(rp_c[c] + o2[0]) + 0.03; rv = _softplus(rv_c[c] + o2[1]) + 0.03
                for j in range(3):
                    mu[j, 0] = z[n, 0, 0]; mu[j, 1] = z[n, 0, 1]
                    mu[j, 2] = 0.0 if j == 0 else vz[n, 0, 0]; mu[j, 3] = 0.0 if j == 0 else vz[n, 0, 1]
                    P[j, 0, 0] = rp * rp; P[j, 1, 1] = rp * rp
                    P[j, 2, 2] = 1e-4 if j == 0 else rv * rv; P[j, 3, 3] = P[j, 2, 2]
                x0[0] = math.log1p(spd0); x0[1] = score[n, 0]; x0[2] = oh[0]; x0[3] = oh[1]; x0[4] = oh[2]
                x0[5] = rad[n] / 3
                _mlp(x0, fpi0[0], fpi0[1], fpi0[2], fpi0[3], o3, hb)
                _softmax3(o3, pi)
            else:
                # ---- regime transition (context-dependent IMM)
                for i in range(hid):
                    xp[i] = h[i]
                xp[hid] = oh[0]; xp[hid + 1] = oh[1]; xp[hid + 2] = oh[2]; xp[hid + 3] = tau / 5
                xp[hid + 4] = vis[0]; xp[hid + 5] = vis[1]; xp[hid + 6] = vis[2]
                _mlp(xp, fpi[0], fpi[1], fpi[2], fpi[3], o9, hb)
                for i in range(3):
                    for j in range(3):
                        o3[j] = pi_bias[c, i, j] + o9[3 * i + j]
                    _softmax3(o3, lp)
                    for j in range(3):
                        Pi[i, j] = lp[j]
                for j in range(3):
                    s = 0.0
                    for i in range(3):
                        s += pi[i] * Pi[i, j]
                    cj[j] = max(s, 1e-9)
                for j in range(3):
                    for a in range(4):
                        s = 0.0
                        for i in range(3):
                            s += pi[i] * Pi[i, j] / cj[j] * mu[i, a]
                        mu0[j, a] = s
                    for a in range(4):
                        for b in range(4):
                            s = 0.0
                            for i in range(3):
                                s += pi[i] * Pi[i, j] / cj[j] * (P[i, a, b] + (mu[i, a] - mu0[j, a]) * (mu[i, b] - mu0[j, b]))
                            P0[j, a, b] = s
                mu0[0, 2] = 0.0; mu0[0, 3] = 0.0
                for a in range(4):
                    P0[0, 2, a] = 0.0; P0[0, 3, a] = 0.0; P0[0, a, 2] = 0.0; P0[0, a, 3] = 0.0
                P0[0, 2, 2] = 1e-4; P0[0, 3, 3] = 1e-4
                for i in range(hid):
                    xq[i] = h[i]
                xq[hid] = oh[0]; xq[hid + 1] = oh[1]; xq[hid + 2] = oh[2]
                xq[hid + 3] = math.sqrt(mu0[1, 2] ** 2 + mu0[1, 3] ** 2) / 10
                _mlp(xq, fq[0], fq[1], fq[2], fq[3], o3, hb)
                sS = cap_s * _sig(q_c[c, 0] + o3[0]) + 0.01
                sC = capc[c] * _sig(q_c[c, 1] + o3[1]) + 0.02
                sK = capk[c] * _sig(q_c[c, 2] + o3[2]) + 0.02
                t = dt[n, k]
                for a in range(4):
                    mu[0, a] = mu0[0, a]
                    for b in range(4):
                        P[0, a, b] = P0[0, a, b]
                P[0, 0, 0] += sS * sS * t; P[0, 1, 1] += sS * sS * t
                g0 = 0.5 * t * t
                for j in (1, 2):
                    q2 = sC * sC if j == 1 else sK * sK
                    mu[j, 0] = mu0[j, 0] + t * mu0[j, 2]; mu[j, 1] = mu0[j, 1] + t * mu0[j, 3]
                    mu[j, 2] = mu0[j, 2]; mu[j, 3] = mu0[j, 3]
                    for b in range(4):                                  # T = F P0
                        T4[0, b] = P0[j, 0, b] + t * P0[j, 2, b]; T4[1, b] = P0[j, 1, b] + t * P0[j, 3, b]
                        T4[2, b] = P0[j, 2, b]; T4[3, b] = P0[j, 3, b]
                    for a in range(4):                                  # P = T F^T + q G G^T
                        P[j, a, 0] = T4[a, 0] + t * T4[a, 2]; P[j, a, 1] = T4[a, 1] + t * T4[a, 3]
                        P[j, a, 2] = T4[a, 2]; P[j, a, 3] = T4[a, 3]
                    P[j, 0, 0] += q2 * g0 * g0; P[j, 1, 1] += q2 * g0 * g0
                    P[j, 0, 2] += q2 * g0 * t; P[j, 2, 0] += q2 * g0 * t
                    P[j, 1, 3] += q2 * g0 * t; P[j, 3, 1] += q2 * g0 * t
                    P[j, 2, 2] += q2 * t * t; P[j, 3, 3] += q2 * t * t
                for j in range(3):
                    for a in range(4):
                        for b in range(a + 1, 4):
                            s = 0.5 * (P[j, a, b] + P[j, b, a]); P[j, a, b] = s; P[j, b, a] = s
                for j in range(3):
                    pi[j] = cj[j]
                tau += t
            # ---- visibility at the sigma points of the collapsed belief (z-buffer)
            _collapse(pi, mu, P, one3, 0.0, m2, C2)
            cx = m2[0] + origin[n, 0]; cy = m2[1] + origin[n, 1]
            l00 = math.sqrt(C2[0, 0] + eps); l10 = C2[1, 0] / l00
            l11 = math.sqrt(max(C2[1, 1] + eps - l10 * l10, 0.0))
            pts[0, 0] = cx; pts[0, 1] = cy
            pts[1, 0] = cx + sp * l00; pts[1, 1] = cy + sp * l10
            pts[2, 0] = cx - sp * l00; pts[2, 1] = cy - sp * l10
            pts[3, 0] = cx; pts[3, 1] = cy + sp * l11
            pts[4, 0] = cx; pts[4, 1] = cy - sp * l11
            ex = ego[f, 0]; ey = ego[f, 1]
            for s_ in range(5):
                _vis(pts[s_, 0], pts[s_, 1], rad[n], ex, ey, depth, slot, nbins, f, selfi[n, k], vis_s[s_])
            vis_m[0] = vis_s[0, 0]; vis_m[1] = vis_s[0, 1]; vis_m[2] = vis_s[0, 2]
            if first:
                r_pred = r
            else:
                for i in range(hid):
                    xh[i] = h[i]
                xh[hid] = vis_m[0]; xh[hid + 1] = vis_m[1]; xh[hid + 2] = vis_m[2]
                xh[hid + 3] = oh[0]; xh[hid + 4] = oh[1]; xh[hid + 5] = oh[2]
                _mlp(xh, fps[0], fps[1], fps[2], fps[3], o1, hb)
                r_pred = _sig(ps_c[c] + o1[0]) * r
            W1, b1, W2, b2 = fpd
            for i in range(W1.shape[0]):                                # shared: bias + context + class
                s = b1[i]
                for j in range(hid):
                    s += W1[i, 3 + j] * h[j]
                hb2[i] = s + W1[i, 3 + hid + c]
            pd_bar = 0.0
            for s_ in range(5):
                o = b2[0]
                for i in range(W1.shape[0]):
                    u = hb2[i] + W1[i, 0] * vis_s[s_, 0] + W1[i, 1] * vis_s[s_, 1] + W1[i, 2] * vis_s[s_, 2]
                    o += W2[0, i] * u * _sig(u)
                pd_bar += wsp[s_] * _sig(o + pd_c[c])
            pd_bar = min(max(pd_bar, 0.0), 0.999)
            # ---- update
            vspeed = math.sqrt(vz[n, k, 0] ** 2 + vz[n, k, 1] ** 2)
            ratio = zr if d else 1.0
            innov0 = 0.0; innov1 = 0.0
            if d:
                innov0 = (z[n, k, 0] - mu[1, 0]) / 5.0; innov1 = (z[n, k, 1] - mu[1, 1]) / 5.0
            if d and not first:
                xr[0] = vis_m[0]; xr[1] = vis_m[1]; xr[2] = vis_m[2]; xr[3] = score[n, k]
                xr[4] = oh[0]; xr[5] = oh[1]; xr[6] = oh[2]; xr[7] = ratio - 1.0; xr[8] = vspeed / 10
                _mlp(xr, fr[0], fr[1], fr[2], fr[3], o2, hb)
                rp = _softplus(rp_c[c] + o2[0]) + 0.03; rv = _softplus(rv_c[c] + o2[1]) + 0.03
                rp2 = rp * rp; rv2 = rv * rv
                zf[0] = z[n, k, 0]; zf[1] = z[n, k, 1]; zf[2] = vz[n, k, 0]; zf[3] = vz[n, k, 1]
                Rd[0] = rp2; Rd[1] = rp2; Rd[2] = rv2; Rd[3] = rv2
                lp[1] = _kf4(mu[1], P[1], zf, Rd, S4, Si4, K4, T4, L4, Li4)
                lp[2] = _kf4(mu[2], P[2], zf, Rd, S4, Si4, K4, T4, L4, Li4)
                # standing regime: position measurement (2x2), velocity evidence vz ~ N(0, s_vS^2 + R_v)
                ya = z[n, k, 0] - mu[0, 0]; yb = z[n, k, 1] - mu[0, 1]
                a_ = P[0, 0, 0] + rp2; b_ = P[0, 0, 1]; e_ = P[0, 1, 1] + rp2
                det2 = a_ * e_ - b_ * b_
                i00 = e_ / det2; i01 = -b_ / det2; i11 = a_ / det2
                for a in range(4):                                      # K = P[:, :2] Sinv
                    K4[a, 0] = P[0, a, 0] * i00 + P[0, a, 1] * i01
                    K4[a, 1] = P[0, a, 0] * i01 + P[0, a, 1] * i11
                for a in range(4):
                    mu[0, a] += K4[a, 0] * ya + K4[a, 1] * yb
                for a in range(4):                                      # T = (I - K H) P
                    for b in range(4):
                        T4[a, b] = P[0, a, b] - K4[a, 0] * P[0, 0, b] - K4[a, 1] * P[0, 1, b]
                for a in range(4):                                      # P = T (I - K H)^T + r K K^T
                    for b in range(4):
                        S4[a, b] = (T4[a, b] - T4[a, 0] * K4[b, 0] - T4[a, 1] * K4[b, 1]
                                    + rp2 * (K4[a, 0] * K4[b, 0] + K4[a, 1] * K4[b, 1]))
                for a in range(4):
                    for b in range(4):
                        P[0, a, b] = 0.5 * (S4[a, b] + S4[b, a])
                sv2 = (_softplus(sv_c[c]) + 0.02) ** 2 + rv2
                lp[0] = (-0.5 * (ya * (i00 * ya + i01 * yb) + yb * (i01 * ya + i11 * yb) + math.log(det2)) - LOG2PI
                         - 0.5 * (vz[n, k, 0] ** 2 + vz[n, k, 1] ** 2) / sv2 - math.log(sv2) - LOG2PI)
                for j in range(3):
                    o3[j] = math.log(max(pi[j], 1e-9)) + lp[j]
                _softmax3(o3, pi)
            # ---- existence
            if d:
                r = 1.0; tau = 0.0
            else:
                r = r_pred * (1 - pd_bar) / max(1 - r_pred * pd_bar, 1e-6)
            # ---- context
            df = 1.0 if d else 0.0
            xg[0] = df; xg[1] = innov0; xg[2] = innov1; xg[3] = score[n, k] * df
            xg[4] = vis_m[0]; xg[5] = vis_m[1]; xg[6] = vis_m[2]; xg[7] = tau / 5.0
            xg[8] = oh[0]; xg[9] = oh[1]; xg[10] = oh[2]; xg[11] = vspeed / 10 * df; xg[12] = ratio * df
            xg[13] = pi[0]; xg[14] = pi[1]; xg[15] = pi[2]
            _gru(xg, h, gWi, gWh, gbi, gbh, gi, gh)
            vis[0] = vis_m[0]; vis[1] = vis_m[1]; vis[2] = vis_m[2]
            # ---- outputs
            if use_cal:
                xc[0] = tau / 5.0; xc[1] = oh[0]; xc[2] = oh[1]; xc[3] = oh[2]; xc[4] = df
                _mlp(xc, fcal[0], fcal[1], fcal[2], fcal[3], o3, hb)
                for j in range(3):
                    cal[j] = math.exp(min(max(o3[j], -3.0), 3.0))
            _collapse(pi, mu, P, cal, eps, m2, C2)
            mu_out[n, k, 0] = m2[0] + origin[n, 0]; mu_out[n, k, 1] = m2[1] + origin[n, 1]
            cov_out[n, k, 0, 0] = C2[0, 0] + eps; cov_out[n, k, 0, 1] = C2[0, 1]
            cov_out[n, k, 1, 0] = C2[1, 0]; cov_out[n, k, 1, 1] = C2[1, 1] + eps
            r_out[n, k] = min(max(r, 1e-4), 1 - 1e-4)


def _w(m):
    return tuple(np.ascontiguousarray(t.detach().double().numpy()) for t in (m[0].weight, m[0].bias, m[2].weight, m[2].bias))


class FastBeliefMem:
    def __init__(self, model, nbins=3600):
        assert model.learned and model.ctx_pi and model.partial and not model.off, "full BeliefMem only"
        g = model.gru
        self.cal = bool(model.calib)
        zero = (np.zeros((1, 1)), np.zeros(1), np.zeros((3, 1)), np.zeros(3))
        npd = lambda t: np.ascontiguousarray(t.detach().double().numpy())
        self.w = (npd(model.pi_bias), _w(model.f_pi), _w(model.f_pi0), npd(model.q_c), _w(model.f_q),
                  npd(model.rp_c), npd(model.rv_c), _w(model.f_r), npd(model.sv_c), npd(model.ps_c), _w(model.f_ps),
                  npd(model.pd_c), _w(model.f_pd), _w(model.f_cal) if self.cal else zero, self.cal,
                  npd(g.weight_ih), npd(g.weight_hh), npd(g.bias_ih), npd(g.bias_hh),
                  CAP_C.double().numpy(), CAP_K.double().numpy(), float(CAP_S), float(EPS))
        self.nbins = nbins

    def __call__(self, B, zb=None):
        N, K = B["mask"].shape
        if zb is None:
            zb = zbuffer_nb(B["ego"].double().numpy(), B["occ"].double().numpy(), B["ov"].numpy(), self.nbins) + (self.nbins,)
        a = lambda t, dt=None: np.ascontiguousarray(t.detach().numpy().astype(dt) if dt else t.detach().numpy())
        zrad = B["zrad"] if "zrad" in B else B["rad"][:, None].expand(N, K)
        mu = np.zeros((N, K, 2)); cov = np.zeros((N, K, 2, 2)); r = np.zeros((N, K))
        f8 = np.float64
        _run(a(B["dt"], f8), a(B["det"]), a(B["z_loc"], f8), a(B["vz"], f8), a(B["score"], f8), a(B["frame"]),
             a(B["self"]), a(zrad, f8), a(B["rad"], f8), a(B["cls"]), a(B["origin"], f8), a(B["ego"], f8),
             np.ascontiguousarray(zb[0], f8) if isinstance(zb[0], np.ndarray) else a(zb[0], f8),
             np.ascontiguousarray(zb[1]) if isinstance(zb[1], np.ndarray) else a(zb[1]), zb[2], *self.w, mu, cov, r)
        return dict(mu=torch.from_numpy(mu).float(), cov=torch.from_numpy(cov).float(), r=torch.from_numpy(r).float())



# ====================================================================== v007 B4: scannable core, online
@nb.njit(**JIT)
def _kf2(m, P, ya, yb, rp2, K4, T4, S4):
    """position update of the standing regime (velocity held at 0), m [4] and P [4,4] in place; returns the
    position log-likelihood"""
    a_ = P[0, 0] + rp2; b_ = P[0, 1]; e_ = P[1, 1] + rp2
    det2 = a_ * e_ - b_ * b_
    i00 = e_ / det2; i01 = -b_ / det2; i11 = a_ / det2
    for a in range(4):
        K4[a, 0] = P[a, 0] * i00 + P[a, 1] * i01
        K4[a, 1] = P[a, 0] * i01 + P[a, 1] * i11
    for a in range(4):
        m[a] += K4[a, 0] * ya + K4[a, 1] * yb
    for a in range(4):
        for b in range(4):
            T4[a, b] = P[a, b] - K4[a, 0] * P[0, b] - K4[a, 1] * P[1, b]
    for a in range(4):
        for b in range(4):
            S4[a, b] = T4[a, b] - T4[a, 0] * K4[b, 0] - T4[a, 1] * K4[b, 1] + rp2 * (K4[a, 0] * K4[b, 0] + K4[a, 1] * K4[b, 1])
    for a in range(4):
        for b in range(4):
            P[a, b] = 0.5 * (S4[a, b] + S4[b, a])
    return -0.5 * (ya * (i00 * ya + i01 * yb) + yb * (i01 * ya + i11 * yb) + math.log(det2)) - LOG2PI


@nb.njit(**JIT)
def _run_sc(X, dt, det, z, vz, score, zrad, rad, cls, origin,
            enc_in_w, enc_in_b, conv_w, conv_b, enc_out_w, enc_out_b,
            pi_bias, fpi, fpi0, q_c, fq, rp_c, rv_c, fr, sv_c, ps_c, fps, n_ps, pd_c, fpd, fcal, use_cal,
            E, dt_c, fdt, psu_c, capc, capk, cap_s, eps, mu_out, cov_out, r_out):
    N, K = det.shape
    hid = enc_in_w.shape[0]; KW = conv_w.shape[1]; F = X.shape[2]
    oh = np.zeros(3); mu = np.zeros((3, 4)); P = np.zeros((3, 4, 4)); pi = np.zeros(3)
    q = np.zeros((3, 2)); qn = np.zeros((3, 2)); Pi = np.zeros((3, 3)); Dm = np.zeros((2, 2))
    ub = np.zeros((KW, hid)); h = np.zeros(hid); hp = np.zeros(hid); vis = np.zeros(3); vm = np.zeros(3)
    hb = np.zeros(64); o1 = np.zeros(3); o2 = np.zeros(2); o3 = np.zeros(3); o9 = np.zeros(9); lp = np.zeros(3)
    m2 = np.zeros(2); C2 = np.zeros((2, 2)); cal = np.ones(3)
    xr = np.zeros(9); x0 = np.zeros(6); xp = np.zeros(hid + 7); xq = np.zeros(hid + 4); xh = np.zeros(hid + 6)
    xd = np.zeros(hid + 6); xc = np.zeros(5); vv = np.zeros(hid)
    zf = np.zeros(4); Rd = np.zeros(4)
    S4 = np.zeros((4, 4)); Si4 = np.zeros((4, 4)); K4 = np.zeros((4, 4)); T4 = np.zeros((4, 4))
    L4 = np.zeros((4, 4)); Li4 = np.zeros((4, 4))
    for n in range(N):
        c = cls[n]
        oh[:] = 0.0; oh[c] = 1.0
        mu[:] = 0.0; P[:] = 0.0; ub[:] = 0.0; h[:] = 0.0; vis[:] = 0.0; cal[:] = 1.0; q[:] = 0.0
        r = 1.0; tau = 0.0
        for k in range(K):
            first = k == 0
            d = det[n, k]
            zr = min(max(zrad[n, k] / max(rad[n], 0.1), 0.0), 3.0)
            vm[0] = X[n, k, 6]; vm[1] = X[n, k, 7]; vm[2] = X[n, k, 8]
            for i in range(hid):
                hp[i] = h[i]                                            # context of the previous step
            if first:
                spd0 = math.sqrt(vz[n, 0, 0] ** 2 + vz[n, 0, 1] ** 2)
                xr[0] = 0.0; xr[1] = 0.0; xr[2] = 0.0; xr[3] = score[n, 0]
                xr[4] = oh[0]; xr[5] = oh[1]; xr[6] = oh[2]; xr[7] = zr - 1.0; xr[8] = spd0 / 10
                _mlp(xr, fr[0], fr[1], fr[2], fr[3], o2, hb)
                rp = _softplus(rp_c[c] + o2[0]) + 0.03; rv = _softplus(rv_c[c] + o2[1]) + 0.03
                for j in range(3):
                    mu[j, 0] = z[n, 0, 0]; mu[j, 1] = z[n, 0, 1]
                    mu[j, 2] = 0.0 if j == 0 else vz[n, 0, 0]; mu[j, 3] = 0.0 if j == 0 else vz[n, 0, 1]
                    P[j, 0, 0] = rp * rp; P[j, 1, 1] = rp * rp
                    P[j, 2, 2] = 1e-4 if j == 0 else rv * rv; P[j, 3, 3] = P[j, 2, 2]
                x0[0] = math.log1p(spd0); x0[1] = score[n, 0]; x0[2] = oh[0]; x0[3] = oh[1]; x0[4] = oh[2]
                x0[5] = rad[n] / 3
                _mlp(x0, fpi0[0], fpi0[1], fpi0[2], fpi0[3], o3, hb)
                _softmax3(o3, pi)
                for j in range(3):
                    q[j, 0] = pi[j]
                r_pred = r
            else:
                # ---- regime x detectability transition (no mixing: the regime filters stay separate)
                for i in range(hid):
                    xp[i] = hp[i]
                xp[hid] = oh[0]; xp[hid + 1] = oh[1]; xp[hid + 2] = oh[2]; xp[hid + 3] = tau / 5
                xp[hid + 4] = vis[0]; xp[hid + 5] = vis[1]; xp[hid + 6] = vis[2]
                _mlp(xp, fpi[0], fpi[1], fpi[2], fpi[3], o9, hb)
                for i in range(3):
                    for j in range(3):
                        o3[j] = pi_bias[c, i, j] + o9[3 * i + j]
                    _softmax3(o3, lp)
                    for j in range(3):
                        Pi[i, j] = lp[j]
                Dm[0, 0] = 1.0
                if E == 2:
                    _mlp(xp, fdt[0], fdt[1], fdt[2], fdt[3], o2, hb)
                    a0 = _sig(dt_c[c, 0] + o2[0]); a1 = _sig(dt_c[c, 1] + o2[1])
                    Dm[0, 0] = 1 - a0; Dm[0, 1] = a0; Dm[1, 0] = a1; Dm[1, 1] = 1 - a1
                for j in range(3):
                    for f_ in range(E):
                        s = 0.0
                        for i in range(3):
                            for e in range(E):
                                s += q[i, e] * Pi[i, j] * Dm[e, f_]
                        qn[j, f_] = s
                # ---- regime-wise motion; process noise from the last detected speed (input)
                for i in range(hid):
                    xq[i] = hp[i]
                xq[hid] = oh[0]; xq[hid + 1] = oh[1]; xq[hid + 2] = oh[2]; xq[hid + 3] = X[n, k, 4]
                _mlp(xq, fq[0], fq[1], fq[2], fq[3], o3, hb)
                sS = cap_s * _sig(q_c[c, 0] + o3[0]) + 0.01
                sC = capc[c] * _sig(q_c[c, 1] + o3[1]) + 0.02
                sK = capk[c] * _sig(q_c[c, 2] + o3[2]) + 0.02
                t = dt[n, k]
                P[0, 0, 0] += sS * sS * t; P[0, 1, 1] += sS * sS * t
                g0 = 0.5 * t * t
                for j in (1, 2):
                    q2 = sC * sC if j == 1 else sK * sK
                    mu[j, 0] += t * mu[j, 2]; mu[j, 1] += t * mu[j, 3]
                    for b in range(4):
                        T4[0, b] = P[j, 0, b] + t * P[j, 2, b]; T4[1, b] = P[j, 1, b] + t * P[j, 3, b]
                        T4[2, b] = P[j, 2, b]; T4[3, b] = P[j, 3, b]
                    for a in range(4):
                        P[j, a, 0] = T4[a, 0] + t * T4[a, 2]; P[j, a, 1] = T4[a, 1] + t * T4[a, 3]
                        P[j, a, 2] = T4[a, 2]; P[j, a, 3] = T4[a, 3]
                    P[j, 0, 0] += q2 * g0 * g0; P[j, 1, 1] += q2 * g0 * g0
                    P[j, 0, 2] += q2 * g0 * t; P[j, 2, 0] += q2 * g0 * t
                    P[j, 1, 3] += q2 * g0 * t; P[j, 3, 1] += q2 * g0 * t
                    P[j, 2, 2] += q2 * t * t; P[j, 3, 3] += q2 * t * t
                tau += t
                # ---- survival per (regime, detectability)
                for i in range(hid):
                    xh[i] = hp[i]
                xh[hid] = vm[0]; xh[hid + 1] = vm[1]; xh[hid + 2] = vm[2]
                xh[hid + 3] = oh[0]; xh[hid + 4] = oh[1]; xh[hid + 5] = oh[2]
                _mlp(xh, fps[0], fps[1], fps[2], fps[3], o1, hb)
                sur = 0.0
                for j in range(3):
                    lg = ps_c[c] + o1[j if n_ps == 3 else 0]
                    for f_ in range(E):
                        qn[j, f_] *= _sig(lg + (psu_c[c] if f_ == 1 else 0.0))
                        sur += qn[j, f_]
                sur = max(sur, 1e-9)
                r_pred = sur * r
                for j in range(3):
                    for f_ in range(E):
                        q[j, f_] = qn[j, f_] / sur
            # ---- detection probability (visibility from the inputs)
            for i in range(hid):
                xd[3 + i] = hp[i]
            xd[0] = vm[0]; xd[1] = vm[1]; xd[2] = vm[2]
            xd[3 + hid] = oh[0]; xd[4 + hid] = oh[1]; xd[5 + hid] = oh[2]
            _mlp(xd, fpd[0], fpd[1], fpd[2], fpd[3], o1, hb)
            pd = min(max(_sig(o1[0] + pd_c[c]), 0.0), 0.999)
            # ---- update
            vspeed = math.sqrt(vz[n, k, 0] ** 2 + vz[n, k, 1] ** 2)
            ratio = zr if d else 1.0
            if d and not first:
                xr[0] = vm[0]; xr[1] = vm[1]; xr[2] = vm[2]; xr[3] = score[n, k]
                xr[4] = oh[0]; xr[5] = oh[1]; xr[6] = oh[2]; xr[7] = ratio - 1.0; xr[8] = vspeed / 10
                _mlp(xr, fr[0], fr[1], fr[2], fr[3], o2, hb)
                rp = _softplus(rp_c[c] + o2[0]) + 0.03; rv = _softplus(rv_c[c] + o2[1]) + 0.03
                rp2 = rp * rp; rv2 = rv * rv
                zf[0] = z[n, k, 0]; zf[1] = z[n, k, 1]; zf[2] = vz[n, k, 0]; zf[3] = vz[n, k, 1]
                Rd[0] = rp2; Rd[1] = rp2; Rd[2] = rv2; Rd[3] = rv2
                lp[1] = _kf4(mu[1], P[1], zf, Rd, S4, Si4, K4, T4, L4, Li4)
                lp[2] = _kf4(mu[2], P[2], zf, Rd, S4, Si4, K4, T4, L4, Li4)
                lp[0] = _kf2(mu[0], P[0], z[n, k, 0] - mu[0, 0], z[n, k, 1] - mu[0, 1], rp2, K4, T4, S4)
                sv2 = (_softplus(sv_c[c]) + 0.02) ** 2 + rv2
                lp[0] += -0.5 * (vz[n, k, 0] ** 2 + vz[n, k, 1] ** 2) / sv2 - math.log(sv2) - LOG2PI
                for j in range(3):
                    o3[j] = math.log(max(q[j, 0], 1e-12)) + lp[j]
                _softmax3(o3, lp)
                for j in range(3):
                    q[j, 0] = lp[j]
                    if E == 2:
                        q[j, 1] = 0.0
            if d:
                r = 1.0; tau = 0.0
            else:
                pm = 0.0
                for j in range(3):
                    q[j, 0] *= 1 - pd
                    for f_ in range(E):
                        pm += q[j, f_]
                pm = max(pm, 1e-9)
                r = r_pred * pm / max(1 - r_pred * (1 - pm), 1e-6)
                for j in range(3):
                    for f_ in range(E):
                        q[j, f_] /= pm
            for j in range(3):
                pi[j] = q[j, 0] + (q[j, 1] if E == 2 else 0.0)
            # ---- context of this step: causal depthwise convolution over the inputs (ring buffer)
            for i in range(KW - 1):
                for a in range(hid):
                    ub[i, a] = ub[i + 1, a]
            for a in range(hid):
                s = enc_in_b[a]
                for j in range(F):
                    s += enc_in_w[a, j] * X[n, k, j]
                ub[KW - 1, a] = s * _sig(s)
            for a in range(hid):
                s = conv_b[a]
                for i in range(KW):
                    s += conv_w[a, i] * ub[i, a]
                vv[a] = s * _sig(s)
            for a in range(hid):
                s = enc_out_b[a]
                for j in range(hid):
                    s += enc_out_w[a, j] * vv[j]
                h[a] = math.tanh(s)
            vis[0] = vm[0]; vis[1] = vm[1]; vis[2] = vm[2]
            # ---- outputs
            df = 1.0 if d else 0.0
            if use_cal:
                xc[0] = tau / 5.0; xc[1] = oh[0]; xc[2] = oh[1]; xc[3] = oh[2]; xc[4] = df
                _mlp(xc, fcal[0], fcal[1], fcal[2], fcal[3], o3, hb)
                for j in range(3):
                    cal[j] = math.exp(min(max(o3[j], -3.0), 3.0))
            _collapse(pi, mu, P, cal, eps, m2, C2)
            mu_out[n, k, 0] = m2[0] + origin[n, 0]; mu_out[n, k, 1] = m2[1] + origin[n, 1]
            cov_out[n, k, 0, 0] = C2[0, 0] + eps; cov_out[n, k, 0, 1] = C2[0, 1]
            cov_out[n, k, 1, 0] = C2[1, 0]; cov_out[n, k, 1, 1] = C2[1, 1] + eps
            r_out[n, k] = min(max(r, 1e-4), 1 - 1e-4)


class FastSC:
    """Online (O(1) per step) compiled inference of BeliefMem-SC / -SCE / -SCED; inputs as for model(B)."""
    def __init__(self, model):
        M = model
        assert not M.mix and M.q_src == "input" and M.vis_src == "input" and M.ctx == "conv" and not M.off
        npd = lambda t: np.ascontiguousarray(t.detach().double().numpy())
        zero = (np.zeros((1, 1)), np.zeros(1), np.zeros((2, 1)), np.zeros(2))
        E = 2 if M.detect else 1
        self.w = (npd(M.enc_in.weight), npd(M.enc_in.bias), npd(M.enc_conv.weight[:, 0]), npd(M.enc_conv.bias),
                  npd(M.enc_out.weight), npd(M.enc_out.bias),
                  npd(M.pi_bias), _w(M.f_pi), _w(M.f_pi0), npd(M.q_c), _w(M.f_q), npd(M.rp_c), npd(M.rv_c), _w(M.f_r),
                  npd(M.sv_c), npd(M.ps_c), _w(M.f_ps), M.f_ps[2].out_features, npd(M.pd_c), _w(M.f_pd),
                  _w(M.f_cal) if M.calib else zero, bool(M.calib), E,
                  npd(M.dt_c) if M.detect else np.zeros((3, 2)), _w(M.f_dt) if M.detect else zero,
                  npd(M.psu_c) if M.detect else np.zeros(3),
                  CAP_C.double().numpy(), CAP_K.double().numpy(), float(CAP_S), float(EPS))

    def __call__(self, B):
        N, K = B["mask"].shape
        a = lambda t: np.ascontiguousarray(t.detach().numpy().astype(np.float64))
        zrad = B["zrad"] if "zrad" in B else B["rad"][:, None].expand(N, K)
        mu = np.zeros((N, K, 2)); cov = np.zeros((N, K, 2, 2)); r = np.zeros((N, K))
        _run_sc(a(B["X"]), a(B["dt"]), np.ascontiguousarray(B["det"].numpy()), a(B["z_loc"]), a(B["vz"]), a(B["score"]),
                a(zrad), a(B["rad"]), np.ascontiguousarray(B["cls"].numpy()), a(B["origin"]), *self.w, mu, cov, r)
        return dict(mu=torch.from_numpy(mu).float(), cov=torch.from_numpy(cov).float(), r=torch.from_numpy(r).float())


# ---------------------------------------------------------------------- GRU baseline, online, same treatment
@nb.njit(**JIT)
def _run_gru(X, anchor, Wx, bx, Wi0, Wh0, bi0, bh0, Wi1, Wh1, bi1, bh1, Wo, bo, eps, mu_out, cov_out, r_out):
    N, K, F = X.shape
    d = Wx.shape[0]
    x = np.zeros(d); h0 = np.zeros(d); h1 = np.zeros(d); gi = np.zeros(3 * d); gh = np.zeros(3 * d); o = np.zeros(6)
    for n in range(N):
        h0[:] = 0.0; h1[:] = 0.0
        for k in range(K):
            for a in range(d):
                s = bx[a]
                for j in range(F):
                    s += Wx[a, j] * X[n, k, j]
                x[a] = s * _sig(s)
            _gru(x, h0, Wi0, Wh0, bi0, bh0, gi, gh)
            _gru(h0, h1, Wi1, Wh1, bi1, bh1, gi, gh)
            for a in range(6):
                s = bo[a]
                for j in range(d):
                    s += Wo[a, j] * h1[j]
                o[a] = s
            mu_out[n, k, 0] = anchor[n, k, 0] + 5.0 * o[0]; mu_out[n, k, 1] = anchor[n, k, 1] + 5.0 * o[1]
            l11 = _softplus(o[2]) + 0.05; l22 = _softplus(o[3]) + 0.05; l21 = o[4]
            cov_out[n, k, 0, 0] = l11 * l11 + eps; cov_out[n, k, 0, 1] = l11 * l21
            cov_out[n, k, 1, 0] = l11 * l21; cov_out[n, k, 1, 1] = l21 * l21 + l22 * l22 + eps
            r_out[n, k] = min(max(_sig(o[5]), 1e-4), 1 - 1e-4)


class FastGRU:
    """Online compiled inference of the GRU baseline (2-layer GRU + head), for a like-for-like cost comparison."""
    def __init__(self, model):
        npd = lambda t: np.ascontiguousarray(t.detach().double().numpy())
        g = model.rnn
        self.w = (npd(model.inp.weight), npd(model.inp.bias),
                  npd(g.weight_ih_l0), npd(g.weight_hh_l0), npd(g.bias_ih_l0), npd(g.bias_hh_l0),
                  npd(g.weight_ih_l1), npd(g.weight_hh_l1), npd(g.bias_ih_l1), npd(g.bias_hh_l1),
                  npd(model.head.o.weight), npd(model.head.o.bias), float(EPS))

    def __call__(self, B):
        N, K = B["mask"].shape
        a = lambda t: np.ascontiguousarray(t.detach().numpy().astype(np.float64))
        mu = np.zeros((N, K, 2)); cov = np.zeros((N, K, 2, 2)); r = np.zeros((N, K))
        _run_gru(a(B["X"]), a(B["anchor"]), *self.w, mu, cov, r)
        return dict(mu=torch.from_numpy(mu).float(), cov=torch.from_numpy(cov).float(), r=torch.from_numpy(r).float())
