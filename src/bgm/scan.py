"""Parallel-in-time (associative scan) filtering for the v007 memory: every element depends only on inputs, so the
whole filter is a prefix product over time (O(log T) depth; the sequential loop gives the same numbers).

  prefix_scan(elems, combine)  inclusive scan over dim 1 of a tuple of tensors [N, T, ...]; combine(earlier, later)
  hmm_filter_scan(log_a0, log_M, log_e)   discrete chain (existence x regime): alpha_t ∝ (alpha_{t-1} M_t) * e_t
  kalman_filter_scan(m0, P0, F, Q, H, R, y, obs)   linear-Gaussian filter (Särkkä & García-Fernández 2021,
                                                    arXiv 1905.13002, Lemmas 7-8); obs [N,T] False = no update
Sequential references (hmm_filter_seq, kalman_filter_seq) are kept for the tests.
"""
import torch


def prefix_scan(elems, combine):
    """Hillis-Steele inclusive scan along dim 1: out_t = e_1 (x) e_2 (x) ... (x) e_t."""
    T = elems[0].shape[1]
    d = 1
    while d < T:
        earlier = tuple(e[:, :-d] for e in elems)
        later = tuple(e[:, d:] for e in elems)
        comb = combine(earlier, later)
        elems = tuple(torch.cat([e[:, :d], c], 1) for e, c in zip(elems, comb))
        d *= 2
    return elems


# ------------------------------------------------------------------ discrete chain (log-space)
def _logmatmul(A, B):
    return torch.logsumexp(A[..., :, :, None] + B[..., None, :, :], -2)


def hmm_filter_scan(log_a0, log_M, log_e):
    """log_a0 [N,K] prior before step 1; log_M [N,T,K,K] transition into step t; log_e [N,T,K] emission at t.
    Returns the normalised log filtering distribution [N,T,K]."""
    first = torch.logsumexp(log_a0[:, :, None] + log_M[:, 0], 1) + log_e[:, 0]          # [N,K]
    el = log_M + log_e[:, :, None, :]
    el = torch.cat([first[:, None, None, :].expand(-1, 1, el.shape[2], -1), el[:, 1:]], 1)
    (out,) = prefix_scan((el,), lambda a, b: (_logmatmul(a[0], b[0]),))
    row = out[:, :, 0]                                                                   # all rows are equal
    return row - torch.logsumexp(row, -1, keepdim=True)


def hmm_filter_seq(log_a0, log_M, log_e):
    a, out = log_a0, []
    for t in range(log_M.shape[1]):
        a = torch.logsumexp(a[:, :, None] + log_M[:, t], 1) + log_e[:, t]
        a = a - torch.logsumexp(a, -1, keepdim=True)
        out.append(a)
    return torch.stack(out, 1)


# ------------------------------------------------------------------ linear-Gaussian filter
def _kalman_elements(m0, P0, F, Q, H, R, y, obs):
    """Elements (A, b, C, eta, J) of arXiv 1905.13002, Lemma 7; F_t, Q_t map step t-1 to t (F[:, 0] maps the
    prior m0, P0 to step 1). Unobserved steps are pure predictions."""
    N, T, n, _ = F.shape
    I = torch.eye(n, dtype=F.dtype)
    Ht = H.transpose(-1, -2)
    o = obs[..., None, None].to(F.dtype)
    # k = 1: condition the prior on y_1
    m1 = (F[:, 0] @ m0[..., None])[..., 0]
    P1 = F[:, 0] @ P0 @ F[:, 0].transpose(-1, -2) + Q[:, 0]
    S1 = H[:, 0] @ P1 @ Ht[:, 0] + R[:, 0]
    K1 = P1 @ Ht[:, 0] @ torch.linalg.inv(S1) * o[:, 0]
    b1 = m1 + (K1 @ (y[:, 0] - (H[:, 0] @ m1[..., None])[..., 0])[..., None])[..., 0]
    C1 = P1 - K1 @ S1 @ K1.transpose(-1, -2)
    # k > 1
    Fp, Qp, Hk, Rk, yk, ok = F[:, 1:], Q[:, 1:], H[:, 1:], R[:, 1:], y[:, 1:], o[:, 1:]
    Si = torch.linalg.inv(Hk @ Qp @ Hk.transpose(-1, -2) + Rk) * ok
    K = Qp @ Hk.transpose(-1, -2) @ Si
    IKH = I - K @ Hk
    A = IKH @ Fp
    b = (K @ yk[..., None])[..., 0]
    C = IKH @ Qp
    HF = Hk @ Fp
    eta = (HF.transpose(-1, -2) @ Si @ yk[..., None])[..., 0]
    J = HF.transpose(-1, -2) @ Si @ HF
    z = torch.zeros
    A = torch.cat([z(N, 1, n, n, dtype=F.dtype), A], 1)
    b = torch.cat([b1[:, None], b], 1)
    C = torch.cat([C1[:, None], C], 1)
    eta = torch.cat([z(N, 1, n, dtype=F.dtype), eta], 1)
    J = torch.cat([z(N, 1, n, n, dtype=F.dtype), J], 1)
    return A, b, C, eta, J


def _kalman_combine(ei, ej):
    """(a_i (x) a_j), arXiv 1905.13002, Lemma 8."""
    Ai, bi, Ci, ei_, Ji = ei
    Aj, bj, Cj, ej_, Jj = ej
    I = torch.eye(Ai.shape[-1], dtype=Ai.dtype)
    W = Aj @ torch.linalg.inv(I + Ci @ Jj)
    V = Ai.transpose(-1, -2) @ torch.linalg.inv(I + Jj @ Ci)
    A = W @ Ai
    b = (W @ (bi + (Ci @ ej_[..., None])[..., 0])[..., None])[..., 0] + bj
    C = W @ Ci @ Aj.transpose(-1, -2) + Cj
    eta = (V @ (ej_ - (Jj @ bi[..., None])[..., 0])[..., None])[..., 0] + ei_
    J = V @ Jj @ Ai + Ji
    return A, b, C, eta, J


def kalman_filter_scan(m0, P0, F, Q, H, R, y, obs):
    """m0 [N,n], P0 [N,n,n]; F, Q [N,T,n,n]; H [N,T,p,n]; R [N,T,p,p]; y [N,T,p]; obs [N,T] bool.
    Returns filtered means [N,T,n] and covariances [N,T,n,n]."""
    A, b, C, eta, J = prefix_scan(_kalman_elements(m0, P0, F, Q, H, R, y, obs), _kalman_combine)
    return b, 0.5 * (C + C.transpose(-1, -2))


def kalman_filter_seq(m0, P0, F, Q, H, R, y, obs):
    m, P, ms, Ps = m0, P0, [], []
    for t in range(F.shape[1]):
        m = (F[:, t] @ m[..., None])[..., 0]
        P = F[:, t] @ P @ F[:, t].transpose(-1, -2) + Q[:, t]
        S = H[:, t] @ P @ H[:, t].transpose(-1, -2) + R[:, t]
        K = P @ H[:, t].transpose(-1, -2) @ torch.linalg.inv(S) * obs[:, t, None, None].to(F.dtype)
        m = m + (K @ (y[:, t] - (H[:, t] @ m[..., None])[..., 0])[..., None])[..., 0]
        P = P - K @ S @ K.transpose(-1, -2)
        ms.append(m); Ps.append(P)
    return torch.stack(ms, 1), torch.stack(Ps, 1)
