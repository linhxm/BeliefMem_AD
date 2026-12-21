"""v007 B1: the associative-scan filters equal their sequential recursions. Run: python tests/test_scan.py"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from bgm.scan import hmm_filter_scan, hmm_filter_seq, kalman_filter_scan, kalman_filter_seq


def _cv(dt, q):
    """constant-velocity F, Q for [x, y, vx, vy]; dt [N,T], q [N,T] (acceleration std)"""
    N, T = dt.shape
    F = torch.eye(4, dtype=dt.dtype).expand(N, T, 4, 4).clone()
    F[..., 0, 2] = dt; F[..., 1, 3] = dt
    G = torch.zeros(N, T, 4, 2, dtype=dt.dtype)
    G[..., 0, 0] = G[..., 1, 1] = 0.5 * dt ** 2; G[..., 2, 0] = G[..., 3, 1] = dt
    return F, (q ** 2)[..., None, None] * G @ G.transpose(-1, -2)


def _kalman_case(dtype, N=64, T=41, seed=0, full_obs=False):
    g = torch.Generator().manual_seed(seed)
    dt = 0.3 + 0.4 * torch.rand(N, T, generator=g, dtype=dtype)        # irregular frame gaps
    F, Q = _cv(dt, 0.2 + 3 * torch.rand(N, T, generator=g, dtype=dtype))
    p = 4 if full_obs else 2
    H = torch.eye(4, dtype=dtype)[:p].expand(N, T, p, 4)
    L = 0.1 * torch.randn(N, T, p, p, generator=g, dtype=dtype)
    R = L @ L.transpose(-1, -2) + 0.05 * torch.eye(p, dtype=dtype)       # input-dependent measurement noise
    y = 10 * torch.randn(N, T, p, generator=g, dtype=dtype)
    obs = torch.rand(N, T, generator=g) < 0.6
    obs[:, 10:25] = False                                                # a long occlusion for every track
    m0 = torch.randn(N, 4, generator=g, dtype=dtype)
    P0 = torch.diag_embed(0.5 + torch.rand(N, 4, generator=g, dtype=dtype))
    return m0, P0, F, Q, H, R, y, obs


def test_kalman_scan_float64():
    for full in (False, True):
        args = _kalman_case(torch.float64, full_obs=full)
        ms, Ps = kalman_filter_scan(*args)
        mq, Pq = kalman_filter_seq(*args)
        em, eP = (ms - mq).abs().max().item(), (Ps - Pq).abs().max().item()
        assert em < 1e-9 and eP < 1e-9, (full, em, eP)


def test_kalman_scan_float32():
    args = _kalman_case(torch.float32)
    ms, Ps = kalman_filter_scan(*args)
    mq, Pq = kalman_filter_seq(*[a.double() if a.is_floating_point() else a for a in args])
    rel_m = ((ms.double() - mq).abs().max() / mq.abs().max()).item()
    rel_P = ((Ps.double() - Pq).abs().max() / Pq.abs().max()).item()
    assert rel_m < 1e-4 and rel_P < 1e-4, (rel_m, rel_P)


def test_hmm_scan():
    g = torch.Generator().manual_seed(1)
    N, T, K = 32, 41, 4                                                  # {absent, standing, cruising, manoeuvring}
    log_M = torch.log_softmax(torch.randn(N, T, K, K, generator=g, dtype=torch.float64) * 2, -1)
    log_M[..., 0, :] = math.log(1e-12); log_M[..., 0, 0] = 0.0          # absent stays absent (no re-birth)
    log_e = torch.randn(N, T, K, generator=g, dtype=torch.float64) * 3
    log_a0 = torch.log_softmax(torch.randn(N, K, generator=g, dtype=torch.float64), -1)
    a, b = hmm_filter_scan(log_a0, log_M, log_e), hmm_filter_seq(log_a0, log_M, log_e)
    assert (a.exp() - b.exp()).abs().max().item() < 1e-9


def test_bernoulli_is_two_state_chain():
    """Bernoulli predict + missed-detection update r' = r-(1-P_D)/(1 - r- P_D), r- = P_S r, as a 2-state scan."""
    g = torch.Generator().manual_seed(2)
    N, T = 16, 30
    ps = 0.8 + 0.2 * torch.rand(N, T, generator=g, dtype=torch.float64)
    pd = torch.rand(N, T, generator=g, dtype=torch.float64)
    log_M = torch.zeros(N, T, 2, 2, dtype=torch.float64)
    log_M[..., 0, 0] = 0.0; log_M[..., 0, 1] = math.log(1e-300)         # state 0 = absent, 1 = present
    log_M[..., 1, 0] = torch.log1p(-ps); log_M[..., 1, 1] = torch.log(ps)
    log_e = torch.stack([torch.zeros_like(pd), torch.log1p(-pd)], -1)   # every step is a miss
    r_scan = hmm_filter_scan(torch.log(torch.tensor([[1e-300, 1.0]], dtype=torch.float64)).expand(N, 2),
                             log_M, log_e)[..., 1].exp()
    r, rs = torch.ones(N, dtype=torch.float64), []
    for t in range(T):
        rm = ps[:, t] * r
        r = rm * (1 - pd[:, t]) / (1 - rm * pd[:, t])
        rs.append(r)
    assert (r_scan - torch.stack(rs, 1)).abs().max().item() < 1e-12


def _random_track_batch(N=24, K=30, seed=3):
    """tracks with random detections / gaps, inputs X and visibility as the data pipeline lays them out"""
    g = torch.Generator().manual_seed(seed)
    det = torch.rand(N, K, generator=g) < 0.6
    det[:, 0] = True; det[:, 12:22] = False                              # a long occlusion
    dt = 0.4 + 0.2 * torch.rand(N, K, generator=g); dt[:, 0] = 0.1
    tau = torch.zeros(N, K); acc = torch.zeros(N)
    for k in range(K):
        acc = torch.where(det[:, k], torch.zeros(N), acc + (dt[:, k] if k else 0.0)); tau[:, k] = acc
    v = 6 * torch.randn(N, 1, 2, generator=g) * (torch.rand(N, 1, 1, generator=g) < 0.6)
    z = torch.cumsum(dt[..., None] * v, 1) + 0.3 * torch.randn(N, K, 2, generator=g)
    X = torch.rand(N, K, 14, generator=g)
    X[..., 4] = v[:, 0].norm(dim=-1)[:, None] / 10
    return dict(mask=torch.ones(N, K, dtype=torch.bool), det=det, z_loc=z - z[:, :1], origin=100 + z[:, 0],
                vz=v.expand(N, K, 2) + 0.3 * torch.randn(N, K, 2, generator=g), score=0.3 + 0.7 * torch.rand(N, K, generator=g),
                cls=torch.randint(0, 3, (N,), generator=g), rad=1 + torch.rand(N, generator=g),
                zrad=1 + torch.rand(N, K, generator=g), X=X, dt=dt, tau=tau, frame=torch.arange(K).expand(N, K),
                ego=torch.zeros(K, 2), occ=torch.zeros(K, 1, 3), ov=torch.zeros(K, 1, dtype=torch.bool),
                self=torch.zeros(N, K, dtype=torch.long))


def test_scanmem_matches_sequential():
    """B4: the parallel-in-time BeliefMem-SC / -SCE / -SCED equal their sequential recursion: outputs in float32,
    gradients in float64 (several are analytically 0, e.g. d regime weights / d P_D, so float32 noise dominates)."""
    from bgm.models import build
    from bgm.scanmem import scan_forward
    B = _random_track_batch()
    B["ego"] = B["origin"].mean(0) + 30 * torch.randn(B["mask"].shape[1], 2, generator=torch.Generator().manual_seed(4))
    for name in ("BeliefMem-SC", "BeliefMem-SCE", "BeliefMem-SCED", "BeliefMem-SCEDR", "BeliefMem-SCRX", "BeliefMem-SCRXA"):
        torch.manual_seed(1); m = build(name)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.3 * torch.randn_like(p))                        # every branch active
        a, b = m(B), scan_forward(m, B)
        for k in ("mu", "cov", "r", "mix_pi", "mix_mu", "mix_cov"):
            err = ((a[k] - b[k]).abs().max() / (a[k].abs().max() + 1)).item()
            assert err < 1e-4, (name, k, err)
        torch.set_default_dtype(torch.float64)
        try:
            m64 = m.double(); B64 = {k: v.double() if v.is_floating_point() else v for k, v in B.items()}
            a, b = m64(B64), scan_forward(m64, B64)
            ga = torch.autograd.grad(a["mu"].sum() + a["cov"].sum() + a["r"].sum(), list(m64.parameters()), allow_unused=True)
            gb = torch.autograd.grad(b["mu"].sum() + b["cov"].sum() + b["r"].sum(), list(m64.parameters()), allow_unused=True)
            for x, y in zip(ga, gb):
                if x is not None:
                    assert ((x - y).abs().max() / (x.abs().max() + 1e-6)).item() < 1e-5, name
        finally:
            torch.set_default_dtype(torch.float32)

if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
