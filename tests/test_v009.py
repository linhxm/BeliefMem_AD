"""Checks of the v009 changes: noise axes, regime-wise negative information. Run: python tests/test_v009.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from bgm.beliefmem import BeliefMem
from bgm.models import _rot, build
from test_core import _toy_batch


def test_rot_columns():
    u = torch.tensor([[0.6, 0.8]])
    assert torch.allclose(_rot(u)[0], torch.tensor([[0.6, -0.8], [0.8, 0.6]]))   # columns (u, u_perp)


def test_miss_update():
    """A miss with P_D = 1 in the half-plane x > 0: the moving regimes shift to x < 0 and shrink along x only, the standing
    regime keeps its Gaussian, a regime whose points are all visible loses weight; constant P_D changes nothing."""
    from bgm.models import sigma_points
    mu = torch.zeros(1, 3, 4); P = torch.eye(4).repeat(1, 3, 1, 1); pi = torch.full((1, 3), 1 / 3)
    pts, w = sigma_points(torch.zeros(3, 2), P[0, :, :2, :2]); off = pts[None]
    A = dict(off=off, w_miss=(w * torch.where(off[..., 0] > 0.1, 1e-3, 1.0)))
    A["w_miss"][0, 2] = w * 0.5
    m, C, p = BeliefMem._miss(mu, P, pi, A)
    assert torch.equal(m[0, 0], mu[0, 0]) and torch.equal(C[0, 0], P[0, 0])
    assert m[0, 1, 0] < -0.2 and abs(m[0, 1, 1]) < 1e-5 and C[0, 1, 0, 0] < 0.9
    assert torch.allclose(m[0, 2], mu[0, 2], atol=1e-5) and torch.allclose(C[0, 2], P[0, 2], atol=1e-3)
    assert p[0, 2] < p[0, 1] and abs(p.sum() - 1) < 1e-6


def test_variants_run_and_train():
    B = _toy_batch([True] * 6 + [False] * 8, K=14, occluded=True)
    for name in ("BeliefMem-LX", "BeliefMem-neg"):
        torch.manual_seed(0); m = build(name); o = m(B)
        assert m.beta_nll == 0.5
        o_cov = o["mix_cov"]
        assert torch.linalg.eigvalsh(o_cov).min() > 0 and torch.allclose(o["mix_pi"].sum(-1), torch.ones(1, 14))
        (o["mu"].sum() + o["r"].sum() + o_cov.sum()).backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    # equal levels along and across the heading = the isotropic model
    a, b = build("BeliefMem"), build("BeliefMem-LX")
    s = a.state_dict(); t = b.state_dict()
    for k in s:
        if k in ("q_c", "f_q.2.bias"):
            t[k] = torch.cat([s[k], s[k][..., 1:]], -1)
        elif k == "f_q.2.weight":
            t[k] = torch.cat([s[k], s[k][1:]], 0)
        else:
            t[k] = s[k]
    b.load_state_dict(t)
    with torch.no_grad():
        assert torch.allclose(a(B)["cov"], b(B)["cov"], atol=1e-4)


if __name__ == "__main__":
    test_rot_columns(); test_miss_update(); test_variants_run_and_train(); print("ok")
