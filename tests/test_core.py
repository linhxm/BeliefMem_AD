"""Core checks. Run: python tests/test_core.py  (from the project root)"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from bgm.geometry import visibility
from bgm.models import BeliefFilter, GRUModel, TransformerModel, MambaModel, visibility_b, sigma_points


def test_visibility():
    ego = torch.tensor([0.0, 0.0])
    q = torch.tensor([[20.0, 0.0]]); rho = torch.tensor([1.0])
    occ = torch.tensor([[10.0, 0.0, 2.0], [20.0, 0.0, 1.0]]); ov = torch.tensor([True, True])
    v = visibility(q, rho, ego, occ, ov, self_idx=torch.tensor([1]))
    assert abs(v[0, 1].item() - 1.0) < 1e-6, v          # fully behind occluder 0
    v = visibility(q, rho, ego, occ, torch.tensor([False, True]), self_idx=torch.tensor([1]))
    assert v[0, 1].item() == 0.0                         # occluder disabled, self excluded
    q2 = torch.tensor([[0.0, 20.0]])
    v = visibility(q2, rho, ego, occ, ov, self_idx=torch.tensor([-1]))
    assert v[0, 1].item() == 0.0                         # different bearing
    assert abs(v[0, 0].item() - 20 / 50) < 1e-6 and v[0, 2].item() == 1.0
    # batched version agrees
    vb = visibility_b(q[:, None], rho, ego[None], occ[None], ov[None], torch.tensor([1]))
    assert abs(vb[0, 0, 1].item() - 1.0) < 1e-6


def test_sigma_points():
    m = torch.tensor([[1.0, 2.0]]); C = torch.tensor([[[2.0, 0.3], [0.3, 1.0]]])
    p, w = sigma_points(m, C)
    mean = (w[:, None] * p[0]).sum(0)
    d = p[0] - mean
    cov = (w[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0)
    assert torch.allclose(mean, m[0], atol=1e-5) and torch.allclose(cov, C[0], atol=1e-3), (mean, cov)


def _toy_batch(det_pattern, K=40, occluded=False):
    N = 1
    t = torch.arange(K) * 0.1
    pos = torch.stack([5.0 * t + 10.0, torch.zeros(K)], -1)[None]
    det = torch.tensor(det_pattern)[None]
    occ = torch.zeros(K, 2, 3); ov = torch.zeros(K, 2, dtype=torch.bool)
    occ[:, 1, :2] = pos[0]; occ[:, 1, 2] = 1.0; ov[:, 1] = True          # self
    if occluded:
        occ[:, 0] = torch.tensor([4.0, 0.0, 3.0]); ov[:, 0] = True       # big disk in front
    return dict(frame=torch.arange(K)[None], mask=torch.ones(N, K, dtype=torch.bool), det=det,
                exist=torch.ones(N, K, dtype=torch.bool), z_loc=pos - pos[:, :1], origin=pos[:, 0],
                vz=torch.tensor([5.0, 0.0]).expand(N, K, 2), score=torch.full((N, K), 0.9),
                dt=torch.full((N, K), 0.1), self=torch.ones(N, K, dtype=torch.long), rad=torch.tensor([1.0]),
                cls=torch.tensor([0]), ego=torch.zeros(K, 2), occ=occ, ov=ov)


def test_belief_filter_miss_behaviour():
    pat = [True] * 10 + [False] * 30
    f = BeliefFilter(learned=False, ctx=False, pd_mode="analytic", expect_pd=True, neg_info=False)
    with torch.no_grad():
        f.pd_c.fill_(4.0)                                 # P_D ~ 0.98 when visible
        out_vis = f(_toy_batch(pat, occluded=False))
        out_occ = f(_toy_batch(pat, occluded=True))
    tr = out_vis["cov"][0, 10:].diagonal(dim1=-2, dim2=-1).sum(-1)
    assert torch.all(tr[1:] >= tr[:-1] - 1e-6), "covariance must grow during a miss streak"
    # mean keeps moving at ~5 m/s while unseen (no shrink toward zero)
    assert abs(out_vis["mu"][0, -1, 0].item() - (10 + 5.0 * 3.9)) < 1.0
    r_vis, r_occ = out_vis["r"][0, -1].item(), out_occ["r"][0, -1].item()
    assert r_vis < 0.05 and r_occ > 0.5, (r_vis, r_occ)   # negative evidence only when visible


def test_bernoulli_formula():
    r, pd = 0.8, 0.6
    expected = r * (1 - pd) / (1 - r * pd)
    assert abs(expected - 0.6153846) < 1e-6


def test_causality():
    torch.manual_seed(0)
    for M in (GRUModel, TransformerModel, MambaModel):
        m = M().eval()
        X = torch.randn(2, 30, 14)
        B = dict(X=X, anchor=torch.zeros(2, 30, 2))
        a = m(B)["mu"]
        X2 = X.clone(); X2[:, 20:] = torch.randn(2, 10, 14)
        b = m(dict(X=X2, anchor=B["anchor"]))["mu"]
        assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5), M.__name__


def test_bgm_backward():
    torch.manual_seed(0)
    f = BeliefFilter()
    out = f(_toy_batch([True] * 5 + [False] * 10 + [True] * 5, K=20, occluded=True))
    (out["mu"].sum() + out["r"].sum() + out["cov"].sum()).backward()
    g = sum(p.grad.abs().sum() for p in f.parameters() if p.grad is not None)
    assert torch.isfinite(g) and g > 0


def test_neg_modes():
    """'cov' keeps the noNeg mean; 'gate' with g = 1 / g = 0 reproduces 'full' / noNeg."""
    B = _toy_batch([True] * 10 + [False] * 30, occluded=True)
    B["occ"][:, 0] = torch.tensor([6.0, 0.8, 0.5])          # small disk: occludes only the left sigma points
    kw = dict(learned=False, ctx=False, pd_mode="analytic", expect_pd=True)
    run = lambda **k: BeliefFilter(**kw, **k).eval()(B)
    with torch.no_grad():
        torch.manual_seed(0)
        no = run(neg_info=False)
        full = run(neg_info=True, neg_mode="full")
        cov = run(neg_info=True, neg_mode="cov")
        g1 = run(neg_info=True, neg_mode="gate", gate_v0=1e3)
        g0 = run(neg_info=True, neg_mode="gate", gate_v0=-1e3)
    assert (full["mu"] - no["mu"]).abs().max() > 1e-2, "setup must make negative information move the mean"
    assert torch.allclose(cov["mu"], no["mu"], atol=1e-5)
    assert not torch.allclose(cov["cov"], no["cov"], atol=1e-4)
    for k in ("mu", "cov", "r"):
        assert torch.allclose(g1[k], full[k], atol=1e-5), k
        assert torch.allclose(g0[k], no[k], atol=1e-4), k


def test_mixture_measurement():
    """v004 meas='mix': with outlier share ~0 it equals the Gaussian update; a far-off detection barely moves the
    belief when outliers are allowed; q_cap bounds sigma_acc; gradients reach the outlier parameters."""
    torch.manual_seed(0)
    B = _toy_batch([True] * 20, K=20)
    kw = dict(learned=True, motion_ctx=False)
    gauss = BeliefFilter(**kw).eval()
    mix = BeliefFilter(**kw, meas="mix").eval()
    mix.load_state_dict(gauss.state_dict(), strict=False)
    with torch.no_grad():
        mix.po_c.fill_(-30.0)
        assert torch.allclose(mix(B)["mu"], gauss(B)["mu"], atol=1e-4)
        B2 = _toy_batch([True] * 20, K=20)
        B2["z_loc"][0, 12] += torch.tensor([0.0, 15.0])               # one detection 15 m off
        mix.po_c.fill_(-2.0)
        jump_g = (gauss(B2)["mu"][0, 12] - gauss(B)["mu"][0, 12]).norm()
        jump_m = (mix(B2)["mu"][0, 12] - mix(B)["mu"][0, 12]).norm()
    assert jump_m < 0.2 * jump_g, (jump_m.item(), jump_g.item())
    cap = BeliefFilter(**kw, q_cap=True)
    with torch.no_grad():
        cap.q_c.fill_(50.0)
        sa = cap._sigma_acc(torch.zeros(3, cap.hid), torch.eye(3), torch.tensor([30.0, 30.0, 30.0]), torch.zeros(3, 0))
    assert (sa <= torch.tensor([3.0, 1.5, 3.0])[:, None] + 0.021).all(), sa
    m2 = BeliefFilter(**kw, meas="mix")
    out = m2(B2); (out["mu"].sum() + out["cov"].sum()).backward()
    assert m2.po_c.grad is not None and torch.isfinite(m2.po_c.grad).all() and m2.po_c.grad.abs().sum() > 0


def test_bgm3_regimes():
    """v005 BGM-3: the velocity evidence drives the standing regime; a hidden standing object does not drift;
    the 2-regime ablation never uses S; gradients are finite."""
    from bgm.bgm3 import BeliefFilter3
    torch.manual_seed(0)
    pat = [True] * 8 + [False] * 12
    Bm = _toy_batch(pat, K=20)                                            # moving at 5 m/s, vz = 5
    Bs = _toy_batch(pat, K=20)
    Bs["z_loc"] = torch.zeros_like(Bs["z_loc"]); Bs["vz"] = torch.zeros_like(Bs["vz"])
    Bs["occ"][:, 1, :2] = Bs["origin"]                                    # self disk stays at the start
    f = BeliefFilter3().eval()
    with torch.no_grad():
        om, os_ = f(Bm), f(Bs)
    assert om["mix_pi"][0, 7, 0] < 0.05, om["mix_pi"][0, 7]               # moving: standing regime ruled out
    assert os_["mix_pi"][0, 7, 0] > 0.5, os_["mix_pi"][0, 7]              # standing: standing regime wins (untrained)
    drift = (os_["mu"][0, -1] - os_["mu"][0, 7]).norm()
    assert drift < 0.3, drift                                             # hidden standing object stays put
    assert abs(om["mu"][0, -1, 0].item() - (10 + 5.0 * 1.9)) < 1.5        # moving one keeps going while hidden
    f2 = BeliefFilter3(static_mode=False).eval()
    with torch.no_grad():
        assert f2(Bs)["mix_pi"][..., 0].abs().max() < 1e-6
    f3 = BeliefFilter3()
    out = f3(Bm); (out["mu"].sum() + out["cov"].sum() + out["r"].sum() + out["mix_cov"].sum()).backward()
    g = sum(p.grad.abs().sum() for p in f3.parameters() if p.grad is not None)
    assert torch.isfinite(g) and g > 0


def test_position_loss_mask():
    from bgm.train import loss_fn
    K = 6
    B = dict(exist=torch.ones(1, K, dtype=torch.bool), mask=torch.ones(1, K, dtype=torch.bool),
             tau=torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]), gt=torch.zeros(1, K, 2))
    mu = torch.zeros(1, K, 2); mu[0, 3:] = 100.0                 # huge error only where tau > 2
    out = dict(mu=mu, cov=torch.eye(2).expand(1, K, 2, 2), r=torch.full((1, K), 0.9))
    _, nll_all, _ = loss_fn(out, B)
    _, nll_cut, _ = loss_fn(out, B, max_tau_pos=2.0)
    assert nll_all > 1e3 and nll_cut < 5, (nll_all, nll_cut)


def test_lidar_feats():
    from bgm.features_v2 import lidar_feats
    from bgm.lidar import N_BINS
    ego = torch.zeros(1, 2); cs = torch.tensor([[1.0, 0.0]]); rho = torch.tensor([1.0])
    q = torch.tensor([[[20.0, 0.0]]])
    # feature order: (free, occluded, hit)
    for first_hit, want in ((10.0, 1), (40.0, 0), (19.5, 2)):
        depth = torch.full((1, N_BINS), 1e4); depth[0, N_BINS // 2 - 5:N_BINS // 2 + 5] = first_hit
        f = lidar_feats(q, rho, ego, cs, depth)[0, 0]
        assert f.argmax().item() == want, (first_hit, f)
    # ego rotated by 90 deg: a point on the city +y axis is straight ahead in the ego frame
    cs90 = torch.tensor([[0.0, 1.0]]); depth = torch.full((1, N_BINS), 1e4); depth[0, N_BINS // 2 - 5:N_BINS // 2 + 5] = 10.0
    f = lidar_feats(torch.tensor([[[0.0, 20.0]]]), rho, ego, cs90, depth)[0, 0]
    assert f[1] > 0.9, f


def test_lane_feats():
    from bgm.features_v2 import lane_feats
    xs = torch.arange(0, 50, 1.0)
    lanes = dict(lp=torch.stack([xs, torch.zeros_like(xs)], -1), lt=torch.tensor([[1.0, 0.0]]).expand(50, 2),
                 lc=torch.zeros(50), li=torch.zeros(50))
    f = lane_feats(torch.tensor([[10.0, 1.0]]), torch.tensor([[5.0, 0.0]]), lanes)[0]
    assert f[0] == 1 and abs(f[1].item() - 0.5) < 1e-5 and abs(f[2].item() - 1) < 1e-5, f   # offset 1 m -> 0.5
    f = lane_feats(torch.tensor([[10.0, 1.0]]), torch.tensor([[-5.0, 0.0]]), lanes)[0]
    assert f[0] == 0, f                                                   # opposite heading: no lane


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
