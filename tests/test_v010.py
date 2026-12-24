"""Checks of the v010 helpers. Run: python tests/test_v010.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
from bgm.beliefmem import BeliefMem
from bgm.readout import box_dist, coast, corners, geo_median, last_seen, partial_view, past_velocity
from test_core import _toy_batch


def test_geo_median():
    I = torch.eye(2)
    # symmetric mixture: the mean
    m = geo_median(torch.tensor([[0.5, 0.5]]), torch.tensor([[[-1.0, 0], [1.0, 0]]]), torch.stack([I, I])[None], n=20000)
    assert m.norm() < 0.05
    # far apart, 0.7 / 0.3: close to the heavy component, not to the mean (at 6)
    m = geo_median(torch.tensor([[0.7, 0.3]]), torch.tensor([[[0.0, 0], [20.0, 0]]]), 0.25 * torch.stack([I, I])[None])
    assert m.norm() < 0.6


def test_box_dist():
    ego = corners(np.zeros((4, 2)), np.full(4, 4.0), np.full(4, 2.0), np.zeros(4))
    c = np.array([[1.0, 0.5], [5.0, 0.0], [3.0, 2.0], [0.0, 0.0]])
    oth = corners(c, np.array([4.0, 2.0, 2 ** 0.5, 0.2]), np.array([2.0, 1.0, 2 ** 0.5, 0.2]), np.array([0.3, np.pi / 2, np.pi / 4, 0.0]))
    # overlap; 5 - 2 - 0.5; diamond (half diagonal 1) nearest to corner (2, 1); inside
    assert np.allclose(box_dist(ego, oth), [0, 2.5, 2 ** 0.5 - 2 ** -0.5, 0], atol=1e-6)


def test_hold_miss():
    torch.manual_seed(0); m = BeliefMem().eval(); assert not m.hold_miss
    seen, gap = _toy_batch([True] * 40), _toy_batch([True] * 10 + [False] * 20 + [True] * 10)
    with torch.no_grad():
        off_s, off_g = m(seen), m(gap); m.hold_miss = True; on_s, on_g = m(seen), m(gap)
    assert all(torch.equal(off_s[k], on_s[k]) for k in off_s)                     # no miss: no effect
    assert all(torch.equal(off_g[k][:, :10], on_g[k][:, :10]) for k in off_g)     # nothing before the gap
    assert torch.allclose(on_g["mix_pi"][0, 10:30], on_g["mix_pi"][0, 9].expand(20, 3))
    v = on_g["mix_mu"][0, 10:30, 1].diff(dim=0)                                   # C coasts at constant velocity
    assert torch.allclose(v, v[:1].expand_as(v), atol=1e-4) and not torch.allclose(off_g["mix_pi"][0, 29], on_g["mix_pi"][0, 29])


def test_coast():
    det = torch.tensor([[True, False, True, False, False]])
    last = last_seen(det); assert last.tolist() == [[0, 0, 2, 2, 2]]
    t = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.5]])
    p = torch.tensor([[[0.0, 0], [9, 9], [2, 1], [9, 9], [9, 9]]]); v = torch.tensor([[[2.0, 0], [9, 9], [4, -2], [9, 9], [9, 9]]])
    assert torch.allclose(coast(p, v, last, t), torch.tensor([[[0.0, 0], [1, 0], [2, 1], [4, 0], [8, -2]]]))


def test_past_velocity():
    t = np.arange(6) * 0.5; z = np.stack([3 * t, -t], 1); vz = np.tile([[3.0, -1.0]], (6, 1))
    z[-1] = [0, 0]; vz[-1] = [0, 0]                                               # a broken last detection
    for kw in (dict(k=3), dict(window=2.0)):
        assert np.allclose(past_velocity(t, z, vz, drop=1, **kw), [3, -1])        # exact once it is dropped
    assert np.allclose(past_velocity(t, z, vz, k=1), 0) and np.allclose(past_velocity(t, z, vz, k=3), [3, -1])
    assert past_velocity(t, z, vz, window=2.0)[0] < 2
    assert past_velocity(t[:1], z[:1], vz[:1], window=2.0) is None and past_velocity(t[:1], z[:1], vz[:1], k=1, drop=1) is None
    assert partial_view(np.array([0.8, 0.8, 0.3]), np.ones(3)) and partial_view(np.ones(3), np.array([2.0, 2.0, 1.5]))
    assert not partial_view(np.ones(3), np.ones(3)) and not partial_view(np.array([0.1]), np.array([1.0]))


if __name__ == "__main__":
    test_past_velocity(); test_coast(); test_hold_miss(); test_geo_median(); test_box_dist(); print("ok")
