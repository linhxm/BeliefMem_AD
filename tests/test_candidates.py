"""Checks of the ignored-detection features (v009). Run: python tests/test_candidates.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
from bgm.data import add_candidates
from bgm.models import build


def test_candidates():
    # one car (fine class 0, group 0) with its anchor at the origin; frame 0 detected, frame 1 missed, frame 2 outside the window
    z = np.array([[1, 0], [2, 0], [3, 0], [0.5, 0], [5, 0], [-2.5, 0]], np.float32)
    fcls = np.array([1, 1, 0, 4, 1, 0]); cls = np.array([0, 0, 0, 1, 0, 0])
    gt = np.array([7, -1, -1, -1, -1, -1])          # det 0 belongs to another track
    D = dict(z=z, score=np.linspace(0.1, 0.6, 6, dtype=np.float32), cls=cls, fcls=fcls, gt=gt)
    L = dict(det=np.array([[True, False, False]]), valid=np.array([[True, True, False]]), cls=np.array([0]), fcls=np.array([0]),
             anchor=np.zeros((1, 3, 2), np.float32), dets=[D, D, D])
    C = add_candidates(L)["cand"][0]
    assert not C[0].any() and not C[2].any()
    # other fine class: det 1 (not det 0: matched to a track; not det 3: another group); same fine class: det 5, nearer than det 2
    assert np.allclose(C[1], [1, 0.4, 0, 0.2, 1, -0.5, 0, 0.6]), C[1]
    D["z"] = z + 10.0                                # everything outside the gate
    assert not add_candidates(L)["cand"].any()


def test_gru_cand_reads_only_its_slots():
    B = dict(X=torch.randn(2, 5, 14), cand=torch.randn(2, 5, 8), anchor=torch.zeros(2, 5, 2), cls=torch.zeros(2, dtype=torch.long))
    B2 = {**B, "cand": torch.cat([B["cand"][..., :4], torch.zeros(2, 5, 4)], -1)}
    for name, same in (("GRU-beta", True), ("GRU-cand-beta", True), ("GRU-candall-beta", False)):
        torch.manual_seed(0); m = build(name); assert m.beta_nll == 0.5
        assert torch.equal(m(B)["mu"], m(B2)["mu"]) == same, name


if __name__ == "__main__":
    test_candidates(); test_gru_cand_reads_only_its_slots(); print("ok")
