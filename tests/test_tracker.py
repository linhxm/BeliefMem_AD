"""Tracker checks on a real log (needs data/av2 with LiDAR for the first train logs).
Run: python tests/test_tracker.py  (from the project root)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
from bgm.data import build_split
from bgm.models import build
from bgm.train import make_batch
from bgm.tracker import Tracker, make_detections

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _log():
    return build_split(os.path.join(ROOT, "data", "av2"), "train", 2, cache_dir=os.path.join(ROOT, "data", "cache"),
                       version="v2")[0]


def test_oracle_matches_forward():
    L = _log()
    for name in ("BGM-LM-negGate", "KF-Decay", "BGM-LM"):
        torch.manual_seed(0)
        m = build(name, 22).eval()
        with torch.no_grad():
            B = make_batch(L)
            ref = m(B)
        outs = Tracker(m, lam=0.0, assoc="oracle").run(L, make_detections(L, lam=0.0))
        worst, n_cmp = 0.0, 0
        for n in range(len(L["start"])):
            for k in range(int(L["end"][n] - L["start"][n]) + 1):
                f = int(L["start"][n]) + k
                o = outs[f]
                i = np.where(o["gt"] == n)[0]
                assert len(i) == 1, (name, n, f)
                # relative to magnitude: float32 batching order differs, covariances reach tens of m^2
                rel = lambda a, b: (np.abs(a - b) / (1.0 + np.abs(b))).max()
                worst = max(worst, rel(o["pos"][i[0]], ref["mu"][n, k].numpy()),
                            rel(o["cov"][i[0]], ref["cov"][n, k].numpy()))
                if m.exist_mode == "bernoulli":
                    worst = max(worst, abs(o["r"][i[0]] - ref["r"][n, k].item()))
                n_cmp += 1
        assert worst < 1e-4, (name, worst)
        print(f"  {name}: {n_cmp} (track, frame) pairs, max diff {worst:.2e}")


def test_clutter_is_deterministic():
    L = _log()
    a, b = make_detections(L, lam=5.0, seed=0), make_detections(L, lam=5.0, seed=0)
    assert all(np.array_equal(x["z"], y["z"]) for x, y in zip(a, b))
    n_fp = sum((x["gt"] < 0).sum() for x in a)
    assert 3.0 < n_fp / len(a) < 7.0, n_fp / len(a)


def test_hungarian_runs_with_clutter():
    L = _log()
    torch.manual_seed(0)
    outs = Tracker(build("BGM-LM-negGate", 22), lam=5.0).run(L, make_detections(L, lam=5.0))
    assert len(outs) == L["T"] and outs[-1] is not None


def test_track_metrics_toy():
    from bgm.track_metrics import eval_log, summarize
    T = 40
    det = np.ones((2, T), bool); det[0, 10:25] = False            # GT 0 hidden for 1.5 s, then seen again
    L = dict(T=T, cls=np.array([0, 1]), exist=np.ones((2, T), bool), det=det,
             pos=np.stack([np.c_[np.arange(T) * 0.5, np.zeros(T)], np.c_[np.zeros(T), 10 + np.arange(T) * 0.1]]))
    perfect = [dict(id=np.array([7, 8]), pos=L["pos"][:, f], score=np.ones(2), cls=L["cls"]) for f in range(T)]
    s = summarize(eval_log(L, perfect))
    assert s["MOTA"] == 1 and s["IDSW"] == 0 and s["ReID_occ"] == 1 and s["Kept_occ"] == 1 and s["gaps"] == 1, s
    assert abs(s["AMOTA"] - 1) < 1e-9, s
    # memory lost during the gap, new id afterwards: 15 FN, 1 IDSW, not re-identified
    lost = [dict(id=np.array([8]), pos=L["pos"][1:, f], score=np.ones(1), cls=L["cls"][1:]) if 10 <= f < 25 else
            dict(id=np.array([7 if f < 10 else 9, 8]), pos=L["pos"][:, f], score=np.ones(2), cls=L["cls"]) for f in range(T)]
    s = summarize(eval_log(L, lost))
    assert s["IDSW"] == 1 and s["ReID_occ"] == 0 and s["Kept_occ"] == 0 and s["FN"] == 15, s
    assert abs(s["MOTA"] - (1 - 16 / 80)) < 1e-9, s
    assert abs(summarize(eval_log(L, perfect))["HOTA"] - 1) < 1e-9
    # HOTA: one object whose id switches halfway, detected and localised perfectly -> DetA 1, AssA 0.5
    L1 = dict(T=T, cls=np.array([0]), exist=np.ones((1, T), bool), det=np.ones((1, T), bool), pos=L["pos"][:1])
    half = [dict(id=np.array([1 if f < T // 2 else 2]), pos=L1["pos"][:, f], score=np.ones(1), cls=L1["cls"]) for f in range(T)]
    s = summarize(eval_log(L1, half))
    assert abs(s["DetA"] - 1) < 1e-9 and abs(s["AssA"] - 0.5) < 1e-9 and abs(s["HOTA"] - 0.5 ** 0.5) < 1e-9, s
    # localisation error of 1 m (similarity 0.5): matched only for alpha <= 0.5 (10 of 19 levels). As in TrackEval,
    # AssA(alpha) = 0 where there is no TP and the reported numbers are alpha averages: DetA = AssA = HOTA = 10/19
    off = [dict(id=np.array([1]), pos=L1["pos"][:, f] + np.array([[1.0, 0.0]]), score=np.ones(1), cls=L1["cls"]) for f in range(T)]
    s = summarize(eval_log(L1, off))
    assert all(abs(s[k] - 10 / 19) < 1e-9 for k in ("DetA", "AssA", "HOTA")), s


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
