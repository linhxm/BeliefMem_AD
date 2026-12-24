"""v010 check B1 (docs/v010.md): how often is a hidden object close to the path the ego vehicle actually drives next?
Ground truth only, no model. A row is a track frame hidden for >= 1 s (as in ADE_long); an episode is one gap between two
detections of a track; a conflict is a key frame t+k (k = 1..6) with the ego and object boxes within `thr` metres.

  python scripts/count_conflicts.py --split dev        # the gate; --split val only reports
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

import analyze as A
from bgm.nusc import _load, _rows_by_sample, build_nusc
from bgm.readout import box_dist, corners
from bgm.train import make_batch

EGO_L, EGO_W, EGO_FWD = 4.1, 1.8, 1.4                  # box centre 1.4 m ahead of the nuScenes ego origin (rear axle)
K = 6


def scene_rows(li, L, gt, by):
    """Per long-hidden row and k: distance, object speed, ego speed, still hidden (columns k = 1..K; inf = no data)."""
    N, T = L["pos"].shape[:2]; smp = L["sample"]
    box = np.full((N, T, 3), np.nan)                                               # length, width, yaw of the GT box
    for f in range(T):
        g = by.get(int(smp[f]), np.zeros(0, int)); n = np.where(~np.isnan(L["pos"][:, f, 0]))[0]
        if len(n):
            d = np.linalg.norm(L["pos"][n, f][:, None] - gt["xyz"][g][None, :, :2], axis=-1) + 1e3 * (L["fcls"][n][:, None] != gt["cls"][g][None])
            j = d.argmin(1); assert d[np.arange(len(n)), j].max() < 1e-3
            j = g[j]; box[n, f] = np.c_[gt["wlh"][j][:, 1], gt["wlh"][j][:, 0], gt["yaw"][j]]
    B = make_batch(L); m = (B["mask"] & B["exist"] & ~B["det"] & (B["tau"] >= 1.0)).numpy()
    n, k0 = np.where(m); f0 = B["frame"].numpy()[n, k0]
    gap = np.cumsum(L["det"], 1)
    ev = np.gradient(L["ego"], L["t"], axis=0); ev = np.linalg.norm(ev, axis=1); ey = np.arctan2(L["ego_cs"][:, 1], L["ego_cs"][:, 0])
    ec = corners(L["ego"] + EGO_FWD * L["ego_cs"], np.full(T, EGO_L), np.full(T, EGO_W), ey)
    out = dict(d=np.full((len(n), K), np.inf), spd=np.zeros((len(n), K)), ego=np.zeros((len(n), K)), hid=np.zeros((len(n), K), bool))
    for k in range(1, K + 1):
        f = np.minimum(f0 + k, T - 1); ok = np.where((f0 + k < T) & ~np.isnan(L["pos"][n, f, 0]))[0]
        a, b = n[ok], f[ok]
        out["d"][ok, k - 1] = box_dist(ec[b], corners(L["pos"][a, b], box[a, b, 0], box[a, b, 1], box[a, b, 2]))
        out["spd"][ok, k - 1] = np.linalg.norm(L["vel"][a, b], axis=-1); out["ego"][ok, k - 1] = ev[b]
        out["hid"][ok, k - 1] = gap[a, b] == gap[a, f0[ok]]
    out.update(cls=L["cls"][n], ep=li * 10 ** 7 + n * 10 ** 3 + gap[n, f0], log=np.full(len(n), li))
    return out


def count(R, thr, kmax, hidden=False, ego_moving=False):
    c = (R["d"] <= thr) & (np.arange(1, K + 1) <= kmax)
    if hidden:
        c &= R["hid"]
    if ego_moving:
        c &= R["ego"] > 0.5
    row = c.any(1); ep = R["ep"]; E = lambda s: len(np.unique(ep[s]))
    mov = (c & (R["spd"] > 0.5)).any(1); cl = R["cls"]
    return [E(row), int(row.sum()), E(row & (cl == 0)), E(row & (cl == 1)), E(row & (cl == 2)), E(mov), E(row & (mov | (cl > 0))), len(np.unique(R["log"][row]))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["dev", "val"]); a = ap.parse_args()
    dev = a.split == "dev"
    logs = build_nusc("train" if dev else "val", 100 if dev else 150, skip=600 if dev else 0, cache_dir=os.path.join(A.ROOT, "data", "cache"))
    _, gt = _load(); by = _rows_by_sample(gt["sample"])
    P = [scene_rows(i, L, gt, by) for i, L in enumerate(logs)]
    R = {k: np.concatenate([p[k] for p in P]) for k in P[0]}
    A.say(f"## {a.split}: {len(logs)} scenes, {len(R['ep'])} hidden rows (>= 1 s), {len(np.unique(R['ep']))} episodes\n")
    A.say("| Definition | episodes | rows | vehicle | pedestrian | two-wheeler | moving | moving or vulnerable | scenes |\n" + "|---" * 9 + "|")
    main_ = count(R, 1.0, 6)
    for t, c in (("**main: 1.0 m, 3 s**", main_), ("0.5 m, 3 s", count(R, 0.5, 6)), ("2.0 m, 3 s", count(R, 2.0, 6)), ("1.0 m, 1 s", count(R, 1.0, 2)),
                 ("1.0 m, 2 s", count(R, 1.0, 4)), ("1.0 m, 3 s, still hidden", count(R, 1.0, 6, hidden=True)), ("1.0 m, 3 s, ego moving", count(R, 1.0, 6, ego_moving=True))):
        A.say(f"| {t} | " + " | ".join(map(str, c)) + " |")
    if dev:
        A.say(f"\nGate (>= 100 episodes, >= 30 moving or vulnerable): {'PASS' if main_[0] >= 100 and main_[6] >= 30 else 'FAIL'}")
    os.makedirs(os.path.join(A.RUNS, "v010_conflicts"), exist_ok=True)
    open(os.path.join(A.RUNS, "v010_conflicts", f"{a.split}.md"), "w", encoding="utf-8").write("\n".join(A.lines) + "\n")


if __name__ == "__main__":
    main()
