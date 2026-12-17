"""Sanity check of the prepared nuScenes data: CenterPoint recall against GT (same class, centre within 2 m).

  python scripts/nusc_check_dets.py [val|train]
"""
import pickle, sys, os
import numpy as np
from scipy.spatial import cKDTree

P = os.path.join(os.path.dirname(__file__), "..", "data", "nuscenes", "prepared")


def match_2m(gkey, gxy, dkey, dxy):
    """For each GT: is there a detection with the same key (sample, class) whose centre is within 2 m?
    One KD-tree: the key becomes a third coordinate 1e4 m apart, so neighbours within 2 m share the key."""
    if not len(dxy):
        return np.zeros(len(gxy), bool)
    tree = cKDTree(np.c_[dxy, dkey * 1e4])
    return tree.query(np.c_[gxy, gkey * 1e4], distance_upper_bound=2.0)[0] <= 2.0


def main(split="val"):
    meta = pickle.load(open(os.path.join(P, "meta.pkl"), "rb"))
    g, d = np.load(os.path.join(P, "gt.npz")), np.load(os.path.join(P, f"det_{split}.npz"))
    smp = np.concatenate([s["samples"] for s in meta["scenes"] if s["split"] == split])
    gm = np.isin(g["sample"], smp)
    gs, gx, gc = g["sample"][gm], g["xyz"][gm][:, :2], g["cls"][gm]
    gp = g["lidar"][gm] + g["radar"][gm]
    near = np.linalg.norm(gx - meta["ego"][gs, :2], axis=1) <= 50
    gkey = gs.astype(np.float64) * 8 + gc
    dkey = d["sample"].astype(np.float64) * 8 + d["cls"]
    for thr in (0.1, 0.3):
        k = d["score"] >= thr
        hit = match_2m(gkey, gx, dkey[k], d["xyz"][k][:, :2])
        print(f"score >= {thr}: recall@2m, GT within 50 m: all {hit[near].mean():.3f} | >= 1 point {hit[near & (gp > 0)].mean():.3f}"
              f" | 0 points {hit[near & (gp == 0)].mean():.3f}")
        for c, n in enumerate(meta["classes"]):
            m = near & (gc == c) & (gp > 0)
            print(f"   {n:10s} n={m.sum():6d} recall {hit[m].mean():.3f}")
    print(f"GT within 50 m with 0 LiDAR + radar points (annotated while unobserved): {(near & (gp == 0)).mean():.3f}")
    print(f"detections per sample: score >= 0.1: {len(d['score']) / len(smp):.1f} | >= 0.3: {(d['score'] >= 0.3).sum() / len(smp):.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
