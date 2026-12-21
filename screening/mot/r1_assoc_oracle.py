"""v008 R1: identity ceiling. Take a tracker's output boxes unchanged and relabel identities from GT (per frame Hungarian on
IoU >= 0.5); boxes without a GT match keep a fresh unique id per box (they stay false positives). DetA is unchanged, so
the HOTA gain is the most any association method (motion + appearance) can add on top of these boxes.
Usage: python r1_assoc_oracle.py <val_dir> <trackers_dir> <source tracker> <output name>"""
import sys, os, numpy as np
from scipy.optimize import linear_sum_assignment

VAL, TRK, SRC, DST = sys.argv[1:5]
os.makedirs(f"{TRK}/{DST}/data", exist_ok=True)


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


tlbr = lambda x: np.c_[x[:, :2], x[:, :2] + x[:, 2:4]]
for s in sorted(os.listdir(VAL)):
    gt = np.loadtxt(f"{VAL}/{s}/gt/gt.txt", delimiter=",", ndmin=2)
    tr = np.loadtxt(f"{TRK}/{SRC}/data/{s}.txt", delimiter=",", ndmin=2)
    new = tr.copy(); fresh = 10 ** 6
    for f in np.unique(tr[:, 0]):
        ti = np.where(tr[:, 0] == f)[0]; g = gt[gt[:, 0] == f]
        ids = np.full(len(ti), -1.0)
        if len(g):
            M = iou(tlbr(tr[ti, 2:6]), tlbr(g[:, 2:6])); r, c = linear_sum_assignment(-M)
            for a, b in zip(r, c):
                if M[a, b] >= 0.5:
                    ids[a] = g[b, 1]
        for k in np.where(ids < 0)[0]:
            ids[k] = fresh; fresh += 1
        new[ti, 1] = ids
    np.savetxt(f"{TRK}/{DST}/data/{s}.txt", new, delimiter=",", fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.3f", "%d", "%d", "%d"])
print("done")
