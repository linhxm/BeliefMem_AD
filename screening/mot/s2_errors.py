"""v008 S2: where do identity switches come from? Per GT identity, frames are matched to tracker boxes (Hungarian on IoU,
IoU >= 0.5, as CLEAR). A switch = the GT identity is matched to a different tracker id than at its previous matched frame.
Each switch is classified by
  gap   : frames since the identity was last matched (1 = consecutive, 2-30, > 30)
  cause : 'old track dead'  -> the previous tracker id has no output for > 30 frames around here (lifecycle: deleted / lost)
          'old track alive' -> the previous tracker id is output at this frame on someone else (swap)
          'old track idle'  -> otherwise (old track lost but not yet deleted, re-matched to a new id)
Usage: python s2_errors.py <val_dir> <trackers_dir> <names...>"""
import sys, os, numpy as np
from scipy.optimize import linear_sum_assignment

VAL, TRK, names = sys.argv[1], sys.argv[2], sys.argv[3:]


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


tlbr = lambda x: np.c_[x[:, :2], x[:, :2] + x[:, 2:4]]
for name in names:
    cnt = {}; tot = 0; n_gt_frames = 0; n_occ_frames = 0
    for s in sorted(os.listdir(VAL)):
        gt = np.loadtxt(f"{VAL}/{s}/gt/gt.txt", delimiter=",", ndmin=2)
        tr = np.loadtxt(f"{TRK}/{name}/data/{s}.txt", delimiter=",", ndmin=2)
        last = {}                                                    # gt id -> (frame, tracker id)
        out_frames = {}
        for f, i in zip(tr[:, 0].astype(int), tr[:, 1].astype(int)):
            out_frames.setdefault(i, set()).add(f)
        for f in np.unique(gt[:, 0]).astype(int):
            g = gt[gt[:, 0] == f]; t = tr[tr[:, 0] == f]
            n_gt_frames += len(g)
            if not len(t):
                continue
            M = iou(tlbr(g[:, 2:6]), tlbr(t[:, 2:6])); r, c = linear_sum_assignment(-M)
            for a, b in zip(r, c):
                if M[a, b] < 0.5:
                    continue
                gid, tid = int(g[a, 1]), int(t[b, 1])
                if gid in last and last[gid][1] != tid:
                    gap = f - last[gid][0]; old = last[gid][1]
                    gb = "1" if gap == 1 else "2-30" if gap <= 30 else ">30"
                    of = out_frames.get(old, set())
                    if f in of:
                        cause = "old track alive (swap)"
                    elif not any(x in of for x in range(f, f + 31)):
                        cause = "old track dead"
                    else:
                        cause = "old track idle"
                    cnt[(gb, cause)] = cnt.get((gb, cause), 0) + 1; tot += 1
                last[gid] = (f, tid)
    print(f"\n[{name}] identity switches {tot}")
    for gb in ("1", "2-30", ">30"):
        row = {k[1]: v for k, v in cnt.items() if k[0] == gb}
        print(f"  gap {gb:>5s} frames: {sum(row.values()):5d} ({sum(row.values()) / max(tot, 1):.2f}) | "
              + ", ".join(f"{k} {v}" for k, v in sorted(row.items())))
