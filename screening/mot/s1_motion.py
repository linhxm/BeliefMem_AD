"""v008 S1: how much does the motion predictor alone move HOTA on DanceTrack val? (no training)
Fixed ByteTrack-style association (all parameters fixed before running):
  stage 1: all tracks vs detections with score >= 0.6, Hungarian on 1 - IoU, accept IoU >= 0.2;
  stage 2: still-tracked tracks vs detections 0.1 <= score < 0.6, accept IoU >= 0.5;
  birth: unmatched detection with score >= 0.7; a track is output from its 2nd match (1st on the first frame);
  removal: 30 frames without a match.
Only the box used for matching changes:
  kf      : Kalman filter, constant velocity on (cx, cy, a, h), ByteTrack noise (1/20, 1/160 of the height)
  static  : last matched box
  oracle  : GT box at this frame of the identity the track follows (GT id with IoU >= 0.5 at its last match;
            falls back to kf when that identity has no box now)
Detections: DiffMOT release (YOLOX-X), tlwh + score. GT: DanceTrack val gt.txt. Output boxes = matched detections.
Usage: python s1_motion.py <dancetrack_val_dir> <detections.zip> <out_dir>"""
import sys, os, io, zipfile, numpy as np
from scipy.optimize import linear_sum_assignment

VAL, DETZ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PREFIX = sys.argv[4] if len(sys.argv) > 4 else "DanceTrack/detections_yolox_x/val/"
HIGH, LOW, BIRTH, IOU1, IOU2, MAX_AGE = 0.6, 0.1, 0.7, 0.2, 0.5, 30


def iou(a, b):
    """a [n,4], b [m,4] tlbr -> [n,m]"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


tlbr = lambda x: np.c_[x[:, :2], x[:, :2] + x[:, 2:4]]


class KF:
    """ByteTrack Kalman filter on (cx, cy, a, h, vcx, vcy, va, vh)."""
    F = np.eye(8); F[:4, 4:] = np.eye(4); H = np.eye(4, 8)

    def __init__(self, box):
        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2; h = box[3]
        self.m = np.r_[cx, cy, box[2] / h, h, 0, 0, 0, 0]
        s = np.r_[2 * h / 20, 2 * h / 20, 1e-2, 2 * h / 20, 10 * h / 160, 10 * h / 160, 1e-5, 10 * h / 160]
        self.P = np.diag(s ** 2)

    def predict(self):
        h = self.m[3]
        Q = np.diag(np.r_[h / 20, h / 20, 1e-2, h / 20, h / 160, h / 160, 1e-5, h / 160] ** 2)
        self.m = self.F @ self.m; self.P = self.F @ self.P @ self.F.T + Q

    def update(self, box):
        h = self.m[3]
        z = np.r_[box[0] + box[2] / 2, box[1] + box[3] / 2, box[2] / box[3], box[3]]
        R = np.diag(np.r_[h / 20, h / 20, 1e-1, h / 20] ** 2)
        S = self.H @ self.P @ self.H.T + R; K = self.P @ self.H.T @ np.linalg.inv(S)
        self.m = self.m + K @ (z - self.H @ self.m); self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        cx, cy, a, h = self.m[:4]; w = a * h
        return np.r_[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def gt_of(gt, f):
    g = gt[gt[:, 0] == f]
    return g[:, 1].astype(int), tlbr(g[:, 2:6])


def run_seq(dets, gt, nf, mode):
    tracks, nid, out = [], 1, []
    for f in range(1, nf + 1):
        D = dets.get(f, np.zeros((0, 5)))
        gid, gbox = gt_of(gt, f)
        for t in tracks:
            t["kf"].predict()
        def pbox(t):
            if mode == "static":
                return t["last"]
            if mode == "oracle" and t["gid"] in set(gid):
                return gbox[list(gid).index(t["gid"])]
            return t["kf"].box()
        hi = np.where(D[:, 4] >= HIGH)[0]; lo = np.where((D[:, 4] >= LOW) & (D[:, 4] < HIGH))[0]
        db = tlbr(D[:, :4]) if len(D) else np.zeros((0, 4))
        matched = {}
        def assign(ti, di, thr):
            if not ti or not len(di):
                return
            P = np.array([pbox(tracks[i]) for i in ti]); M = iou(P, db[di])
            r, c = linear_sum_assignment(-M)
            for a, b in zip(r, c):
                if M[a, b] >= thr:
                    matched[ti[a]] = di[b]
        assign(list(range(len(tracks))), hi, IOU1)
        rest = [i for i in range(len(tracks)) if i not in matched and tracks[i]["state"] == "tracked"]
        assign(rest, lo, IOU2)
        used = set(matched.values())
        for i, t in enumerate(tracks):
            if i in matched:
                j = matched[i]; t["kf"].update(D[j, :4]); t["last"] = db[j]; t["age"] = 0; t["hits"] += 1; t["state"] = "tracked"
                if len(gid):
                    v = iou(db[j:j + 1], gbox)[0]; t["gid"] = int(gid[np.argmax(v)]) if v.max() >= 0.5 else -1
                if t["hits"] >= 2 or t["born"] == 1:
                    out.append((f, t["id"], *D[j, :4], D[j, 4]))
            else:
                t["age"] += 1; t["state"] = "lost"
        tracks = [t for t in tracks if t["age"] <= MAX_AGE]
        for j in hi:
            if j not in used and D[j, 4] >= BIRTH:
                g = -1
                if len(gid):
                    v = iou(db[j:j + 1], gbox)[0]; g = int(gid[np.argmax(v)]) if v.max() >= 0.5 else -1
                tracks.append(dict(kf=KF(D[j, :4]), last=db[j], id=nid, age=0, hits=1, state="tracked", gid=g, born=f))
                if f == 1:
                    out.append((f, nid, *D[j, :4], D[j, 4]))
                nid += 1
    return out


z = zipfile.ZipFile(DETZ)
names = [n for n in z.namelist() if n.startswith(PREFIX) and n.endswith(".txt")]
seqs = sorted({n.split("/")[3] for n in names})
for mode in ("kf", "static", "oracle"):
    os.makedirs(f"{OUT}/{mode}/data", exist_ok=True)
for s in seqs:
    dets = {}
    for n in names:
        if n.split("/")[3] == s:
            a = np.loadtxt(io.BytesIO(z.read(n)), delimiter=",", ndmin=2)
            if a.size:
                dets[int(a[0, 0])] = a[:, 1:6]
    off = min(int(n.split("/")[-1][:-4]) for n in names if n.split("/")[3] == s) - 1   # release numbers frames cumulatively
    dets = {f - off: v for f, v in dets.items()}
    gt = np.loadtxt(f"{VAL}/{s}/gt/gt.txt", delimiter=",", ndmin=2)
    nf = int(max(max(dets), gt[:, 0].max()))
    for mode in ("kf", "static", "oracle"):
        o = run_seq(dets, gt, nf, mode)
        with open(f"{OUT}/{mode}/data/{s}.txt", "w") as fh:
            for r in o:
                fh.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.3f},-1,-1,-1\n")
    print(s, "done", flush=True)
