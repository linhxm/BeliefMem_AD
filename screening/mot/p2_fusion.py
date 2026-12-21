"""v008 P2 screening, step 2: does a calibrated likelihood fusion of motion and appearance beat heuristic fusion?
Same ByteTrack pipeline as s1_motion.py (stage 2 on low-score detections stays IoU, birth / removal unchanged); stage 1
(high-score detections vs all tracks) uses one of:
  iou     : IoU, accept >= 0.2                                              (A, baseline)
  heur    : IoU + 0.75 * cos(track EMA, det), pairs with IoU >= 0.2         (B, Deep OC-SORT style, weight fixed)
  mot     : motion log-likelihood ratio only                                (C0, calibrated Mahalanobis)
  mot+app : motion + appearance log-likelihood ratios (naive Bayes)         (C)
Likelihood ratios are histograms of 'same person' vs 'different person' among hard candidates (another person's
detection overlapping the predicted box), fitted on calibration sequences (first 12 of DanceTrack val, sorted) with a KF
per GT identity fed by that identity's matched detections; motion statistic = squared Mahalanobis distance of the
detection (cx, cy, a, h) under the KF innovation covariance, appearance statistic = cosine to the identity's EMA embedding.
Accept a pair when its total log-likelihood ratio > 0 (equal priors among hard candidates); outside the histogram support
the ratio is -inf (gate). Evaluation: last 13 sequences.
Usage: python p2_fusion.py <val_dir> <Detections.zip> <emb_dir> <out_dir>"""
import sys, os, io, zipfile, shutil, numpy as np
from scipy.optimize import linear_sum_assignment

VAL, DETZ, EMB, OUT = sys.argv[1:5]
GATED = os.environ.get("P2_GATED", "1") == "1"
HIGH, LOW, BIRTH, IOU1, IOU2, MAX_AGE, EMA, W_APP = 0.6, 0.1, 0.7, 0.2, 0.5, 30, 0.95, 0.75
SEQS = sorted(os.listdir(VAL)); CAL, EVAL = SEQS[:12], SEQS[12:]


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


tlbr = lambda x: np.c_[x[:, :2], x[:, :2] + x[:, 2:4]]
zmeas = lambda b: np.r_[b[0] + b[2] / 2, b[1] + b[3] / 2, b[2] / b[3], b[3]]


class KF:
    F = np.eye(8); F[:4, 4:] = np.eye(4); H = np.eye(4, 8)

    def __init__(self, box):
        h = box[3]; self.m = np.r_[zmeas(box), 0, 0, 0, 0]
        self.P = np.diag(np.r_[2 * h / 20, 2 * h / 20, 1e-2, 2 * h / 20, 10 * h / 160, 10 * h / 160, 1e-5, 10 * h / 160] ** 2)

    def predict(self):
        h = self.m[3]
        Q = np.diag(np.r_[h / 20, h / 20, 1e-2, h / 20, h / 160, h / 160, 1e-5, h / 160] ** 2)
        self.m = self.F @ self.m; self.P = self.F @ self.P @ self.F.T + Q

    def S(self):
        h = self.m[3]
        return self.H @ self.P @ self.H.T + np.diag(np.r_[h / 20, h / 20, 1e-1, h / 20] ** 2)

    def d2(self, boxes):
        r = np.array([zmeas(b) for b in boxes]) - self.m[:4]
        return np.einsum("ni,ij,nj->n", r, np.linalg.inv(self.S()), r)

    def update(self, box):
        S = self.S(); K = self.P @ self.H.T @ np.linalg.inv(S)
        self.m = self.m + K @ (zmeas(box) - self.m[:4]); self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        cx, cy, a, h = self.m[:4]; w = a * h
        return np.r_[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


Z = zipfile.ZipFile(DETZ)
DN = [n for n in Z.namelist() if n.startswith("DanceTrack/detections_yolox_x/val/") and n.endswith(".txt")]


def load(seq):
    files = [n for n in DN if n.split("/")[3] == seq]
    off = min(int(n.split("/")[-1][:-4]) for n in files) - 1
    dets = {}
    for n in files:
        a = np.loadtxt(io.BytesIO(Z.read(n)), delimiter=",", ndmin=2)
        if a.size:
            dets[int(n.split("/")[-1][:-4]) - off] = a[:, 1:6]
    e = np.load(f"{EMB}/{seq}.npz"); emb = {}
    for f, r, v in zip(e["frame"], e["row"], e["emb"].astype(np.float32)):
        emb[(int(f), int(r))] = v
    gt = np.loadtxt(f"{VAL}/{seq}/gt/gt.txt", delimiter=",", ndmin=2)
    return dets, emb, gt


# ---------------- calibration: same / different statistics on hard candidates
BINS_M = np.r_[0, np.logspace(-2, np.log10(400), 40)]; BINS_A = np.linspace(-0.2, 1.0, 49)
hs = {k: np.zeros(len(b) - 1) for k, b in (("m_s", BINS_M), ("m_d", BINS_M), ("a_s", BINS_A), ("a_d", BINS_A))}
for seq in CAL:
    dets, emb, gt = load(seq)
    kfs, emas = {}, {}
    for f in range(1, int(gt[:, 0].max()) + 1):
        D = dets.get(f, np.zeros((0, 5))); g = gt[gt[:, 0] == f]
        for k in kfs.values():
            k.predict()
        hi = np.where(D[:, 4] >= HIGH)[0] if len(D) else np.zeros(0, int)
        if not len(hi) or not len(g):
            continue
        M = iou(tlbr(D[hi, :4]), tlbr(g[:, 2:6])); r, c = linear_sum_assignment(-M)
        own = {int(g[b, 1]): hi[a] for a, b in zip(r, c) if M[a, b] >= 0.5}       # GT id -> det row
        for p, j in own.items():
            if p in kfs:
                pb = kfs[p].box()[None]
                cand = [q for q, jq in own.items() if q != p and iou(pb, tlbr(D[[jq], :4]))[0, 0] > 0]
                rows = [j] + [own[q] for q in cand]
                d2 = kfs[p].d2(D[rows, :4])
                hs["m_s"] += np.histogram(d2[:1], BINS_M)[0]; hs["m_d"] += np.histogram(d2[1:], BINS_M)[0]
                if p in emas:
                    cs = [float(emas[p] @ emb[(f, x)]) for x in rows]
                    hs["a_s"] += np.histogram(cs[:1], BINS_A)[0]; hs["a_d"] += np.histogram(cs[1:], BINS_A)[0]
        for p, j in own.items():
            if p not in kfs:
                kfs[p] = KF(D[j, :4])
            else:
                kfs[p].update(D[j, :4])
            e = emb[(f, j)]; emas[p] = e if p not in emas else (lambda v: v / np.linalg.norm(v))(EMA * emas[p] + (1 - EMA) * e)
    print(f"calibrated on {seq}", flush=True)
llr = {}
for k, b in (("m", BINS_M), ("a", BINS_A)):
    s, d = hs[f"{k}_s"] + 0.5, hs[f"{k}_d"] + 0.5
    v = np.log(s / s.sum()) - np.log(d / d.sum())
    v[(hs[f"{k}_s"] + hs[f"{k}_d"]) == 0] = -np.inf if k == "m" else 0.0
    llr[k] = (b, v)
n_s, n_d = hs["m_s"].sum(), hs["m_d"].sum()
# gate (fix after the first run, v008 step 6): acceptance by LLR > 0 ignored the prior odds of a competing person and
# rejected ~10% of true pairs per frame; gate instead on the motion statistic (99% of 'same' pairs), rank by the LLR
GATE_D2 = BINS_M[1:][np.searchsorted(np.cumsum(hs["m_s"]) / n_s, 0.99)]
print(f"gate d2 {GATE_D2:.1f} (gated {GATED})"); print(f"calibration pairs: same {int(n_s)}, hard different {int(n_d)}; appearance same {int(hs['a_s'].sum())}, different {int(hs['a_d'].sum())}")


def L(kind, x):
    b, v = llr[kind]
    i = np.clip(np.searchsorted(b, x, side="right") - 1, 0, len(v) - 1)
    out = v[i]
    if kind == "m":
        out = np.where(x > b[-1], -np.inf, out)
    return out


# ---------------- tracker
def run_seq(dets, emb, nf, mode):
    tracks, nid, out = [], 1, []
    for f in range(1, nf + 1):
        D = dets.get(f, np.zeros((0, 5)))
        for t in tracks:
            t["kf"].predict()
        hi = np.where(D[:, 4] >= HIGH)[0]; lo = np.where((D[:, 4] >= LOW) & (D[:, 4] < HIGH))[0]
        db = tlbr(D[:, :4]) if len(D) else np.zeros((0, 4))
        matched = {}
        ti = list(range(len(tracks)))
        if ti and len(hi):
            P = np.array([t["kf"].box() for t in tracks]); M = iou(P, db[hi])
            if mode == "iou":
                S, ok = M, M >= IOU1
            else:
                C = np.array([[float(t["e"] @ emb[(f, j)]) for j in hi] for t in tracks])
                if mode == "heur":
                    S, ok = M + W_APP * C, M >= IOU1
                else:
                    d2 = np.array([t["kf"].d2(D[hi, :4]) for t in tracks])
                    S = L("m", d2) + (L("a", C) if mode == "mot+app" else 0)
                    ok = (d2 <= GATE_D2) if GATED else (S > 0)
                    S = np.where(np.isfinite(S), S, -1e6)
            r, c = linear_sum_assignment(-np.where(ok, S, -1e6))
            for a, b in zip(r, c):
                if ok[a, b]:
                    matched[ti[a]] = hi[b]
        rest = [i for i in ti if i not in matched and tracks[i]["state"] == "tracked"]
        if rest and len(lo):
            P = np.array([tracks[i]["kf"].box() for i in rest]); M = iou(P, db[lo]); r, c = linear_sum_assignment(-M)
            for a, b in zip(r, c):
                if M[a, b] >= IOU2:
                    matched[rest[a]] = lo[b]
        used = set(matched.values())
        for i, t in enumerate(tracks):
            if i in matched:
                j = matched[i]; t["kf"].update(D[j, :4]); t["age"] = 0; t["hits"] += 1; t["state"] = "tracked"
                if (f, j) in emb:
                    v = EMA * t["e"] + (1 - EMA) * emb[(f, j)]; t["e"] = v / np.linalg.norm(v)
                if t["hits"] >= 2 or t["born"] == 1:
                    out.append((f, t["id"], *D[j, :4], D[j, 4]))
            else:
                t["age"] += 1; t["state"] = "lost"
        tracks = [t for t in tracks if t["age"] <= MAX_AGE]
        for j in hi:
            if j not in used and D[j, 4] >= BIRTH:
                tracks.append(dict(kf=KF(D[j, :4]), e=emb[(f, j)], id=nid, age=0, hits=1, state="tracked", born=f))
                if f == 1:
                    out.append((f, nid, *D[j, :4], D[j, 4]))
                nid += 1
    return out


MODES = ("iou", "heur", "mot", "mot+app")
for m in MODES:
    os.makedirs(f"{OUT}/trk/{m}/data", exist_ok=True)
os.makedirs(f"{OUT}/gt_eval", exist_ok=True)
for seq in EVAL:
    shutil.copytree(f"{VAL}/{seq}", f"{OUT}/gt_eval/{seq}", dirs_exist_ok=True)
    dets, emb, gt = load(seq)
    nf = int(max(max(dets), gt[:, 0].max()))
    for m in MODES:
        o = run_seq(dets, emb, nf, m)
        with open(f"{OUT}/trk/{m}/data/{seq}.txt", "w") as fh:
            for r in o:
                fh.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.3f},-1,-1,-1\n")
    print(f"tracked {seq}", flush=True)
