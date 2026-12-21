"""Screening: nuScenes-Permanence-lite (zero-point hidden actors) with a real tracker, no oracle association, no training.
Protocol (BeyondSight, arXiv 2607.09138, re-implemented; unstated parts fixed a priori to nuScenes defaults):
  * unobservable GT = annotated boxes with 0 LiDAR + 0 radar points (the 'zero-point' 20% of nuScenes-Permanence; the
    interpolated / extrapolated boxes of the paper are not rebuilt). Observable GT = the others (ignored set).
  * 7 tracking classes, class ranges 50 m (car truck bus trailer) / 40 m (pedestrian motorcycle bicycle).
  * match distance d + alpha t + beta v t + gamma a t^2 (Table 13), d in {0.5, 1, 2, 4} m, t = time since the last
    observable box of the instance (0 if never observable), v / a = GT speed / acceleration magnitude there.
  * per frame, predictions in score order: nearest unmatched unobservable GT within tolerance -> TP; else within d of any
    observable GT -> removed; else FP. AP as nuScenes (101 recall points, min recall 0.1, min precision 0.1).
  * TPR / FDR at a fixed score threshold (the paper does not state its operating point).
Tracker: CenterPoint-style greedy association on key frames (det position - velocity * dt vs track position, CenterPoint
class distance gates), birth from every detection (score >= 0.1), death after MAX_AGE s without detection.
Variants, fixed before running:
  det-only : the detections, no coasting
  cv-decay : coast at constant velocity, score = last score * 0.8^k (k missed key frames)
  static   : coast at the last detected position, same score
  cv-const : constant velocity, score = last score (no decay)
Usage: python perm_lite.py dev|val"""
import sys, pickle, numpy as np
sys.path.insert(0, "src")
from bgm.nusc import _rows_by_sample

PREP = "data/nuscenes/prepared/"
CLS = ["car", "truck", "bus", "trailer", "pedestrian", "motorcycle", "bicycle"]
RANGE = np.array([50, 50, 50, 50, 40, 40, 40.])
GATE = np.array([4, 4, 5.5, 3, 1, 13, 3.])                       # CenterPoint NUSCENE_CLS_VELOCITY_ERROR
COEF = {0: (0.0568, 0.1962, 0.2133), 1: (0.2641, 0.1457, 0.1774), 2: (0.1023, 0.1861, 0.2266)}   # vehicle, ped, cyclist
GROUP = np.array([0, 0, 0, 0, 1, 2, 2])
DS = (0.5, 1.0, 2.0, 4.0); MAX_AGE = 6.0; DECAY = 0.8
VARIANTS = ("det-only", "cv-decay", "static", "cv-const", "coast cv-decay", "coast cv-const", "coast oracle-r", "coast oracle-r+pos")


def scene_gt(sc, meta, gt, g_by):
    smp = sc["samples"]; T = len(smp); t = (meta["timestamp"][smp] - meta["timestamp"][smp[0]]) / 1e6
    ego = meta["ego"][smp, :2]
    rows = [g_by.get(int(s), np.zeros(0, int)) for s in smp]
    frames = []
    inst_hist = {}
    for f, r in enumerate(rows):
        for j in r:
            inst_hist.setdefault(int(gt["inst"][j]), []).append((f, j))
    tol_t = {}                                                     # (f, row) -> (t_unobs, v, a)
    for ins, h in inst_hist.items():
        fs = np.array([a for a, _ in h]); js = np.array([b for _, b in h])
        p = gt["xyz"][js, :2].astype(np.float64); tt = t[fs]
        if len(fs) >= 2:
            v = np.stack([np.gradient(p[:, 0], tt), np.gradient(p[:, 1], tt)], 1)
            a = np.stack([np.gradient(v[:, 0], tt), np.gradient(v[:, 1], tt)], 1) if len(fs) >= 3 else np.zeros_like(v)
        else:
            v = a = np.zeros_like(p)
        obs = (gt["lidar"][js] + gt["radar"][js]) > 0
        last = -1
        for k in range(len(fs)):
            if obs[k]:
                last = k
            else:
                tol_t[(fs[k], js[k])] = (tt[k] - tt[last], np.linalg.norm(v[last]), np.linalg.norm(a[last])) if last >= 0 \
                    else (0.0, 0.0, 0.0)
                tol_t[(fs[k], js[k])] += (last >= 0,)
    for f, r in enumerate(rows):
        c = gt["cls"][r].astype(int); xy = gt["xyz"][r, :2]
        keep = np.linalg.norm(xy - ego[f], axis=1) <= RANGE[c]
        r, c, xy = r[keep], c[keep], xy[keep]
        unobs = (gt["lidar"][r] + gt["radar"][r]) == 0
        info = np.array([tol_t[(f, j)] if u else (0, 0, 0, True) for j, u in zip(r, unobs)], np.float64).reshape(-1, 4)
        frames.append(dict(xy=xy, cls=c, unobs=unobs, tu=info[:, 0], v=info[:, 1], a=info[:, 2], seen=info[:, 3] > 0))
    return t, ego, frames


def track_scene(t, ego, dets_f, gt_f):
    """dets_f[f] = dict(xy, vel, score, cls). Returns {variant: [per-frame dict(xy, score, cls)]}."""
    out = {v: [] for v in VARIANTS}
    tr = []                                                        # dict(xy, vel, cls, s, tl, k)
    for f, D in enumerate(dets_f):
        dt = t[f] - t[f - 1] if f else 0.5
        n = len(D["score"]); used = np.zeros(n, bool); hit = np.zeros(len(tr), bool)
        if n and tr:
            P = np.array([x["xy"] for x in tr]); C = np.array([x["cls"] for x in tr])
            back = D["xy"] - D["vel"] * dt
            dist = np.linalg.norm(back[:, None] - P[None], axis=-1)
            dist[(D["cls"][:, None] != C[None]) | (dist > GATE[D["cls"]][:, None])] = np.inf
            for i, j in zip(*np.unravel_index(np.argsort(dist, axis=None), dist.shape)):
                if not np.isfinite(dist[i, j]):
                    break
                if used[i] or hit[j]:
                    continue
                used[i] = hit[j] = True
                tr[j]["nd"] += 1; tr[j]["smax"] = max(tr[j]["smax"], D["score"][i]); tr[j]["ssum"] += D["score"][i]
                tr[j].update(xy=D["xy"][i].copy(), vel=D["vel"][i].copy(), s=D["score"][i], tl=t[f], k=0, xy_last=D["xy"][i].copy(),
                             gi=gt_id(gt_f[f], D["xy"][i], D["cls"][i]))
        for j, x in enumerate(tr):
            if not hit[j]:
                x["k"] += 1; x["xy"] = x["xy"] + x["vel"] * dt
        tr = [x for x in tr if t[f] - x["tl"] <= MAX_AGE]
        for i in np.where(~used)[0]:
            tr.append(dict(xy=D["xy"][i].copy(), vel=D["vel"][i].copy(), cls=int(D["cls"][i]), s=D["score"][i], tl=t[f], k=0,
                           xy_last=D["xy"][i].copy(), gi=gt_id(gt_f[f], D["xy"][i], D["cls"][i]), nd=1, smax=D["score"][i],
                           ssum=D["score"][i], tb=t[f]))
        co = [x for x in tr if x["k"] > 0]
        base = (D["xy"], D["score"], D["cls"])
        cv_xy = np.array([x["xy"] for x in co]).reshape(-1, 2); st_xy = np.array([x["xy_last"] for x in co]).reshape(-1, 2)
        s_last = np.array([x["s"] for x in co]); kk = np.array([x["k"] for x in co]); cc = np.array([x["cls"] for x in co], int)
        G = gt_f[f]; hid = {int(i): xy for i, xy, u in zip(G["inst"], G["xy"], G["unobs"]) if u}
        o_r = np.array([1.0 if x["gi"] in hid else 0.0 for x in co]) + 1e-3 * s_last
        o_xy = np.array([hid.get(x["gi"], x["xy"]) for x in co]).reshape(-1, 2)
        out.setdefault("feat", []).append(coast_features(co, cv_xy, D, ego[f], t[f]))
        out.setdefault("lab", []).append(np.array([x["gi"] in hid for x in co], bool))
        obs = {int(i) for i, u in zip(G["inst"], G["unobs"]) if not u}
        out.setdefault("obs", []).append(np.array([x["gi"] in obs for x in co], bool))
        for v, (xy, s, c2) in {"coast cv-decay": (cv_xy, s_last * DECAY ** kk, cc), "coast cv-const": (cv_xy, s_last, cc),
                               "coast oracle-r": (cv_xy, o_r, cc), "coast oracle-r+pos": (o_xy, o_r, cc)}.items():
            out[v].append(dict(xy=xy, score=s, cls=c2.astype(int)))
        for v, (xy, s) in {"det-only": (np.zeros((0, 2)), np.zeros(0)), "cv-decay": (cv_xy, s_last * DECAY ** kk),
                           "static": (st_xy, s_last * DECAY ** kk), "cv-const": (cv_xy, s_last)}.items():
            out[v].append(dict(xy=np.r_[base[0], xy], score=np.r_[base[1], s], cls=np.r_[base[2], cc[:len(s)]].astype(int)))
    return out


RAD = np.array([2.4, 4.0, 5.5, 5.0, 0.4, 1.1, 1.0])


def coast_features(co, xy, D, ego, tf):
    """Memoryless features of each coasted track at this key frame (track statistics + line-of-sight occlusion by the
    current detections + unmatched detections nearby)."""
    n = len(co)
    if n == 0:
        return np.zeros((0, 21))
    c = np.array([x["cls"] for x in co]); oh = np.eye(7)[c]
    st = np.array([[x["s"], x["smax"], x["ssum"] / x["nd"], np.log1p(x["nd"]), x["k"], tf - x["tl"], tf - x["tb"],
                    np.linalg.norm(x["vel"])] for x in co])
    rel = xy - ego; rng = np.linalg.norm(rel, axis=1); bear = np.arctan2(rel[:, 1], rel[:, 0])
    occ = np.zeros(n); near_same = np.full(n, 50.0); near_any = np.full(n, 50.0)
    m = D["score"] >= 0.3
    if m.any():
        dr = D["xy"][m] - ego; dd = np.linalg.norm(dr, axis=1); db = np.arctan2(dr[:, 1], dr[:, 0])
        half = np.arctan2(RAD[D["cls"][m]], np.maximum(dd, 1e-3))
        ang = np.abs((bear[:, None] - db[None] + np.pi) % (2 * np.pi) - np.pi)
        occ = ((ang < half[None]) & (dd[None] < rng[:, None] - 1.0)).sum(1)
    if len(D["score"]):
        dist = np.linalg.norm(xy[:, None] - D["xy"][None], axis=-1)
        near_any = np.minimum(dist.min(1), 50.0)
        ds = np.where(D["cls"][None] == c[:, None], dist, 50.0); near_same = np.minimum(ds.min(1), 50.0)
    return np.c_[oh, st, rng / 50, np.minimum(occ, 5), near_same, near_any, np.minimum(rng / np.maximum(RAD[c], 0.4), 100) / 100,
                 (occ > 0).astype(float)]


def gt_id(G, xy, c):
    m = np.where(G["cls"] == c)[0]
    if not len(m):
        return -1
    d = np.linalg.norm(G["xy"][m] - xy, axis=1); k = np.argmin(d)
    return int(G["inst"][m[k]]) if d[k] <= 2.0 else -1


def evaluate(gts, preds, thr=(0.1, 0.3)):
    """gts / preds: lists over all evaluated frames. Returns mAP_unobs, per-class AP, TPR / FDR at thresholds, TPR by bin."""
    res = {}
    ap_c = np.zeros((7, len(DS)))
    for c in range(7):
        al, be, ga = COEF[GROUP[c]]
        npos = sum(int((g["cls"] == c)[g["unobs"]].sum()) for g in gts)
        for di, d in enumerate(DS):
            sc, tp = [], []
            for g, p in zip(gts, preds):
                m = p["cls"] == c
                if not m.any():
                    continue
                pxy, ps = p["xy"][m], p["score"][m]
                o = np.argsort(-ps); pxy, ps = pxy[o], ps[o]
                gu = (g["cls"] == c) & g["unobs"]; go = (g["cls"] == c) & ~g["unobs"]
                U = g["xy"][gu]; tol = d + al * g["tu"][gu] + be * g["v"][gu] * g["tu"][gu] + ga * g["a"][gu] * g["tu"][gu] ** 2
                O = g["xy"][go]; taken = np.zeros(len(U), bool)
                for x, s in zip(pxy, ps):
                    if len(U):
                        du = np.linalg.norm(U - x, axis=1); du[taken | (du > tol)] = np.inf
                        k = np.argmin(du)
                        if np.isfinite(du[k]):
                            taken[k] = True; sc.append(s); tp.append(1); continue
                    if len(O) and np.min(np.linalg.norm(O - x, axis=1)) <= d:
                        continue
                    sc.append(s); tp.append(0)
            if npos == 0 or not sc:
                continue
            o = np.argsort(-np.array(sc), kind="stable"); tp = np.array(tp)[o]
            ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
            prec, rec = ctp / (ctp + cfp), ctp / npos
            pi = np.interp(np.linspace(0, 1, 101), rec, prec, right=0)
            pi = pi[11:]; pi = np.clip(pi - 0.1, 0, None)
            ap_c[c, di] = pi.mean() / 0.9
    res["mAP"] = ap_c.mean(); res["AP_c"] = ap_c.mean(1)
    for th in thr:                                                 # operating point: d = 2 m + tolerance, all classes
        TP = FP = 0; hitb = {}
        for g, p in zip(gts, preds):
            keep = p["score"] >= th
            for c in range(7):
                al, be, ga = COEF[GROUP[c]]
                m = keep & (p["cls"] == c)
                gu = np.where((g["cls"] == c) & g["unobs"])[0]; go = (g["cls"] == c) & ~g["unobs"]
                U = g["xy"][gu]; tu = g["tu"][gu]
                tol = 2.0 + al * tu + be * g["v"][gu] * tu + ga * g["a"][gu] * tu ** 2
                taken = np.zeros(len(U), bool)
                for x in p["xy"][m][np.argsort(-p["score"][m])]:
                    if len(U):
                        du = np.linalg.norm(U - x, axis=1); du[taken | (du > tol)] = np.inf
                        k = np.argmin(du)
                        if np.isfinite(du[k]):
                            taken[k] = True; TP += 1; continue
                    if go.any() and np.min(np.linalg.norm(g["xy"][go] - x, axis=1)) <= 2.0:
                        continue
                    FP += 1
                for k, gi in enumerate(gu):
                    b = "never seen" if not g["seen"][gi] else ("0-2 s" if tu[k] < 2 else "2-4 s" if tu[k] < 4 else "4-6 s" if tu[k] < 6 else ">6 s")
                    hitb.setdefault(b, []).append(taken[k])
        npos = sum(int(g["unobs"].sum()) for g in gts)
        res[f"TPR@{th}"] = sum(sum(v) for v in hitb.values()) / max(npos, 1); res[f"FDR@{th}"] = FP / max(TP + FP, 1)
        res[f"bins@{th}"] = {b: (np.mean(v), len(v)) for b, v in sorted(hitb.items())}
    return res


def main(which):
    meta = pickle.load(open(PREP + "meta.pkl", "rb")); gt = dict(np.load(PREP + "gt.npz"))
    split = "train" if which == "dev" else "val"
    det = dict(np.load(PREP + f"det_{split}.npz")); keep = det["score"] >= 0.1; det = {k: v[keep] for k, v in det.items()}
    scenes = [s for s in meta["scenes"] if s["split"] == split]
    scenes = scenes[600:700] if which == "dev" else scenes
    g_by = _rows_by_sample(gt["sample"]); d_by = _rows_by_sample(det["sample"])
    GT, PR = [], {v: [] for v in VARIANTS}
    for sc in scenes:
        t, ego, frames = scene_gt(sc, meta, gt, g_by)
        dets_f = []
        for s in sc["samples"]:
            r = d_by.get(int(s), np.zeros(0, int))
            dets_f.append(dict(xy=det["xyz"][r, :2].astype(np.float64), vel=det["vel"][r].astype(np.float64),
                               score=det["score"][r].astype(np.float64), cls=det["cls"][r].astype(int)))
        gt_f = []
        for s in sc["samples"]:
            r = g_by.get(int(s), np.zeros(0, int))
            gt_f.append(dict(xy=gt["xyz"][r, :2].astype(np.float64), cls=gt["cls"][r].astype(int), inst=gt["inst"][r],
                             unobs=(gt["lidar"][r] + gt["radar"][r]) == 0))
        out = track_scene(t, ego, dets_f, gt_f)
        GT += frames
        for v in VARIANTS:
            for f, p in enumerate(out[v]):                         # predictions limited to the class range as well
                ok = np.linalg.norm(p["xy"] - ego[f], axis=1) <= RANGE[p["cls"]]
                PR[v].append({k: a[ok] for k, a in p.items()})
    nu = sum(int(g["unobs"].sum()) for g in GT); no = sum(int((~g["unobs"]).sum()) for g in GT)
    ns = sum(int((g["unobs"] & g["seen"]).sum()) for g in GT)
    print(f"== {which}: {len(scenes)} scenes, {len(GT)} frames | GT in range: observable {no}, unobservable {nu}"
          f" ({nu / (nu + no):.3f}); of the unobservable, seen before {ns / max(nu, 1):.3f}", flush=True)
    for v in VARIANTS:
        r = evaluate(GT, PR[v])
        print(f"[{v}] mAP_unobs {r['mAP']:.3f} | AP " + " ".join(f"{CLS[c]} {r['AP_c'][c]:.3f}" for c in range(7)), flush=True)
        for th in (0.1, 0.3):
            print(f"    score >= {th}: TPR_unobs {r[f'TPR@{th}']:.3f} FDR_unobs {r[f'FDR@{th}']:.3f} | TPR by gap "
                  + ", ".join(f"{b} {m:.2f} (n {n})" for b, (m, n) in r[f"bins@{th}"].items()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
