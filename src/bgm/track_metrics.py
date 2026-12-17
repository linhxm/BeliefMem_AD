"""Tracking metrics for development (v002 GĐ2). The official HOTA / AMOTA come from av2-api (separate env).

Per log and per score threshold: GT objects in the ROI are matched to output tracks of the same class
by Hungarian on centre distance (<= 2 m). Counts TP / FP / FN / IDSW (a GT matched to a different track id
than at its previous match). MOTA = 1 - (FN + FP + IDSW) / GT. AMOTA follows nuScenes: MOTAR averaged over
recall levels 0.1..1 (interpolated on the threshold grid).
ReID@occ: GT occlusion gaps (in ROI, undetected for >= 1 s, then detected again): the gap counts as re-identified
when the track id matched just before the gap is the one matched at the first detection after it.
Kept@occ: share of gap frames where the GT is matched by some output track (memory held through the gap).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

THR = np.round(np.linspace(0.0, 1.0, 21), 2)
DIST = 2.0
GAP = 10                                  # frames (1 s at 10 Hz)
ALPHA = np.arange(0.05, 0.99, 0.05)       # HOTA localisation thresholds (TrackEval)


def hota_log(L, outs, th):
    """HOTA counts for one log at score threshold th, following TrackEval's HOTA (Luiten et al. 2021) with the
    similarity s = max(0, 1 - d / 2 m) on BEV centre distance (0 across classes).
    Returns per alpha: tp, fn, fp and assw = AssA * tp (additive across logs, as TrackEval combines sequences)."""
    T = L["T"]; exist, pos, gcls = L["exist"], np.nan_to_num(L["pos"]), L["cls"]
    frames = []
    for f in range(T):
        g = np.where(exist[:, f])[0]; o = outs[f]
        if o is None:
            t_ids = np.zeros(0, int); tp_ = np.zeros((0, 2)); tc = np.zeros(0, int)
        else:
            k = o["score"] >= th; t_ids, tp_, tc = o["id"][k], o["pos"][k], o["cls"][k]
        d = np.linalg.norm(pos[g, f][:, None] - tp_[None], axis=-1) if len(g) and len(t_ids) else np.zeros((len(g), len(t_ids)))
        sim = np.where(gcls[g][:, None] == tc[None], np.maximum(0.0, 1 - d / DIST), 0.0)
        frames.append((g, t_ids, sim))
    all_t = np.unique(np.concatenate([fr[1] for fr in frames])) if frames else np.zeros(0, int)
    tmap = {t: i for i, t in enumerate(all_t)}
    NG, NT = len(gcls), len(all_t)
    pot = np.zeros((NG, NT)); gcnt = np.zeros(NG); tcnt = np.zeros(NT)
    for g, t, sim in frames:                                         # global alignment (first pass)
        ti = np.array([tmap[x] for x in t], int)
        if len(g) and len(t):
            den = sim.sum(0)[None] + sim.sum(1)[:, None] - sim
            iou = np.where(den > 1e-9, sim / np.maximum(den, 1e-9), 0.0)
            pot[np.ix_(g, ti)] += iou
        gcnt[g] += 1; tcnt[ti] += 1
    gas = pot / np.maximum(gcnt[:, None] + tcnt[None] - pot, 1e-9)
    A = len(ALPHA)
    tp, fn, fp = np.zeros(A), np.zeros(A), np.zeros(A)
    mc = np.zeros((A, NG, NT))
    for g, t, sim in frames:                                         # per-frame matching (second pass)
        ti = np.array([tmap[x] for x in t], int)
        if not len(g) or not len(t):
            fn += len(g); fp += len(t); continue
        r, c = linear_sum_assignment(-(gas[np.ix_(g, ti)] * sim))
        for a, al in enumerate(ALPHA):
            ok = sim[r, c] >= al - 1e-9
            n = ok.sum(); tp[a] += n; fn[a] += len(g) - n; fp[a] += len(t) - n
            mc[a, g[r[ok]], ti[c[ok]]] += 1
    assw = np.zeros(A)
    for a in range(A):
        ass = mc[a] / np.maximum(gcnt[:, None] + tcnt[None] - mc[a], 1e-9)
        assw[a] = (mc[a] * ass).sum()                                # = AssA * tp
    return tp, fn, fp, assw


def _match(gp, gc, tp, tc):
    if not len(gp) or not len(tp):
        return np.zeros(0, int), np.zeros(0, int)
    d = np.linalg.norm(gp[:, None] - tp[None], axis=-1)
    cost = np.where((d <= DIST) & (gc[:, None] == tc[None]), d, 1e6)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < 1e6
    return r[ok], c[ok]


def eval_log(L, outs, thr=THR):
    """Returns dict of arrays over thresholds: gt, tp, fp, fn, idsw, gaps, reid, gap_frames, kept."""
    T, N = L["T"], len(L["cls"])
    exist, det, pos = L["exist"], L["det"], np.nan_to_num(L["pos"])
    K = len(thr)
    res = {k: np.zeros(K) for k in ("gt", "tp", "fp", "fn", "idsw", "gaps", "reid", "gap_frames", "kept")}
    # occlusion gaps per GT: (first undetected frame, last undetected frame, first re-detection frame)
    gaps = []
    for n in range(N):
        e, dd = exist[n], det[n]
        f = 0
        while f < T:
            if e[f] and not dd[f] and f > 0 and dd[f - 1]:
                g = f
                while g < T and e[g] and not dd[g]:
                    g += 1
                if g < T and e[g] and dd[g] and g - f >= GAP:
                    gaps.append((n, f, g - 1, g))
                f = g
            else:
                f += 1
    for ki, th in enumerate(thr):
        last_id = np.full(N, -1)
        mid = np.full((N, T), -1)                     # matched track id per (GT, frame)
        for f in range(T):
            g = np.where(exist[:, f])[0]
            o = outs[f]
            if o is None:
                keep = np.zeros(0, bool); tid = np.zeros(0, int); tp_ = np.zeros((0, 2)); tc = np.zeros(0, int)
            else:
                keep = o["score"] >= th
                tid, tp_, tc = o["id"][keep], o["pos"][keep], o["cls"][keep]
            # CLEAR-MOT: keep last frame's correspondences that are still valid, then Hungarian on the rest
            keep_r, keep_c = [], []
            for a, n in enumerate(g):
                if f > 0 and mid[n, f - 1] >= 0:
                    c0 = np.where(tid == mid[n, f - 1])[0]
                    if len(c0) and np.linalg.norm(pos[n, f] - tp_[c0[0]]) <= DIST:
                        keep_r.append(a); keep_c.append(c0[0])
            rest_r = np.setdiff1d(np.arange(len(g)), keep_r); rest_c = np.setdiff1d(np.arange(len(tid)), keep_c)
            r2, c2 = _match(pos[g[rest_r], f], L["cls"][g[rest_r]], tp_[rest_c], tc[rest_c])
            r = np.r_[np.array(keep_r, int), rest_r[r2]]; c = np.r_[np.array(keep_c, int), rest_c[c2]]
            res["gt"][ki] += len(g); res["tp"][ki] += len(r)
            res["fp"][ki] += len(tid) - len(r); res["fn"][ki] += len(g) - len(r)
            gn, ti = g[r], tid[c]
            res["idsw"][ki] += ((last_id[gn] >= 0) & (last_id[gn] != ti)).sum()
            last_id[gn] = ti
            mid[gn, f] = ti
        for n, a, b, re in gaps:
            res["gaps"][ki] += 1
            res["reid"][ki] += mid[n, a - 1] >= 0 and mid[n, a - 1] == mid[n, re]
            res["gap_frames"][ki] += b - a + 1
            res["kept"][ki] += (mid[n, a:b + 1] >= 0).sum()
    # HOTA on a coarser threshold grid (it is the slow part)
    res.update({k: np.zeros((K, len(ALPHA))) for k in ("h_tp", "h_fn", "h_fp", "h_assw")})
    for ki, th in enumerate(thr):
        if ki % 2 == 0:
            res["h_tp"][ki], res["h_fn"][ki], res["h_fp"][ki], res["h_assw"][ki] = hota_log(L, outs, th)
    return res


def summarize(res):
    """res: summed counts (dict of arrays over THR). Returns scalar metrics."""
    gt = res["gt"]
    mota = 1 - (res["fn"] + res["fp"] + res["idsw"]) / np.maximum(gt, 1)
    recall = res["tp"] / np.maximum(gt, 1)
    out = {"MOTA": mota.max(), "thr*": THR[mota.argmax()]}
    # AMOTA (nuScenes): MOTAR at recall levels r = 0.1 .. 1.0; thresholds that do not reach r contribute 0
    motar = []
    for r in np.linspace(0.1, 1.0, 10):
        ok = np.where(recall >= r)[0]
        if not len(ok):
            motar.append(0.0); continue
        k = ok[-1]                                    # highest threshold that still reaches recall r
        P, rk = gt[k], recall[k]                      # nuScenes uses the recall actually reached there
        v = 1 - (res["idsw"][k] + res["fp"][k] + res["fn"][k] - (1 - rk) * P) / max(rk * P, 1)
        motar.append(max(0.0, v))
    out["AMOTA"] = float(np.mean(motar))
    if "h_tp" in res:                                 # HOTA at its best threshold (on the even grid points)
        tp, fn, fp = res["h_tp"][::2], res["h_fn"][::2], res["h_fp"][::2]
        deta = tp / np.maximum(tp + fn + fp, 1)
        assa = res["h_assw"][::2] / np.maximum(tp, 1)
        hota = np.sqrt(deta * assa).mean(1)
        kh = hota.argmax()
        out.update(HOTA=hota[kh], DetA=deta[kh].mean(), AssA=assa[kh].mean(), **{"thr_hota": THR[::2][kh]})
    k = mota.argmax()                                 # operating point for the remaining numbers
    out.update(IDSW=res["idsw"][k], FP=res["fp"][k], FN=res["fn"][k], recall=recall[k],
               ReID_occ=res["reid"][k] / max(res["gaps"][k], 1), Kept_occ=res["kept"][k] / max(res["gap_frames"][k], 1),
               gaps=res["gaps"][k])
    return out


def bootstrap(per_log, names, ref, n_boot=300, seed=0):
    """per_log: {model: [res per log]} on the same logs. Point estimates and paired diffs vs ref with 95% CIs."""
    rng = np.random.default_rng(seed)
    nl = len(per_log[ref])
    tot = lambda m, idx: {k: sum(per_log[m][i][k] for i in idx) for k in per_log[m][0]}
    point = {m: summarize(tot(m, range(nl))) for m in names}
    samples = {m: [] for m in names}
    for _ in range(n_boot):
        idx = rng.integers(0, nl, nl)
        for m in names:
            samples[m].append(summarize(tot(m, idx)))
    out = {}
    for m in names:
        out[m] = {}
        for k, v in point[m].items():
            arr = np.array([s[k] for s in samples[m]], float)
            out[m][k] = (v, *np.percentile(arr, [2.5, 97.5]))
            if m != ref:
                dif = arr - np.array([s[k] for s in samples[ref]], float)
                out[m][k + "_diff"] = (v - point[ref][k], *np.percentile(dif, [2.5, 97.5]))
    return out
