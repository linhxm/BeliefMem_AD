"""nuScenes scenes -> per-log dicts in the format of data.py (v003), with real CenterPoint detections.

Built from data/nuscenes/prepared (scripts/nusc_prepare.py). Key frames only (2 Hz).
  * Tracks: annotated instances of the 7 tracking classes. exist[n, f] = annotated at f and inside the ROI.
  * Detections: CenterPoint boxes with score >= DET_MIN. Each frame, detections are matched to GT boxes of the same
    tracking class by Hungarian on centre distance (<= 2 m); a matched detection gives det / z / vz / score for that
    track (training labels). Unmatched detections are real clutter, kept in L["dets"] for tracking.
  * Occluders for the visibility features: detections with score >= OCC_MIN (what a real system sees), not GT boxes.
  * sim_det (v004): the tracked objects' detections come from the AV2 detector simulation (data.simulate_detector:
    miss / noise / score from the LiDAR + radar point count, miss curve fitted to CenterPoint) instead of CenterPoint; occluders and L["dets"] stay
    CenterPoint's, so only the detector of the tracked object changes.
  * Model classes: the 7 tracking classes mapped to the 3 groups of the AV2 models (vehicle, pedestrian, two-wheeler);
    the fine class is kept in L["fcls"] for evaluation.
"""
import json, os, pickle
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import cv_features, slim, simulate_detector
from .geometry import ROI

PREP = os.path.join(os.path.dirname(__file__), "..", "..", "data", "nuscenes", "prepared")
GROUP = np.array([0, 0, 0, 0, 1, 2, 2])          # car truck bus trailer -> vehicle; pedestrian; motorcycle bicycle
DET_MIN, OCC_MIN, MATCH = 0.1, 0.3, 2.0
# v004 sim_det: CenterPoint detection rate vs LiDAR + radar points, logistic fit on train scenes 0-599
# (det rate 0.926 in both; the AV2 curve would give 0.70 on nuScenes' sparser 32-beam LiDAR)
PD_NUSC = (0.299, 1.908)
AFTER_S = 5.0                                     # seconds kept after the last exist frame (ghost frames)


def _load():
    meta = pickle.load(open(os.path.join(PREP, "meta.pkl"), "rb"))
    gt = dict(np.load(os.path.join(PREP, "gt.npz")))
    return meta, gt


def scene_log(sc, meta, gt, det, g_rows, d_rows, sim_det=False):
    smp = sc["samples"]; T = len(smp)
    fidx = {s: f for f, s in enumerate(smp)}
    t = ((meta["timestamp"][smp] - meta["timestamp"][smp[0]]) / 1e6).astype(np.float32)
    ego = meta["ego"][smp, :2].astype(np.float32)
    q = meta["ego"][smp, 3:]
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    ego_cs = np.stack([np.cos(yaw), np.sin(yaw)], 1).astype(np.float32)
    # ---- GT tracks
    gi = g_rows
    inst, f_of = gt["inst"][gi], np.array([fidx[s] for s in gt["sample"][gi]])
    uids = np.unique(inst); N = len(uids); umap = {u: i for i, u in enumerate(uids)}
    n_of = np.array([umap[u] for u in inst])
    pos = np.full((N, T, 2), np.nan, np.float32); pts = np.zeros((N, T), np.float32)
    pos[n_of, f_of] = gt["xyz"][gi][:, :2]; pts[n_of, f_of] = gt["lidar"][gi] + gt["radar"][gi]
    fcls = np.zeros(N, np.int64); fcls[n_of] = gt["cls"][gi]
    rad = np.zeros(N, np.float32)
    wl = gt["wlh"][gi][:, :2]
    for n in range(N):
        rad[n] = np.median(0.5 * np.hypot(wl[n_of == n, 0], wl[n_of == n, 1]))
    present = ~np.isnan(pos[..., 0])
    vel = np.full_like(pos, np.nan)
    for n in range(N):
        idx = np.where(present[n])[0]
        if len(idx) >= 2:
            vel[n, idx, 0] = np.gradient(pos[n, idx, 0], t[idx]); vel[n, idx, 1] = np.gradient(pos[n, idx, 1], t[idx])
        elif len(idx) == 1:
            vel[n, idx] = 0.0
    rng = np.linalg.norm(np.nan_to_num(pos) - ego[None], axis=-1).astype(np.float32)
    exist = present & (rng <= ROI)
    # ---- detections of this scene
    di = d_rows
    df = np.array([fidx[s] for s in det["sample"][di]], int)
    dxy, dv, ds, dc = det["xyz"][di][:, :2], det["vel"][di], det["score"][di], det["cls"][di].astype(np.int64)
    drad = 0.5 * np.hypot(det["wlh"][di][:, 0], det["wlh"][di][:, 1])
    dets = []
    det_m = np.zeros((N, T), bool); z = np.zeros((N, T, 2), np.float32); vz = np.zeros((N, T, 2), np.float32)
    score = np.zeros((N, T), np.float32); dgt = np.full(len(di), -1)
    zrad = np.zeros((N, T), np.float32)          # v005: radius of the matched detection (partial-view cue)
    M = max(1, int(np.bincount(df[ds >= OCC_MIN], minlength=T).max()) if (ds >= OCC_MIN).any() else 1)
    occ = np.zeros((T, M, 3), np.float32); ov = np.zeros((T, M), bool); self_slot = np.full((N, T), -1, np.int64)
    for f in range(T):
        k = np.where(df == f)[0]
        g = np.where(present[:, f])[0]
        if len(k) and len(g):
            d = np.linalg.norm(pos[g, f][:, None] - dxy[k][None], axis=-1)
            cost = np.where((d <= MATCH) & (fcls[g][:, None] == dc[k][None]), d, 1e6)
            r, c = linear_sum_assignment(cost)
            ok = cost[r, c] < 1e6
            n, j = g[r[ok]], k[c[ok]]
            det_m[n, f] = exist[n, f]; z[n, f] = dxy[j]; vz[n, f] = dv[j]; score[n, f] = ds[j]; dgt[j] = n
            zrad[n, f] = drad[j]
        ko = k[ds[k] >= OCC_MIN]
        occ[f, :len(ko)] = np.c_[dxy[ko], drad[ko]]; ov[f, :len(ko)] = True
        slot = {j: s for s, j in enumerate(ko)}
        for j in k:
            if dgt[j] >= 0 and j in slot:
                self_slot[dgt[j], f] = slot[j]
        dets.append(dict(z=dxy[k].astype(np.float32), vz=dv[k].astype(np.float32), score=ds[k].astype(np.float32),
                         cls=GROUP[dc[k]], fcls=dc[k], rad=drad[k].astype(np.float32), gt=dgt[k]))
    det_m &= exist
    # ---- windows (as data.simulate_detector): first detection .. last exist + AFTER_S
    after = int(round(AFTER_S / max(np.median(np.diff(t)) if T > 1 else 0.5, 1e-3)))
    start = np.full(N, -1); end = np.full(N, -1)
    for n in range(N):
        dd = np.where(det_m[n])[0]
        if len(dd):
            e = np.where(exist[n])[0]
            start[n] = dd[0]; end[n] = min(T - 1, e[-1] + after)
    L = dict(name=sc["name"], T=T, t=t, ego=ego, ego_cs=ego_cs, occ=occ, occ_valid=ov, pos=pos, vel=vel.astype(np.float32),
             pts=pts, self_slot=self_slot, cls=GROUP[fcls], fcls=fcls, rad=rad, exist=exist, rng=rng, det=det_m, z=z, vz=vz,
             score=score, pdet=score.copy(), start=start, end=end, dets=dets, sample=smp, zrad=zrad)
    if sim_det:
        L = simulate_detector(L, after=after, pd_coef=PD_NUSC)
    L = cv_features(L)
    keep = L["start"] >= 0
    for k in ("pos", "vel", "pts", "self_slot", "cls", "fcls", "rad", "exist", "rng", "det", "z", "vz", "score", "pdet",
              "start", "end", "X", "anchor", "valid", "zrad"):
        L[k] = L[k][keep]
    remap = np.full(len(keep), -1); remap[np.where(keep)[0]] = np.arange(keep.sum())
    for D in dets:
        D["gt"] = np.where(D["gt"] >= 0, remap[np.maximum(D["gt"], 0)], -1)
    return L


def scene_city():
    """scene name -> 'boston' or 'singapore' (nuScenes scene / log tables)."""
    tab = os.path.join(os.path.dirname(PREP), "v1.0-trainval")
    lg = {l["token"]: l["location"] for l in json.load(open(os.path.join(tab, "log.json")))}
    return {s["name"]: ("boston" if lg[s["log_token"]].startswith("boston") else "singapore")
            for s in json.load(open(os.path.join(tab, "scene.json")))}


def build_nusc(split, max_logs=None, skip=0, cache_dir=None, sim_det=False, city=None):
    """split: 'train' or 'val' scenes of nuScenes (CenterPoint detections of that split).
    city (v005 G1): keep only the scenes of 'boston' or 'singapore' before skip / max_logs."""
    cache = None
    if cache_dir:
        n = f"{skip}+{max_logs}" if skip else f"{max_logs}"
        cache = os.path.join(cache_dir, f"nusc_{split}_{n}{'_sim' if sim_det else ''}{f'_{city}' if city else ''}.pt")
        if os.path.exists(cache):
            logs = torch.load(cache, weights_only=False)
            if all("zrad" in L for L in logs):
                return [slim(L) for L in logs]
            print(f"  cache {cache} predates v005 fields (zrad): rebuilding", flush=True)
    meta, gt = _load()
    det = dict(np.load(os.path.join(PREP, f"det_{split}.npz")))
    keep = det["score"] >= DET_MIN
    det = {k: v[keep] for k, v in det.items()}
    scenes = [s for s in meta["scenes"] if s["split"] == split]
    if city:
        sc = scene_city()
        scenes = [s for s in scenes if sc[s["name"]] == city]
    scenes = scenes[skip:skip + max_logs] if max_logs else scenes[skip:]
    g_by = _rows_by_sample(gt["sample"]); d_by = _rows_by_sample(det["sample"])
    logs = []
    for i, sc in enumerate(scenes):
        g_rows = np.concatenate([g_by.get(int(s), np.zeros(0, int)) for s in sc["samples"]])
        d_rows = np.concatenate([d_by.get(int(s), np.zeros(0, int)) for s in sc["samples"]])
        logs.append(scene_log(sc, meta, gt, det, g_rows, d_rows, sim_det))
        if (i + 1) % 100 == 0:
            print(f"  nusc {split}: {i + 1}/{len(scenes)} scenes", flush=True)
    if cache:
        os.makedirs(cache_dir, exist_ok=True); torch.save(logs, cache)
    return [slim(L) for L in logs]


def _rows_by_sample(s):
    o = np.argsort(s, kind="stable"); k = s[o]
    cut = np.flatnonzero(np.diff(k)) + 1
    return {int(k[g[0]]): o[g] for g in np.split(np.arange(len(k)), cut)} if len(k) else {}
