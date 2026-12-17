"""v003 GĐ3b: learned existence trained on Poly-MOT's own tracks, cross-fitted over two random val folds.

Needs runs/v003_D/fold{0,1}/polymot_dump.npz (polymot_prep.py --split val --fold k, then polymot_dump.py).
For each model: train on one fold, score the other, then swap. Writes runs/v003_D/res_<variant>.json for all 150 val
scenes (devkit: scripts/nusc_eval_subset.py --dir runs/v003_D) and proj_metrics.json: AMOTA re-implemented after the
devkit (bgm/nusc_amota.py) with scene-bootstrap CIs of the difference to Poly-MOT.
  .venv/Scripts/python scripts/gd3b.py --threads 12
"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from bgm import trackscore as ts
from bgm import nusc_amota as na
from bgm.data import slim

BASE = os.path.join(ROOT, "runs", "v003_D")
PREP = os.path.join(ROOT, "data", "nuscenes", "prepared")


def gt_raw(scenes, meta, gt):
    """Per scene, per frame: (instance ids, xy, Poly-MOT label, LiDAR + radar points) of the annotated boxes."""
    tok_i = {t: i for i, t in enumerate(meta["sample_token"])}
    o = np.argsort(gt["sample"], kind="stable"); ks = gt["sample"][o]
    cut = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]
    g_by = {int(ks[a]): o[a:b] for a, b in zip(cut[:-1], cut[1:])}
    meta2pm = np.argsort(ts.PM2META)
    out = {}
    for sc in scenes:
        fr = []
        for tok in sc["samples"]:
            g = g_by.get(tok_i[tok], np.zeros(0, int))
            fr.append((gt["inst"][g], gt["xyz"][g, :2].astype(float), meta2pm[gt["cls"][g]], gt["lidar"][g] + gt["radar"][g]))
        out[sc["name"]] = fr
    return out


def racks_by_scene(scenes, meta):
    """Bicycle-rack boxes per scene and frame, [K, 5] (x, y, w, l, yaw), from prepared/bikeracks.npz."""
    b = dict(np.load(os.path.join(PREP, "bikeracks.npz")))
    tok_i = {t: i for i, t in enumerate(meta["sample_token"])}
    rk = np.c_[b["xyz"][:, :2], b["wlh"][:, 0], b["wlh"][:, 1], b["yaw"]]
    return {sc["name"]: [rk[b["sample"] == tok_i[t]] for t in sc["samples"]] for sc in scenes}


def eval_gt(scenes, logs, G, RK):
    """Devkit-valid GT per scene and frame, all classes: (ids, xy, label), after range / point filter and interpolation."""
    out = {}
    for sc in scenes:
        L = logs[sc["name"]]
        empty = {"f": np.zeros(0, int), "tid": np.zeros(0, int), "xy": np.zeros((0, 2)), "label": np.zeros(0, int), "score": np.zeros(0)}
        per_c = na.prepare_scene(L["t"], L["ego"], G[sc["name"]], empty, RK[sc["name"]])
        fr = []
        for f in range(L["T"]):
            ids = np.concatenate([per_c[c][0][f][0] for c in range(7)])
            xy = np.concatenate([per_c[c][0][f][1] for c in range(7)]).reshape(-1, 2)
            lab = np.concatenate([np.full(len(per_c[c][0][f][0]), c) for c in range(7)])
            fr.append((ids, xy, lab))
        out[sc["name"]] = fr
    return out


def tables_for(rows, keep, score, scenes, logs, G, RK):
    prep = []
    for s, sc in enumerate(scenes):
        L = logs[sc["name"]]
        i = np.where(keep & (rows["scene"] == s))[0]
        pred = {"f": rows["f"][i], "tid": rows["tid"][i], "xy": rows["xy"][i], "label": rows["label"][i], "score": score[i]}
        prep.append(na.prepare_scene(L["t"], L["ego"], G[sc["name"]], pred, RK[sc["name"]]))
    return na.scene_tables(prep)


def project_metric(V, scenes, logs, G, RK, rows, n_boot=300, seed=0, ref="Poly-MOT", log=print):
    S = len(scenes)
    T = {}
    for v, (keep, score) in V.items():
        T[v] = tables_for(rows, keep, score, scenes, logs, G, RK)
        log(f"  tables {v}")
    rng = np.random.default_rng(seed); boots = [rng.integers(0, S, S) for _ in range(n_boot)]
    full = np.arange(S)
    ref_p = na.amota(T[ref], full)[0]; ref_b = np.array([na.amota(T[ref], b)[0] for b in boots])
    out = {}
    for v in V:
        p, per_c = na.amota(T[v], full); b = np.array([na.amota(T[v], bb)[0] for bb in boots])
        out[v] = {"AMOTA": [p, *np.percentile(b, [2.5, 97.5])], "per_class": per_c}
        if v != ref:
            out[v]["dAMOTA"] = [p - ref_p, *np.percentile(b - ref_b, [2.5, 97.5])]
    return out


def write_devkit(path, rows, keep, score, scenes):
    res = {t: [] for sc in scenes for t in sc["samples"]}
    for i in np.where(keep)[0]:
        res[rows["sample"][i]].append({
            "sample_token": rows["sample"][i], "translation": [float(x) for x in rows["trans"][i]],
            "size": [float(x) for x in rows["size"][i]], "rotation": [float(x) for x in rows["rot"][i]],
            "velocity": [float(x) for x in rows["vel"][i]], "tracking_id": f"{rows['scene'][i]}_{rows['tid'][i]}",
            "tracking_name": ts.NAMES[rows["label"][i]], "tracking_score": float(score[i])})
    for t in res:
        res[t] = sorted(res[t], key=lambda d: -d["tracking_score"])[:500]
    meta = {"use_camera": False, "use_lidar": True, "use_radar": False, "use_map": False, "use_external": False}
    json.dump({"results": res, "meta": meta}, open(path, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n_boot", type=int, default=300); ap.add_argument("--max_scenes", type=int, default=None, help="smoke test")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    meta = pickle.load(open(os.path.join(PREP, "meta.pkl"), "rb")); gt = dict(np.load(os.path.join(PREP, "gt.npz")))
    logs = {L["name"]: slim(L) for L in torch.load(os.path.join(ROOT, "data", "cache", "nusc_val_150.pt"), weights_only=False)}
    R, S, D, SC = [], [], [], []
    for k in (0, 1):
        d = os.path.join(BASE, f"fold{k}")
        sc = json.load(open(os.path.join(d, "scenes.json")))
        cache = os.path.join(d, "rows.npz")
        if os.path.exists(cache):
            r = dict(np.load(cache))
        else:
            r = ts.build_rows(d, logs, eval_gt(sc, logs, gt_raw(sc, meta, gt), racks_by_scene(sc, meta))); np.savez_compressed(cache, **r)
        Dk = dict(np.load(os.path.join(d, "polymot_dump.npz")))
        if a.max_scenes:
            keep = r["scene"] < a.max_scenes
            r = {kk: v[keep] for kk, v in r.items()}; Dk = {kk: v[keep] for kk, v in Dk.items()}; sc = sc[:a.max_scenes]
        R.append(r); D.append(Dk); SC.append(sc); S.append(ts.to_tracks(r))
        lab = r["y"][r["y"] >= 0]
        log(f"fold {k}: {len(sc)} scenes, {len(r['y'])} rows, {len(lab)} written rows, positive {lab.mean():.3f}, {len(S[-1]['X'])} tracks")
    P = {}
    for name in ts.MODELS:
        P[name] = []
        for k in (0, 1):
            log(f"{name}: train on fold {1 - k}, score fold {k}")
            m = ts.train(name, S[1 - k], epochs=a.epochs, log=log)
            P[name].append(ts.predict(m, S[k], len(R[k]["y"])))
            torch.save(m.state_dict(), os.path.join(BASE, f"fold{k}", f"model_{name}.pt"))
    # ---- merge the two folds (scene index offset by fold 0's scene count)
    off = len(SC[0])
    rows = {k: np.concatenate([D[0][k], D[1][k]]) for k in ("sample", "trans", "size", "rot", "vel", "tid", "label", "score", "tsu", "matched")}
    rows["scene"] = np.r_[D[0]["scene"], D[1]["scene"] + off]
    rows["f"] = np.r_[R[0]["f"], R[1]["f"]]; rows["xy"] = rows["trans"][:, :2].astype(float)
    scenes = SC[0] + SC[1]
    json.dump(scenes, open(os.path.join(BASE, "scenes.json"), "w"))
    out1 = rows["tsu"] <= 1; base = rows["score"]
    p = {n: np.r_[P[n][0], P[n][1]] for n in P}
    V = {"Poly-MOT": (out1, base), "BGM-T": (out1, p["BGM-T"]), "GRU-T": (out1, p["GRU-T"]), "BF-T": (out1, p["BF-T"]),
         "BGM-T-matched": (out1, np.where(rows["matched"], p["BGM-T"], base)),
         "BGM-T-missed": (out1, np.where(rows["matched"], base, p["BGM-T"]))}
    np.savez_compressed(os.path.join(BASE, "scores.npz"), **p)
    for v, (keep, sc) in V.items():
        write_devkit(os.path.join(BASE, f"res_{v}.json"), rows, keep, sc, scenes)
    log("devkit files written")
    M = project_metric(V, scenes, logs, gt_raw(scenes, meta, gt), racks_by_scene(scenes, meta), rows, n_boot=a.n_boot, log=log)
    json.dump(M, open(os.path.join(BASE, "proj_metrics.json"), "w"), indent=1)
    for v, d in M.items():
        s = f"{v:15s} AMOTA {d['AMOTA'][0]:.4f} [{d['AMOTA'][1]:.4f}, {d['AMOTA'][2]:.4f}]"
        if "dAMOTA" in d:
            s += f"   d {d['dAMOTA'][0]:+.4f} [{d['dAMOTA'][1]:+.4f}, {d['dAMOTA'][2]:+.4f}]"
        log(s)
    log("done")
