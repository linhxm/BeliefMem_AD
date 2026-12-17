"""v003 GĐ3a: learned existence on Poly-MOT's tracks (association, motion and output boxes stay Poly-MOT's).

Reads <dir>/polymot_dump.npz (scripts/polymot_dump.py). For each memory model, replays the model causally on
Poly-MOT's tracks: a track is born, updated with its raw matched detection, missed, and dropped exactly when
Poly-MOT does so; the model keeps its own position belief only to get visibility / P_D, and yields r_t.
Scores: frames with a detection keep the detection score (as Poly-MOT); missed frames get r_t x the track's last
detection score. Variants '-1' write missed frames with tsu <= 1 (as Poly-MOT's punish_num = 1), '-all' every live track.
Writes <dir>/res_<variant>.json (devkit format) and <dir>/proj_metrics.json (project AMOTA / HOTA / Kept@occ with
scene bootstrap CIs vs Poly-MOT; GT = every annotated object in the ROI, including ones without LiDAR points).
  .venv/Scripts/python scripts/polymot_bgm.py --dir runs/v003_C --src v003_A --cache nusc_train_600+100.pt
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from bgm.models import build
from bgm.data import slim
from bgm.tracker import Tracker
from bgm import track_metrics as tm

NAMES = ["bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck"]   # Poly-MOT class labels
PM2G = np.array([2, 0, 0, 2, 1, 0, 0])            # -> model groups: vehicle, pedestrian, two-wheeler
MODELS = ["BGM-motionNoCtx", "BF-Const", "KF-Decay"]


@torch.no_grad()
def replay(m, L, R):
    """r_t for every row of one scene. R: dict of row arrays with 'f' (frame index in L)."""
    tr = Tracker(m); tr._lanes = None
    r_row = np.full(len(R["f"]), np.nan)
    T_ = None
    for f in range(L["T"]):
        idx = np.where(R["f"] == f)[0]
        row_of = {int(t): i for t, i in zip(R["tid"][idx], idx)}
        if T_ is not None and len(T_["cls"]):
            alive = np.array([int(t) in row_of for t in T_["id"]])
            T_ = Tracker._select(T_, np.where(alive)[0]) if not alive.all() else T_
        if T_ is not None and len(T_["cls"]):
            N = len(T_["cls"])
            j = np.array([row_of[int(t)] for t in T_["id"]])
            o = tr._frame_obs(L, f, T_, T_["pos"]); o["dt"] = torch.full((N,), float(L["t"][f] - L["t"][f - 1]))
            Sp, A = m.predict(T_["S"], o, first=False)
            d = R["matched"][j]
            z = np.where(d[:, None], R["det_xy"][j], 0.0).astype(np.float32)
            o.update(det=torch.as_tensor(d), z=torch.as_tensor(z) - T_["origin"] * torch.as_tensor(d[:, None]),
                     vz=torch.as_tensor(np.where(d[:, None], R["det_v"][j], 0.0).astype(np.float32)),
                     score=torch.as_tensor(np.where(d, R["det_score"][j], 0.0).astype(np.float32)))
            T_["S"], out = m.update(Sp, A, o, first=False)
            T_["pos"] = (out["mu"] + T_["origin"]).numpy()
            r_row[j] = out["r"].clamp(1e-4, 1 - 1e-4).numpy()
        known = set() if T_ is None else {int(t) for t in T_["id"]}
        new = np.array([i for i in idx if int(R["tid"][i]) not in known], int)
        if len(new):
            assert R["matched"][new].all(), "Poly-MOT births a track only from a detection"
            n = len(new)
            B_ = dict(cls=torch.as_tensor(PM2G[R["label"][new]]), origin=torch.as_tensor(R["det_xy"][new].astype(np.float32)),
                      rad=torch.as_tensor((0.5 * np.hypot(R["size"][new, 0], R["size"][new, 1])).astype(np.float32)))
            vz = torch.as_tensor(R["det_v"][new].astype(np.float32)); sc = torch.as_tensor(R["det_score"][new].astype(np.float32))
            S0 = m.init_state(torch.zeros(n, 2), vz, sc, B_["cls"])
            o = tr._frame_obs(L, f, B_, R["det_xy"][new])
            o.update(dt=torch.full((n,), 0.5), det=torch.ones(n, dtype=torch.bool), z=torch.zeros(n, 2), vz=vz, score=sc)
            S1, out = m.step(S0, o, first=True)
            nb = dict(S=S1, cls=B_["cls"], origin=B_["origin"], rad=B_["rad"], id=R["tid"][new].copy(),
                      pos=(out["mu"] + B_["origin"]).numpy())
            r_row[new] = out["r"].clamp(1e-4, 1 - 1e-4).numpy()
            T_ = nb if T_ is None or not len(T_["cls"]) else Tracker._concat(T_, nb)
    assert not np.isnan(r_row).any()
    return r_row


def last_det_score(R):
    """Score of the most recent matched detection of each row's track (rows of one scene)."""
    out = np.zeros(len(R["f"]))
    for t in np.unique(R["tid"]):
        i = np.where(R["tid"] == t)[0]; i = i[np.argsort(R["f"][i])]
        s = R["det_score"][i]
        k = np.maximum.accumulate(np.where(R["matched"][i], np.arange(len(i)), 0))
        out[i] = s[k]
    return out


def write_devkit(path, D, scenes, keep, score):
    res = {t: [] for sc in scenes for t in sc["samples"]}
    for i in np.where(keep)[0]:
        res[D["sample"][i]].append({
            "sample_token": D["sample"][i], "translation": [float(x) for x in D["trans"][i]],
            "size": [float(x) for x in D["size"][i]], "rotation": [float(x) for x in D["rot"][i]],
            "velocity": [float(x) for x in D["vel"][i]], "tracking_id": str(int(D["tid"][i])),
            "tracking_name": NAMES[D["label"][i]], "tracking_score": float(score[i])})
    for t in res:                                   # same rule as Poly-MOT's test.py: top 500 by score
        res[t] = sorted(res[t], key=lambda d: -d["tracking_score"])[:500]
    meta = {"use_camera": False, "use_lidar": True, "use_radar": False, "use_map": False, "use_external": False}
    json.dump({"results": res, "meta": meta}, open(path, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--src", default="v003_A")
    ap.add_argument("--cache", default="nusc_train_600+100.pt"); ap.add_argument("--n_boot", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    scenes = json.load(open(os.path.join(a.dir, "scenes.json")))
    logs = [slim(L) for L in torch.load(os.path.join(ROOT, "data", "cache", a.cache), weights_only=False)]
    assert [L["name"] for L in logs] == [s["name"] for s in scenes], "cached logs and Poly-MOT scenes differ"
    D = dict(np.load(os.path.join(a.dir, "polymot_dump.npz")))
    tok_f = {t: f for sc in scenes for f, t in enumerate(sc["samples"])}
    D["f"] = np.array([tok_f[t] for t in D["sample"]])
    by_scene = [np.where(D["scene"] == i)[0] for i in range(len(scenes))]
    s_last = np.zeros(len(D["f"]))
    for idx in by_scene:
        s_last[idx] = last_det_score({k: v[idx] for k, v in D.items()})
    # ---- variants: (rows kept, score)
    V = {"Poly-MOT": (D["tsu"] <= 1, D["score"]), "Poly-MOT-all": (np.ones(len(D["f"]), bool), D["score"])}
    r_all = {}
    for name in MODELS:
        m = build(name, logs[0]["X"].shape[-1])
        m.load_state_dict(torch.load(os.path.join(ROOT, "runs", a.src, f"model_{name}_s0.pt"), weights_only=True))
        m.eval()
        r = np.zeros(len(D["f"]))
        for L, idx in zip(logs, by_scene):
            r[idx] = replay(m, L, {k: v[idx] for k, v in D.items()})
        r_all[name] = r
        sc = np.where(D["matched"], D["score"], r * s_last)
        V[f"{name}-1"] = (D["tsu"] <= 1, sc); V[f"{name}-all"] = (np.ones(len(D["f"]), bool), sc)
        print(f"{name}: replayed ({time.time() - t0:.0f}s); mean r on missed rows tsu=1: "
              f"{r[D['tsu'] == 1].mean():.3f}, tsu>=4: {r[D['tsu'] >= 4].mean():.3f}", flush=True)
    np.savez_compressed(os.path.join(a.dir, "polymot_dump_r.npz"), **r_all)
    # sanity: matched rows have the same score in every variant
    for v, (keep, sc) in V.items():
        assert np.allclose(sc[D["matched"]], D["score"][D["matched"]])
        write_devkit(os.path.join(a.dir, f"res_{v}.json"), D, scenes, keep, sc)
    print(f"devkit files written ({time.time() - t0:.0f}s)", flush=True)
    # ---- project metrics with scene bootstrap
    tm.GAP = 2                                      # occlusion gap >= 1 s at 2 Hz
    per_log = {v: [] for v in V}
    for L, idx in zip(logs, by_scene):
        for v, (keep, sc) in V.items():
            i = idx[keep[idx]]
            outs = []
            for f in range(L["T"]):
                j = i[D["f"][i] == f]
                outs.append(dict(id=D["tid"][j], pos=D["trans"][j, :2], score=sc[j], cls=PM2G[D["label"][j]]) if len(j) else None)
            per_log[v].append(tm.eval_log(L, outs))
    B = tm.bootstrap(per_log, list(V), "Poly-MOT", n_boot=a.n_boot)
    json.dump({v: {k: [float(x) for x in t] for k, t in d.items()} for v, d in B.items()},
              open(os.path.join(a.dir, "proj_metrics.json"), "w"), indent=1)
    keys = ["AMOTA", "HOTA", "AssA", "MOTA", "IDSW", "Kept_occ", "ReID_occ"]
    print("variant | " + " | ".join(keys))
    for v in V:
        cells = []
        for k in keys:
            p = B[v][k][0]
            cells.append(f"{p:.4f}" + (f" ({B[v][k + '_diff'][0]:+.4f} [{B[v][k + '_diff'][1]:+.4f},{B[v][k + '_diff'][2]:+.4f}])"
                                       if v != "Poly-MOT" else ""))
        print(v + " | " + " | ".join(cells))
    print(f"done ({time.time() - t0:.0f}s)")
