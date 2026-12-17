"""v003 GĐ3: run Poly-MOT (third_party/Poly-MOT, published config, tracker untouched) and dump every live track per frame.

Poly-MOT's punish_num only limits which unmatched tracks are written out; association, motion and track death do not
depend on it. So one run that records all active tracks (with time since update and the raw matched detection) holds
the published output (rows with tsu <= 1, same scores) and everything the re-scoring variants need.
Runs in the bm-nusc env (Python 3.8): workers take disjoint blocks of scenes.
  D:/anaconda3/envs/bm-nusc/python.exe scripts/polymot_dump.py --dir runs/v003_C --workers 4
Output: <dir>/polymot_dump.npz (one row per (frame, live track)).
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PM = os.path.join(ROOT, "third_party", "Poly-MOT")
FIELDS = ("sample", "scene", "tid", "label", "trans", "size", "rot", "vel", "score", "tsu", "matched",
          "det_xy", "det_v", "det_score")


def worker(args):
    k, scene_ids, dirn = args
    sys.path.insert(0, PM)
    import yaml
    import tracking.nusc_trajectory as ntr
    from dataloader.nusc_loader import NuScenesloader
    from tracking.nusc_tracker import Tracker

    # remember the raw detection used at each frame (birth or update); the tracker itself is unchanged
    _init, _upd = ntr.Trajectory.__init__, ntr.Trajectory.state_update

    def init(self, timestamp, config, track_id, det_infos):
        _init(self, timestamp, config, track_id, det_infos); self.dets = {timestamp: det_infos}

    def upd(self, timestamp, det=None):
        _upd(self, timestamp, det)
        if det is not None:
            self.dets[timestamp] = det
    ntr.Trajectory.__init__, ntr.Trajectory.state_update = init, upd

    sys.stdout = open(os.path.join(dirn, f"polymot_dump_w{k}.log"), "w")   # the loader prints one line per frame
    scenes = json.load(open(os.path.join(dirn, "scenes.json")))
    dets = json.load(open(os.path.join(dirn, "dets.json")))
    toks = [t for i in scene_ids for t in scenes[i]["samples"]]
    tmp = os.path.join(dirn, f"dets_w{k}.json")
    json.dump({"results": {t: dets["results"][t] for t in toks}, "meta": dets["meta"]}, open(tmp, "w"))
    first = os.path.join(dirn, f"dets_w{k}_first.json")
    json.dump([scenes[i]["samples"][0] for i in scene_ids], open(first, "w"))
    del dets
    tok2scene = {t: i for i in scene_ids for t in scenes[i]["samples"]}
    cfg = yaml.load(open(os.path.join(PM, "config", "nusc_config.yaml")), Loader=yaml.Loader)
    loader = NuScenesloader(tmp, first, cfg)
    tracker = Tracker(config=cfg)
    rows = {f: [] for f in FIELDS}
    for item in range(len(loader)):
        fd = loader[item]
        tracker.tracking(fd)
        fid, tok = fd["frame_id"], fd["sample_token"]
        for tid, tra in tracker.active_tras.items():
            obj = tra[fid]
            matched = obj.update_infos is not None
            box = obj.update_box if matched else obj.predict_box
            d = tra.dets.get(fid)
            rows["sample"].append(tok); rows["scene"].append(tok2scene[tok]); rows["tid"].append(int(tid))
            rows["label"].append(int(tra.class_label)); rows["trans"].append(list(box.center))
            rows["size"].append(list(box.wlh)); rows["rot"].append(list(box.orientation.elements))
            rows["vel"].append(list(box.velocity[:2])); rows["score"].append(float(box.score))
            rows["tsu"].append(int(tra.life_management.time_since_update)); rows["matched"].append(matched)
            if d is not None:
                a = d["np_array"]
                rows["det_xy"].append([a[0], a[1]]); rows["det_v"].append([a[6], a[7]]); rows["det_score"].append(a[-2])
            else:
                rows["det_xy"].append([np.nan, np.nan]); rows["det_v"].append([np.nan, np.nan]); rows["det_score"].append(np.nan)
    os.remove(tmp); os.remove(first)
    return {f: np.array(v) for f, v in rows.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_scenes", type=int, default=None, help="smoke test: first N scenes only")
    a = ap.parse_args()
    dirn = os.path.abspath(a.dir)
    n = len(json.load(open(os.path.join(dirn, "scenes.json"))))
    n = min(n, a.max_scenes or n)
    blocks = [list(b) for b in np.array_split(np.arange(n), a.workers)]
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        parts = pool.map(worker, [(k, [int(i) for i in b], dirn) for k, b in enumerate(blocks)])
    out = {f: np.concatenate([p[f] for p in parts]) for f in FIELDS}
    out["sample"] = out["sample"].astype("U32")
    np.savez_compressed(os.path.join(dirn, "polymot_dump.npz" if n == len(json.load(open(os.path.join(dirn, "scenes.json")))) else "polymot_dump_smoke.npz"), **out)
    m = out["matched"]
    print(f"{n} scenes, {len(m)} rows ({m.sum()} matched, {(out['tsu'] == 1).sum()} tsu=1), {time.time() - t0:.0f}s")
    assert (m == (out["tsu"] == 0)).all(), "matched rows should be exactly the rows with tsu = 0"
