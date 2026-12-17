"""nuScenes v1.0-trainval metadata + CenterPoint detections -> compact arrays (v003 GĐ0).

Streams the large JSON tables (ijson), so it runs in a few hundred MB of RAM.
Keeps key frames only (2 Hz, the tracking benchmark rate) and the 7 nuScenes tracking classes.

  python scripts/nusc_prepare.py            # writes data/nuscenes/prepared/{meta.pkl, gt.npz, det_train.npz, det_val.npz}

meta.pkl : scenes (name, token, split, sample tokens in time order), per sample: timestamp, ego pose (xyz, quat)
gt.npz   : one row per annotation (tracking classes): sample index, instance index, xyz, size (w,l,h), yaw,
           num_lidar_pts, num_radar_pts, visibility level, class
det_*.npz: one row per detection: sample index, xyz, size, yaw, velocity xy, score, class
Splits: a scene is train / val when its samples appear in the CenterPoint train / val detection file.
"""
import json, os, pickle, sys, time
import numpy as np
import ijson

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "nuscenes")
META = os.path.join(ROOT, "v1.0-trainval")
OUT = os.path.join(ROOT, "prepared")
DET = {"train": "infos_train_10sweeps_withvelo_filter_True.json", "val": "infos_val_10sweeps_withvelo_filter_True.json"}
TRACK_CLASSES = ["car", "truck", "bus", "trailer", "pedestrian", "motorcycle", "bicycle"]
CID = {c: i for i, c in enumerate(TRACK_CLASSES)}


def category_to_tracking(name):
    """nuScenes devkit mapping from annotation category to tracking class (None = not tracked)."""
    m = {"vehicle.bicycle": "bicycle", "vehicle.bus.bendy": "bus", "vehicle.bus.rigid": "bus", "vehicle.car": "car",
         "vehicle.motorcycle": "motorcycle", "human.pedestrian.adult": "pedestrian", "human.pedestrian.child": "pedestrian",
         "human.pedestrian.construction_worker": "pedestrian", "human.pedestrian.police_officer": "pedestrian",
         "vehicle.trailer": "trailer", "vehicle.truck": "truck"}
    return m.get(name)


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def stream(path, prefix="item"):
    with open(path, "rb") as f:
        yield from ijson.items(f, prefix, use_float=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    scenes = json.load(open(os.path.join(META, "scene.json")))
    samples = json.load(open(os.path.join(META, "sample.json")))
    sidx = {s["token"]: i for i, s in enumerate(samples)}
    log(f"{len(scenes)} scenes, {len(samples)} samples")
    # key-frame LIDAR_TOP sample_data -> ego pose token
    pose_tok = {}
    for sd in stream(os.path.join(META, "sample_data.json")):
        if sd["is_key_frame"] and sd["filename"].startswith("samples/LIDAR_TOP/"):
            pose_tok[sd["ego_pose_token"]] = sidx[sd["sample_token"]]
    log(f"key-frame LiDAR sample_data: {len(pose_tok)}")
    ego = np.full((len(samples), 7), np.nan)
    for ep in stream(os.path.join(META, "ego_pose.json")):
        i = pose_tok.get(ep["token"])
        if i is not None:
            ego[i] = ep["translation"] + ep["rotation"]
    log(f"ego poses: {np.isfinite(ego[:, 0]).sum()}")
    # categories -> tracking classes
    cat = {c["token"]: category_to_tracking(c["name"]) for c in json.load(open(os.path.join(META, "category.json")))}
    inst = {i["token"]: cat[i["category_token"]] for i in json.load(open(os.path.join(META, "instance.json")))}
    vis = {v["token"]: int(v["level"].split("-")[-1]) if "-" in v["level"] else 0
           for v in json.load(open(os.path.join(META, "visibility.json")))}          # 'v80-100' -> 100 (upper bound)
    iidx = {}
    rows = []
    for a in stream(os.path.join(META, "sample_annotation.json")):
        c = inst[a["instance_token"]]
        if c is None:
            continue
        ii = iidx.setdefault(a["instance_token"], len(iidx))
        rows.append((sidx[a["sample_token"]], ii, *a["translation"], *a["size"], yaw(a["rotation"]),
                     a["num_lidar_pts"], a["num_radar_pts"], vis.get(a["visibility_token"], 0), CID[c]))
    g = np.array(rows, dtype=np.float64)
    np.savez_compressed(os.path.join(OUT, "gt.npz"), sample=g[:, 0].astype(np.int32), inst=g[:, 1].astype(np.int32),
                        xyz=g[:, 2:5].astype(np.float32), wlh=g[:, 5:8].astype(np.float32), yaw=g[:, 8].astype(np.float32),
                        lidar=g[:, 9].astype(np.int32), radar=g[:, 10].astype(np.int32), vis=g[:, 11].astype(np.int8),
                        cls=g[:, 12].astype(np.int8))
    log(f"annotations (tracking classes): {len(g)}, instances {len(iidx)}")
    split_of_sample = np.full(len(samples), -1, np.int8)
    for k, (split, fn) in enumerate(DET.items()):
        rows = []
        for tok, dets in ijson.kvitems(open(os.path.join(ROOT, "centerpoint", fn), "rb"), "results", use_float=True):
            i = sidx[tok]; split_of_sample[i] = k
            for d in dets:
                c = CID.get(d["detection_name"])
                if c is not None:
                    rows.append((i, *d["translation"], *d["size"], yaw(d["rotation"]), *d["velocity"][:2],
                                 d["detection_score"], c))
        r = np.array(rows, dtype=np.float64)
        np.savez_compressed(os.path.join(OUT, f"det_{split}.npz"), sample=r[:, 0].astype(np.int32),
                            xyz=r[:, 1:4].astype(np.float32), wlh=r[:, 4:7].astype(np.float32), yaw=r[:, 7].astype(np.float32),
                            vel=r[:, 8:10].astype(np.float32), score=r[:, 10].astype(np.float32), cls=r[:, 11].astype(np.int8))
        log(f"detections {split}: {len(r)} (tracking classes)")
    # scenes in time order
    out_scenes = []
    for sc in scenes:
        toks, t = [], sc["first_sample_token"]
        while t:
            toks.append(sidx[t]); t = samples[sidx[t]]["next"]
        sp = {split_of_sample[i] for i in toks}
        split = {0: "train", 1: "val"}.get(sp.pop(), "none") if len(sp) == 1 else "mixed"
        out_scenes.append(dict(name=sc["name"], token=sc["token"], split=split, samples=np.array(toks, np.int32)))
    meta = dict(scenes=out_scenes, sample_token=[s["token"] for s in samples],
                timestamp=np.array([s["timestamp"] for s in samples], np.int64), ego=ego.astype(np.float64),
                classes=TRACK_CLASSES, instance_token=list(iidx))
    pickle.dump(meta, open(os.path.join(OUT, "meta.pkl"), "wb"))
    n = {s: sum(sc["split"] == s for sc in out_scenes) for s in ("train", "val", "mixed", "none")}
    log(f"scenes per split: {n}")


if __name__ == "__main__":
    main()
