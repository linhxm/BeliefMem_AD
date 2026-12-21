"""B2: zero-point (unobservable) GT boxes in nuScenes val that belong to an object seen before."""
import json, pickle, numpy as np
from collections import defaultdict
R = "data/nuscenes/v1.0-trainval/"
meta = pickle.load(open("data/nuscenes/prepared/meta.pkl", "rb"))
val = [s for s in meta["scenes"] if s["split"] == "val"]
samples = {x["token"]: x for x in json.load(open(R + "sample.json"))}
cat = {c["token"]: c["name"] for c in json.load(open(R + "category.json"))}
inst = {i["token"]: cat[i["category_token"]] for i in json.load(open(R + "instance.json"))}
ann = defaultdict(list)
for a in json.load(open(R + "sample_annotation.json")):
    ann[a["sample_token"]].append(a)
def cls(n):
    if n.startswith("vehicle.bicycle") or n.startswith("vehicle.motorcycle"): return "two-wheeler"
    if n.startswith("vehicle"): return "vehicle"
    if n.startswith("human"): return "pedestrian"
    return None
tot = zp = zp_seen = 0; gaps = []; by_cls = defaultdict(int); tracks_with_gap = set(); tracks = set()
for s in val:
    toks = [meta["sample_token"][i] for i in s["samples"]]; ts = [samples[t]["timestamp"] / 1e6 for t in toks]
    last_seen = {}; open_gap = {}
    for t, tt in zip(toks, ts):
        for a in ann[t]:
            c = cls(inst[a["instance_token"]])
            if c is None: continue
            k = a["instance_token"]; tracks.add(k); tot += 1
            pts = a["num_lidar_pts"] + a["num_radar_pts"]
            if pts > 0:
                if k in open_gap:
                    gaps.append(tt - open_gap.pop(k))
                last_seen[k] = tt
            else:
                zp += 1
                if k in last_seen:
                    zp_seen += 1; by_cls[c] += 1; tracks_with_gap.add(k)
                    open_gap.setdefault(k, last_seen[k])
    for k, t0 in open_gap.items():
        gaps.append(ts[-1] - t0)
dur = []  # time since last seen for each zero-point-after-seen box
for s in val:
    toks = [meta["sample_token"][i] for i in s["samples"]]; last = {}
    for t in toks:
        tt = samples[t]["timestamp"] / 1e6
        for a in ann[t]:
            if cls(inst[a["instance_token"]]) is None: continue
            k = a["instance_token"]
            if a["num_lidar_pts"] + a["num_radar_pts"] > 0: last[k] = tt
            elif k in last: dur.append(tt - last[k])
dur = np.array(dur)
print(f"val scenes {len(val)}; boxes (veh/ped/2w) {tot}; zero-point {zp} ({zp/tot:.1%}); zero-point after seen {zp_seen}")
print("by class:", dict(by_cls))
print(f"tracks {len(tracks)}; with a seen-then-hidden gap {len(tracks_with_gap)} ({len(tracks_with_gap)/len(tracks):.1%})")
for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 99)):
    print(f"  hidden {lo}-{hi} s: {((dur > lo) & (dur <= hi)).sum()} boxes")
g = np.array(gaps); print(f"gaps: n={len(g)}, median {np.median(g):.1f} s, >2 s {np.mean(g > 2):.0%}")
