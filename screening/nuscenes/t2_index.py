"""T2: index of LIDAR_TOP key frames (sample token -> file, ego pose, sensor calibration), streamed record by record
so the 1.3 GB sample_data.json and 0.6 GB ego_pose.json are never loaded whole. Output: data/cache/lidar_index.pkl."""
import json, pickle
NU = "data/nuscenes/v1.0-trainval/"


def records(path):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not buf and s in ("[", "]"):               # the file's own brackets, not an array inside a record
                continue
            buf.append(s)
            if s in ("}", "},"):
                yield json.loads("".join(buf).rstrip(","))
                buf = []


kf = {}
for d in records(NU + "sample_data.json"):
    if d["is_key_frame"] and d["filename"].startswith("samples/LIDAR_TOP/"):
        kf[d["sample_token"]] = (d["filename"], d["ego_pose_token"], d["calibrated_sensor_token"])
print("LIDAR_TOP key frames", len(kf), flush=True)
need = {v[1] for v in kf.values()}
ep = {d["token"]: (d["translation"], d["rotation"]) for d in records(NU + "ego_pose.json") if d["token"] in need}
cs = {d["token"]: (d["translation"], d["rotation"]) for d in json.load(open(NU + "calibrated_sensor.json"))}
out = {s: dict(file=f, ego=ep[e], cs=cs[c]) for s, (f, e, c) in kf.items()}
print("ego poses found", len(ep), "/", len(need))
pickle.dump(out, open("data/cache/lidar_index.pkl", "wb"))
