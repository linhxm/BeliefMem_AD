"""Bicycle-rack boxes per sample (for the devkit's bike-rack filter in bgm/nusc_amota.py), streamed from the tables.
Writes data/nuscenes/prepared/bikeracks.npz: sample index (meta.pkl order), xyz, wlh, yaw.
  .venv/Scripts/python scripts/nusc_bikeracks.py
"""
import json, os, pickle
import ijson
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
TAB = os.path.join(ROOT, "data", "nuscenes", "v1.0-trainval")
PREP = os.path.join(ROOT, "data", "nuscenes", "prepared")

if __name__ == "__main__":
    cat = {c["token"]: c["name"] for c in json.load(open(os.path.join(TAB, "category.json")))}
    rack_inst = {i["token"] for i in json.load(open(os.path.join(TAB, "instance.json"))) if cat[i["category_token"]] == "static_object.bicycle_rack"}
    meta = pickle.load(open(os.path.join(PREP, "meta.pkl"), "rb"))
    tok_i = {t: i for i, t in enumerate(meta["sample_token"])}
    rows = []
    with open(os.path.join(TAB, "sample_annotation.json"), "rb") as f:
        for a in ijson.items(f, "item", use_float=True):
            if a["instance_token"] in rack_inst and a["sample_token"] in tok_i:
                w, x, y, z = a["rotation"]
                yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                rows.append((tok_i[a["sample_token"]], *a["translation"], *a["size"], yaw))
    r = np.array(rows, float).reshape(-1, 8)
    np.savez(os.path.join(PREP, "bikeracks.npz"), sample=r[:, 0].astype(np.int64), xyz=r[:, 1:4], wlh=r[:, 4:7], yaw=r[:, 7])
    print(f"{len(rack_inst)} rack instances, {len(r)} rack boxes")
