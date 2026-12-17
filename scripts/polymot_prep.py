"""v003 GĐ3: CenterPoint detections of a block of nuScenes scenes, in the order Poly-MOT needs (scene by scene, time order).

Same scene list and order as bgm.nusc.build_nusc(split, n, skip), so the output lines up with the cached logs.
Streams the large CenterPoint JSON (ijson). Writes <out>/dets.json ({"results", "meta"}), first_token.json, scenes.json.
  .venv/Scripts/python scripts/polymot_prep.py --split train --skip 600 --n 100 --out runs/v003_C
"""
import argparse, json, os, pickle
import ijson
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
NUSC = os.path.join(ROOT, "data", "nuscenes")
FILES = {"train": "infos_train_10sweeps_withvelo_filter_True.json", "val": "infos_val_10sweeps_withvelo_filter_True.json"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train"); ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=None,
                    help="random scene fold k of --n_folds (seed --seed) of the selected scenes, instead of the whole block")
    ap.add_argument("--n_folds", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meta = pickle.load(open(os.path.join(NUSC, "prepared", "meta.pkl"), "rb"))
    scenes = [s for s in meta["scenes"] if s["split"] == a.split]
    scenes = scenes[a.skip:a.skip + a.n] if a.n else scenes[a.skip:]
    if a.fold is not None:      # scene order follows time / place, so folds are drawn at random (kept in original order)
        perm = np.random.default_rng(a.seed).permutation(len(scenes))
        scenes = [scenes[i] for i in sorted(perm[a.fold::a.n_folds])]
    order = [[meta["sample_token"][i] for i in sc["samples"]] for sc in scenes]
    want = {t for sc in order for t in sc}
    res, det_meta = {}, None
    with open(os.path.join(NUSC, "centerpoint", FILES[a.split]), "rb") as f:
        for tok, dets in ijson.kvitems(f, "results", use_float=True):
            if tok in want:
                res[tok] = dets
    with open(os.path.join(NUSC, "centerpoint", FILES[a.split]), "rb") as f:
        det_meta = next(ijson.items(f, "meta", use_float=True))
    missing = want - set(res)
    assert not missing, f"{len(missing)} samples without detections"
    os.makedirs(a.out, exist_ok=True)
    json.dump({"results": {t: res[t] for sc in order for t in sc}, "meta": det_meta}, open(os.path.join(a.out, "dets.json"), "w"))
    json.dump([sc[0] for sc in order], open(os.path.join(a.out, "first_token.json"), "w"))
    json.dump([{"name": s["name"], "token": s["token"], "samples": o} for s, o in zip(scenes, order)],
              open(os.path.join(a.out, "scenes.json"), "w"))
    print(f"{len(scenes)} scenes, {len(want)} samples, {sum(len(v) for v in res.values())} detections -> {a.out}")
