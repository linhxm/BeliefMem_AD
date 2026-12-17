"""Official nuScenes tracking eval (devkit 1.1.11, bm-nusc env) on a custom block of scenes (v003 GĐ3 dev).

The devkit only knows the official splits: the scene list of <dir>/scenes.json is swapped in as the 'train' split
(the two loader modules that look splits up), and the NuScenes tables are loaded once for all result files.
  D:/anaconda3/envs/bm-nusc/python.exe scripts/nusc_eval_subset.py --dir runs/v003_C --variants Poly-MOT BGM-motionNoCtx-1
Reads <dir>/res_<variant>.json, writes <dir>/eval_<variant>/metrics_summary.json and prints the main numbers.
"""
import argparse, json, os, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--variants", nargs="+", required=True)
    a = ap.parse_args()
    import nuscenes.eval.common.loaders as cl
    import nuscenes.eval.tracking.loaders as tl
    import nuscenes.eval.tracking.evaluate as te
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    names = [s["name"] for s in json.load(open(os.path.join(a.dir, "scenes.json")))]
    split = lambda verbose=False: {"train": names}
    cl.create_splits_scenes = tl.create_splits_scenes = split
    t0 = time.time()
    nusc = NuScenes(version="v1.0-trainval", dataroot=os.path.join(ROOT, "data", "nuscenes"), verbose=False)
    te.NuScenes = lambda **kw: nusc
    print(f"tables loaded ({time.time() - t0:.0f}s)", flush=True)
    for v in a.variants:
        out = os.path.join(a.dir, f"eval_{v}")
        os.makedirs(out, exist_ok=True)
        ev = te.TrackingEval(config=config_factory("tracking_nips_2019"), result_path=os.path.join(a.dir, f"res_{v}.json"),
                             eval_set="train", output_dir=out, verbose=False, nusc_version="v1.0-trainval",
                             nusc_dataroot=os.path.join(ROOT, "data", "nuscenes"))
        s = ev.main(render_curves=False)
        keep = {k: s[k] for k in ("amota", "amotp", "recall", "motar", "mota", "ids", "frag", "tp", "fp", "fn")}
        print(v, json.dumps({k: round(float(x), 4) for k, x in keep.items()}),
              json.dumps({c: round(float(x), 4) for c, x in s["label_metrics"]["amota"].items()}), f"({time.time() - t0:.0f}s)", flush=True)
