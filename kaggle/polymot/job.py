"""v003 GĐ1: reproduce Poly-MOT on nuScenes val with CenterPoint detections (Kaggle CPU kernel, Internet ON).

Inputs (private dataset linhxm/beliefmem-nusc): v1.0-trainval_meta.tgz, centerpoint_val.zip, scene_order.json.
Steps: install devkit -> clone Poly-MOT -> extract metadata -> order detections by scene / time (what Poly-MOT's
first_frame.py and reorder_detection.py do, without loading the NuScenes object twice) -> track -> official eval.
Output: /kaggle/working/polymot/{results.json, eval/metrics_summary.json, log}.
"""
import glob, json, os, subprocess, sys, tarfile, time, zipfile

t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
sh = lambda c: subprocess.run(c, shell=True, check=True)

# The devkit tracking eval needs motmetrics 1.1.3 with pandas < 2, which has no wheels for Kaggle's Python 3.13:
# run Poly-MOT and the eval in a separate Python 3.8 environment built with uv (same versions as the local conda env).
sh(f"{sys.executable} -m pip install -q uv")
sh("uv venv -q -p 3.8 /tmp/py38")
sh("uv pip install -q -p /tmp/py38/bin/python nuscenes-devkit==1.1.11 motmetrics==1.1.3 'pandas<2' 'numpy<1.24' "
   "numba lap pyyaml sympy shapely pyquaternion tqdm")
PY38 = "/tmp/py38/bin/python"
log("deps installed: " + subprocess.run(f"{PY38} --version", shell=True, capture_output=True, text=True).stdout.strip())
sh("git clone -q --depth 1 https://github.com/lixiaoyu2000/Poly-MOT /tmp/Poly-MOT")
log("Poly-MOT cloned: " + subprocess.run("git -C /tmp/Poly-MOT log -1 --format=%H", shell=True, capture_output=True, text=True).stdout.strip())
# Upstream bug with --process > 1: workers write "<temp_result>0.json" but the merge reads "<temp_result>/0.json".
# One-line path fix; the tracker itself is untouched.
src = open("/tmp/Poly-MOT/test.py").read()
bad = 'json.dump(result, open(result_path + str(token) + ".json", "w"))'
assert src.count(bad) == 1
open("/tmp/Poly-MOT/test.py", "w").write(src.replace(bad, 'json.dump(result, open(os.path.join(result_path, str(token) + ".json"), "w"))'))

find = lambda name: glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]
os.makedirs("/tmp/nuscenes", exist_ok=True)
tarfile.open(find("v1.0-trainval_meta.tgz")).extractall("/tmp/nuscenes")
log("metadata extracted: " + str(os.listdir("/tmp/nuscenes")))

order = json.load(open(find("scene_order.json")))["val"]
# Kaggle unpacks uploaded .zip files into the dataset, so look for the JSON itself first
js = glob.glob("/kaggle/input/**/centerpoint_val.json", recursive=True)
det = json.load(open(js[0])) if js else json.load(zipfile.ZipFile(find("centerpoint_val.zip")).open("centerpoint_val.json"))
toks = [t for sc in order for t in sc]
assert len(toks) == 6019 and set(toks) == set(det["results"]), "val sample tokens do not match the detection file"
os.makedirs("/tmp/pm", exist_ok=True)
json.dump({"results": {t: det["results"][t] for t in toks}, "meta": det["meta"]}, open("/tmp/pm/val_centerpoint.json", "w"))
json.dump([sc[0] for sc in order], open("/tmp/pm/first_token.json", "w"))
del det
log(f"ordered detections written: {len(order)} scenes, {len(toks)} samples")

out = "/kaggle/working/polymot"
os.makedirs(out + "/eval", exist_ok=True)
cmd = (f"cd /tmp/Poly-MOT && {PY38} test.py --process 4 --nusc_path /tmp/nuscenes "
       f"--detection_path /tmp/pm/val_centerpoint.json --first_token_path /tmp/pm/first_token.json "
       f"--result_path {out} --eval_path {out}/eval/ 2>&1 | grep -v 'Running:' | tail -80")
sh(cmd)
log("done")
s = json.load(open(f"{out}/eval/metrics_summary.json"))
print({k: s[k] for k in ("amota", "amotp", "recall", "motar", "mota", "ids", "frag", "tp", "fp", "fn") if k in s}, flush=True)
