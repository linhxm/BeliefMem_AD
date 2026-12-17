"""Download what the pipeline needs per AV2 Sensor log from the public S3 bucket:
annotations.feather, city_SE3_egovehicle.feather, map/log_map_archive_*.json, and (with --lidar)
the LiDAR summary lidar_depth.npz built by bgm.lidar. Existing files are skipped.

  PYTHONPATH=src python scripts/fetch_av2.py data/av2 train 300 --lidar
Logs are the first N of data/av2/logs_<split>.txt (or --skip S to start later).
"""
import argparse, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bgm.lidar import BUCKET, build_log

PREFIX = "datasets/av2/sensor"


def _get(url, dst, tries=5):
    for t in range(tries):
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            tmp = dst + ".part"
            open(tmp, "wb").write(data); os.replace(tmp, dst)
            return
        except Exception:
            if t == tries - 1:
                raise


def fetch_log(root, split, log, lidar):
    d = os.path.join(root, split, log); os.makedirs(os.path.join(d, "map"), exist_ok=True)
    for f in ("annotations.feather", "city_SE3_egovehicle.feather"):
        if not os.path.exists(os.path.join(d, f)):
            _get(f"{BUCKET}/{PREFIX}/{split}/{log}/{f}", os.path.join(d, f))
    if not any(n.startswith("log_map_archive_") for n in os.listdir(os.path.join(d, "map"))):
        txt = urllib.request.urlopen(f"{BUCKET}?list-type=2&prefix={PREFIX}/{split}/{log}/map/", timeout=30).read().decode()
        for key in re.findall(r"<Key>([^<]*log_map_archive_[^<]+\.json)</Key>", txt):
            _get(f"{BUCKET}/{key}", os.path.join(d, "map", os.path.basename(key)))
    if lidar:
        build_log(split, log, d, workers=16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("split"); ap.add_argument("n", type=int)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--lidar", action="store_true")
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args()
    logs = [l.strip() for l in open(os.path.join(a.root, f"logs_{a.split}.txt"))][a.skip:a.skip + a.n]
    t0 = time.time()
    with ThreadPoolExecutor(a.parallel) as ex:
        futs = [ex.submit(fetch_log, a.root, a.split, l, a.lidar) for l in logs]
        for i, (l, f) in enumerate(zip(logs, futs)):
            try:
                f.result()
            except Exception as e:
                print("FAIL", a.split, l, e, flush=True)
            if (i + 1) % 25 == 0 or i + 1 == len(logs):
                print(f"{a.split}: {i + 1}/{len(logs)} logs ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
