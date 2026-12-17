"""LiDAR -> per-frame polar first-hit depth maps (v002).

For each sweep (ego frame), keep obstacle points (0.3 m <= z <= 3.0 m, 2.5 m <= range <= 100 m)
and record, per azimuth bin (720 bins = 0.5 deg), the range of the nearest return.
A query point at range r and bearing phi is then
  free     : first hit beyond r + margin  -> the ray passed through: evidence of absence
  occluded : first hit before r - margin  -> something nearer blocks the view: no measurement
  hit      : first hit within +-margin    -> something is there: evidence of presence
(Following the "absence of measurement is not measurement of absence" distinction.)
Raw sweeps are downloaded, reduced and deleted; only lidar_depth.npz (~0.2 MB/log) is kept.
"""
import io, os, json, math, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

N_BINS = 720
NO_RETURN = 1e4
BUCKET = "https://s3.amazonaws.com/argoverse"


def _list_keys(split, log):
    keys, token = [], None
    while True:
        url = f"{BUCKET}?list-type=2&prefix=datasets/av2/sensor/{split}/{log}/sensors/lidar/&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        txt = urllib.request.urlopen(url, timeout=60).read().decode()
        import re
        keys += re.findall(r"<Key>([^<]+\.feather)</Key>", txt)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", txt)
        if not m:
            return keys
        token = m.group(1)


def depth_map(x, y, z):
    r = np.hypot(x, y)
    m = (z >= 0.3) & (z <= 3.0) & (r >= 2.5) & (r <= 100.0)
    b = ((np.arctan2(y[m], x[m]) + math.pi) / (2 * math.pi) * N_BINS).astype(np.int64) % N_BINS
    d = np.full(N_BINS, NO_RETURN, np.float32)
    np.minimum.at(d, b, r[m].astype(np.float32))
    return d


def _fetch(key, tries=5):
    import pyarrow.feather as pf
    for t in range(tries):
        try:
            # short timeout: one dead connection with timeout=120 once stalled a whole log for 15+ min
            raw = urllib.request.urlopen(f"{BUCKET}/{key}", timeout=30).read()
            tb = pf.read_table(io.BytesIO(raw), columns=["x", "y", "z"])
            x, y, z = (tb.column(c).to_numpy().astype(np.float32) for c in ("x", "y", "z"))
            return int(os.path.basename(key)[:-8]), depth_map(x, y, z)
        except Exception:
            if t == tries - 1:
                raise


def build_log(split, log, out_dir, workers=8):
    f = os.path.join(out_dir, "lidar_depth.npz")
    if os.path.exists(f):
        return f
    keys = _list_keys(split, log)
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(_fetch, keys))
    res.sort()
    np.savez_compressed(f, ts=np.array([r[0] for r in res], np.int64),
                        depth=np.stack([r[1] for r in res]).astype(np.float16))
    return f


def lidar_features_np(q_ego, rho, depth, n_rays=8, margin=1.0):
    """q_ego [N,2] (ego frame), rho [N], depth [720] -> [N,3] (free, occluded, hit) fractions."""
    r = np.hypot(q_ego[:, 0], q_ego[:, 1]).clip(1e-3)
    phi = np.arctan2(q_ego[:, 1], q_ego[:, 0])
    half = np.arctan(rho / r)
    rays = phi[:, None] + half[:, None] * np.linspace(-1, 1, n_rays)[None]
    b = ((rays + math.pi) / (2 * math.pi) * N_BINS).astype(np.int64) % N_BINS
    d = depth.astype(np.float32)[b]
    free = d > r[:, None] + rho[:, None] + margin
    occ = d < r[:, None] - rho[:, None] - margin
    hit = ~free & ~occ
    return np.stack([free.mean(1), occ.mean(1), hit.mean(1)], 1).astype(np.float32)


if __name__ == "__main__":
    import sys, time, glob
    root, split, n_logs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    logs = [l.strip() for l in open(os.path.join(root, f"logs_{split}.txt"))][:n_logs]
    t0 = time.time()
    for i, log in enumerate(logs):
        d = os.path.join(root, split, log)
        os.makedirs(d, exist_ok=True)
        try:
            build_log(split, log, d)
        except Exception as e:
            print("FAIL", log, e, flush=True)
        print(f"{split}: {i + 1}/{len(logs)} logs ({time.time() - t0:.0f}s)", flush=True)
