"""B4: cost of the scannable core vs GRU and the v006 BeliefMem, on dev fold A scenes (CPU idle, i7-11800H).
  online  : compiled (numba) per-track recursion, 1 thread, µs per track-frame (median of 5 runs)
  training: forward + backward of one pass over 40 train scenes, 12 threads (as run.py), s per scene
"""
import sys, time, statistics, numpy as np, torch
sys.path.insert(0, "src")
from bgm.nusc import build_nusc
from bgm.models import build
from bgm.train import make_batch, chunks, loss_fn
from bgm.scanmem import scan_forward
from bgm.fast import FastSC, FastGRU, FastBeliefMem, zbuffer_nb
import numba

dev = build_nusc("train", 100, skip=600, cache_dir="data/cache")
tr = build_nusc("train", 600, cache_dir="data/cache")[:40]
load = lambda name, tag: (lambda m: (m.load_state_dict(torch.load(f"runs/{tag}/model_{name}_s0.pt")), m.eval())[1])(build(name))
gru, bm, sced = load("GRU", "v007_B3"), load("BeliefMem", "v007_B3"), load("BeliefMem-SCED", "v007_B5")

# ---------------- online
numba.set_num_threads(1); torch.set_num_threads(1)
big = sorted(dev, key=lambda L: -len(L["start"]))[:3]
runs = {"GRU (numba)": FastGRU(gru), "BeliefMem v006 (numba, z-buffer)": FastBeliefMem(bm), "BeliefMem-SCED (numba)": FastSC(sced)}
print("online, 1 thread, µs / track-frame")
for L in big:
    B = make_batch(L); n = int(B["mask"].sum())
    zb = zbuffer_nb(B["ego"].double().numpy(), B["occ"].double().numpy(), B["ov"].numpy(), 3600) + (3600,)
    row = []
    for name, f in runs.items():
        call = (lambda: f(B, zb)) if "v006" in name else (lambda: f(B))
        call()                                                            # compile
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); call(); ts.append(time.perf_counter() - t0)
        row.append(f"{name} {1e6 * statistics.median(ts) / n:.2f}")
    t0 = time.perf_counter(); zbuffer_nb(B["ego"].double().numpy(), B["occ"].double().numpy(), B["ov"].numpy(), 3600)
    zt = time.perf_counter() - t0
    print(f"  {L['name']} ({len(L['start'])} tracks, {n} track-frames): " + " | ".join(row)
          + f" | z-buffer build {1e6 * zt / n:.2f} (inside v006)")
# shared input features X (ray-cast visibility at the CV anchor), as built by data.cv_features (unoptimised numpy)
from bgm.data import cv_features
L = dict(big[0]); f_ = np.arange(L["T"]); n = int(((L["start"][:, None] <= f_) & (f_ <= L["end"][:, None])).sum())
keys = ("det", "start", "end", "occ", "occ_valid", "ego", "t", "z", "vz", "rad", "self_slot", "cls", "score")
t0 = time.perf_counter(); cv_features({k: L[k] for k in keys}); xt = time.perf_counter() - t0
print(f"  input features X (python + torch, used by GRU and SC alike): {1e6 * xt / n:.1f} µs / track-frame (upper bound, unoptimised)")

# ---------------- training
torch.set_num_threads(12)
def epoch(model, fwd):
    t0 = time.perf_counter()
    for L in tr:
        for idx in chunks(L, 192):
            B = make_batch(L, idx); out = fwd(model, B)
            loss = loss_fn(out, B, beta_nll=0.5)[0]; model.zero_grad(); loss.backward()
    return (time.perf_counter() - t0) / len(tr)
print("training, 12 threads, s / scene (forward + backward)")
for name, model, fwd in (("GRU", build("GRU"), lambda m, B: m(B)),
                         ("BeliefMem v006 (sequential)", build("BeliefMem"), lambda m, B: m(B)),
                         ("BeliefMem-SCED (sequential)", build("BeliefMem-SCED"), lambda m, B: m(B)),
                         ("BeliefMem-SCED (scan)", build("BeliefMem-SCED"), scan_forward)):
    print(f"  {name}: {epoch(model.train(), fwd):.3f}")
