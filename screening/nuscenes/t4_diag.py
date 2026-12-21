"""Why does the memory lose existence ranking at tau > 4 s? Rows: missed, tau >= 4 (dev fold A)."""
import sys, numpy as np, torch
sys.path.insert(0, "src")
from bgm.nusc import build_nusc
from bgm.train import make_batch, chunks
from bgm.models import build
from sklearn.metrics import roc_auc_score
dev = build_nusc("train", 100, skip=600, cache_dir="data/cache")
load = lambda t, m: dict(np.load(f"runs/{t}/records_{m}_s0.npz"))
G, D, X_ = load("v007_B3", "GRU"), load("v007_BL", "GRU-D"), load("v007_B5", "BeliefMem-SCRX")
y = G["exist"]; s4 = ~G["det"] & (G["tau"] >= 4)
print("rows", s4.sum(), "positives", (y & s4).sum(), "scenes with a positive", len(np.unique(G["log"][y & s4])))
# H4: floor saturation
for n, R in (("GRU", G), ("GRU-D", D), ("SCRX", X_)):
    r = R["r"][s4]; print(f"  {n:6s} share at floor (r<=1.5e-4): pos {np.mean(r[y[s4]] <= 1.5e-4):.2f}  neg {np.mean(r[~y[s4]] <= 1.5e-4):.2f}"
                          f"   median r pos {np.median(r[y[s4]]):.4f} neg {np.median(r[~y[s4]]):.5f}")
# internal pieces of SCRX: r_exist (Bayes), P_in, r_bayes, final r
m = build("BeliefMem-SCRX"); m.load_state_dict(torch.load("runs/v007_B5/model_BeliefMem-SCRX_s0.pt")); m.eval()
cols = {k: [] for k in ("r_exist", "r_bayes", "r", "pin", "X")}
with torch.no_grad():
    for L in dev:
        for idx in chunks(L, 192):
            B = make_batch(L, idx); o = m(B); msk = B["mask"]
            cols["r_exist"].append(o["r_exist"][msk].numpy()); cols["r_bayes"].append(o["r_bayes"][msk].numpy())
            cols["r"].append(o["r"][msk].numpy()); cols["X"].append(B["X"][msk].numpy())
C = {k: np.concatenate(v) for k, v in cols.items() if v}
assert np.allclose(C["r"], X_["r"], atol=1e-5)
print("AUROC at tau>=4:")
for k in ("r_exist", "r_bayes", "r"):
    print(f"  SCRX {k:8s} {roc_auc_score(y[s4], C[k][s4]):.3f}")
print(f"  GRU {roc_auc_score(y[s4], G['r'][s4]):.3f}   GRU-D {roc_auc_score(y[s4], D['r'][s4]):.3f}")
# H2: which inputs separate positives at tau>=4
names = ["det", "vx_last", "vy_last", "tau", "speed_last", "score", "range", "occ_frac", "inROI", "veh", "ped", "2wh", "log_ndet", "innov"]
print("single-input AUROC at tau>=4 (max(a, 1-a)):")
for j, n in enumerate(names):
    v = C["X"][s4, j]
    if v.std() > 0:
        a = roc_auc_score(y[s4], v); print(f"  {n:10s} {max(a, 1 - a):.3f} ({'+' if a >= 0.5 else '-'})")
# where does GRU rank positives that SCRX ranks low?
pos = np.where(y & s4)[0]
rk = lambda r: (r[s4][None] < r[pos][:, None]).mean(1)       # share of tau>=4 rows ranked below each positive
gr, sr = rk(G["r"]), rk(X_["r"])
worst = pos[np.argsort(sr - gr)[:15]]
print("positives SCRX ranks much lower than GRU (rank pct GRU / SCRX, tau, range, occ, inROI, speed_last, cls, ndet):")
for i in worst:
    x = C["X"][i]
    print(f"  {gr[list(pos).index(i)]:.2f} / {sr[list(pos).index(i)]:.2f}  tau {G['tau'][i]:.1f}  rng {x[6]*50:.0f}  occ {x[7]:.2f}  in {x[8]:.0f}"
          f"  v {x[4]*10:.1f}  cls {G['cls'][i]}  ndet {np.expm1(x[12]*5):.0f}  r_exist {C['r_exist'][i]:.3f} pin {C['r_bayes'][i]/max(C['r_exist'][i],1e-6):.2f}")
