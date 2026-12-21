import sys, numpy as np, torch
sys.path.insert(0, "src")
from bgm.nusc import build_nusc
from bgm.train import make_batch, chunks
from bgm.models import build
from bgm.beliefmem import roi_prob
from sklearn.metrics import roc_auc_score
dev = build_nusc("train", 100, skip=600, cache_dir="data/cache")
load = lambda t, m: dict(np.load(f"runs/{t}/records_{m}_s0.npz"))
G, D, S = load("v007_B3", "GRU"), load("v007_B3", "BeliefMem"), load("v007_B5", "BeliefMem-SCRX")
D = load("v007_BL", "GRU-D")
m = build("BeliefMem-SCRX"); m.load_state_dict(torch.load("runs/v007_B5/model_BeliefMem-SCRX_s0.pt")); m.eval()
nd, lr, trk = [], [], []
with torch.no_grad():
    for li, L in enumerate(dev):
        for idx in chunks(L, 192):
            B = make_batch(L, idx); msk = B["mask"]
            # unclamped log-space score: log r_exist + log P_in + f_ex residual
            m.roi_out = False; o = m.scan_forward_raw(B) if hasattr(m, "scan_forward_raw") else None
            m.roi_out = True
            from bgm.scanmem import scan_forward
            m.roi_out = False; base = scan_forward(m, B); m.roi_out = True
            pin = roi_prob(base["mu"], base["cov"], B["ego"][B["frame"]])
            full = m(B)
            res = torch.logit(full["r"].clamp(1e-6, 1 - 1e-6)) - torch.logit(full["r_bayes"].clamp(1e-6, 1 - 1e-6))
            raw = torch.log(base["r"].clamp_min(1e-30)) + torch.log(pin.clamp_min(1e-30)) + res
            lr.append(raw[msk].numpy()); nd.append(np.expm1(B["X"][..., 12][msk].numpy() * 5).round())
            trk.append((li * 100000 + torch.as_tensor(idx)[:, None].expand_as(msk)[msk].numpy()))
lr, nd, trk = map(np.concatenate, (lr, nd, trk))
y = G["exist"]; s4 = ~G["det"] & (G["tau"] >= 4)
print("positive rows / distinct positive tracks at tau>=4:", (y & s4).sum(), len(np.unique(trk[y & s4])))
print("positives by ndet:", {int(k): int(v) for k, v in zip(*np.unique(nd[y & s4], return_counts=True))})
def auc(sel): return "  ".join(f"{n} {roc_auc_score(y[sel], r[sel]):.3f}" for n, r in (("GRU", G["r"]), ("GRU-D", D["r"]), ("SCRX", S["r"]), ("SCRX-unclamped", lr)))
print("all tau>=4      ", auc(s4))
print("ndet >= 2       ", auc(s4 & (nd >= 2)))
print("ndet >= 3       ", auc(s4 & (nd >= 3)))
print("ndet == 1 only  ", auc(s4 & (nd == 1)), " n", (s4 & (nd == 1)).sum(), "pos", (y & s4 & (nd == 1)).sum())
