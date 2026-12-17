"""Batching, loss, training and per-frame evaluation records."""
import math, time, random
import numpy as np
import torch

from .models import build

LOG2PI = math.log(2 * math.pi)


def make_batch(L, idx=None):
    n_all = len(L["start"])
    idx = np.arange(n_all) if idx is None else idx
    st, en = L["start"][idx], L["end"][idx]
    lens = en - st + 1
    K = int(lens.max()); N = len(idx); T = L["T"]
    kk = np.arange(K)
    frame = np.minimum(st[:, None] + kk[None], T - 1)
    mask = kk[None] < lens[:, None]
    g = lambda a: a[idx[:, None], frame]
    z = g(L["z"]); origin = z[:, 0].copy()
    t = L["t"]
    dt = np.diff(t, prepend=t[0] - 0.1)[frame]; dt[:, 0] = 0.1
    det = g(L["det"]) & mask
    exist = g(L["exist"]) & mask
    pos = np.nan_to_num(g(L["pos"])); vel = np.nan_to_num(g(L["vel"]))
    # time since last detection (for analysis and the fixed-T baseline)
    tau = np.zeros((N, K), np.float32); acc = np.zeros(N, np.float32)
    for k in range(K):
        acc = np.where(det[:, k], 0.0, acc + (dt[:, k] if k > 0 else 0.0)); tau[:, k] = acc
    tt = lambda a, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype)
    return dict(
        frame=tt(frame, torch.long), mask=tt(mask, torch.bool), det=tt(det, torch.bool),
        exist=tt(exist, torch.bool), z_loc=tt(z - origin[:, None]), origin=tt(origin),
        vz=tt(g(L["vz"])), score=tt(g(L["score"])), dt=tt(dt), gt=tt(pos), gt_vel=tt(vel),
        X=tt(g(L["X"]).astype(np.float32) * mask[..., None]), anchor=tt(g(L["anchor"])), self=tt(g(L["self_slot"]), torch.long),
        rad=tt(L["rad"][idx]), cls=tt(L["cls"][idx], torch.long), rng=tt(g(L["rng"])), tau=tt(tau),
        pts=tt(g(L["pts"])), ego=tt(L["ego"]), occ=tt(L["occ"]), ov=tt(L["occ_valid"], torch.bool),
        zrad=tt(g(L["zrad"]) if "zrad" in L else np.broadcast_to(L["rad"][idx][:, None], (N, K))),
        **({"depth": tt(L["depth"].astype(np.float32)), "ego_cs": tt(L["ego_cs"]),
            "lanes": None if L.get("lanes") is None else {k: tt(v) for k, v in L["lanes"].items()}}
           if "depth" in L else {}))


def gauss_nll(mu, cov, y):
    d = (y - mu)[..., None]
    sol = torch.linalg.solve(cov, d)
    m = (d.transpose(-1, -2) @ sol)[..., 0, 0]
    return 0.5 * (m + torch.logdet(cov)) + LOG2PI


def mix_nll(pi, mu, cov, y):
    """- log sum_m pi_m N(y; mu_m, cov_m); pi [n,M], mu [n,M,2], cov [n,M,2,2], y [n,2]."""
    d = (y[:, None] - mu)[..., None]
    m2 = (d.transpose(-1, -2) @ torch.linalg.solve(cov, d))[..., 0, 0]
    lp = torch.log(pi.clamp_min(1e-9)) - 0.5 * (m2 + torch.logdet(cov)) - LOG2PI
    return -torch.logsumexp(lp, -1)


def loss_fn(out, B, max_tau_pos=None, beta_nll=0.0):
    """max_tau_pos: supervise position only where time since detection <= max_tau_pos
    (length-extrapolation test); the existence loss always uses every frame.
    beta_nll (v004): beta-NLL (Seitzer et al. 2022), each position term weighted by stop-grad(mean variance)^beta,
    so wide predictions cannot buy a lower loss by giving up on the mean."""
    ex = B["exist"]; m = B["mask"]
    sp = ex if max_tau_pos is None else ex & (B["tau"] <= max_tau_pos)
    cov = out["cov"][sp]
    if "mix_pi" in out:                      # v005 regime mixture: NLL of the mixture, not of its moment match
        nll = mix_nll(out["mix_pi"][sp], out["mix_mu"][sp], out["mix_cov"][sp], B["gt"][sp])
    else:
        nll = gauss_nll(out["mu"][sp], cov, B["gt"][sp])
    if beta_nll:
        nll = nll * (cov.diagonal(dim1=-2, dim2=-1).mean(-1).detach() ** beta_nll)
    nll = nll.mean()
    y = ex.float()[m]; p = out["r"][m]
    bce = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()
    if "mix_pi" in out and out["mix_pi"][..., 0].abs().sum() > 0:
        # v005 auxiliary: the standing regime's probability against "GT speed < 0.5 m/s" (keeps the regimes apart)
        ys = (B["gt_vel"].norm(dim=-1) < 0.5).float()[ex]
        ps = out["mix_pi"][..., 0][ex].clamp(1e-5, 1 - 1e-5)
        bce = bce + 0.1 * (-(ys * torch.log(ps) + (1 - ys) * torch.log(1 - ps)).mean())
    return nll + bce, nll.item(), bce.item()


def chunks(L, max_tracks):
    n = len(L["start"])
    order = np.argsort(L["start"])
    for i in range(0, n, max_tracks):
        yield order[i:i + max_tracks]


def fit_fixed_T(logs):
    """Per class, the time-since-detection threshold that maximises balanced accuracy
    between 'still exists' and 'gone' frames on the training logs."""
    recs = {c: ([], []) for c in range(3)}
    for L in logs:
        B = make_batch(L)
        miss = B["mask"] & ~B["det"]
        for c in range(3):
            sel = miss & (B["cls"][:, None] == c)
            recs[c][0].append(B["tau"][sel].numpy()); recs[c][1].append(B["exist"][sel].numpy())
    T = []
    for c in range(3):
        tau = np.concatenate(recs[c][0]); y = np.concatenate(recs[c][1])
        best, bT = -1, 1.0
        for cand in np.arange(0.1, 8.01, 0.1):
            pred = tau <= cand
            tpr = (pred & y).sum() / max(y.sum(), 1); tnr = (~pred & ~y).sum() / max((~y).sum(), 1)
            if tpr + tnr > best:
                best, bT = tpr + tnr, cand
        T.append(bT)
    return torch.tensor(T, dtype=torch.float32)


def train_model(name, train_logs, epochs, lr, seed, max_tracks=192, log=print, time_budget=None, F=14,
                max_tau_pos=None, beta_nll=0.0):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = build(name, F)
    beta_nll = beta_nll or getattr(model, "beta_nll", 0.0)
    if name == "KF-T":
        model.fixed_T = fit_fixed_T(train_logs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_logs)))
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        order = list(range(len(train_logs))); random.shuffle(order)
        tot, n = 0.0, 0
        for li in order:
            L = train_logs[li]
            for idx in chunks(L, max_tracks):
                B = make_batch(L, idx)
                out = model(B)
                loss, nll, bce = loss_fn(out, B, max_tau_pos, beta_nll)
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item(); n += 1
            sched.step()
            if time_budget and time.time() - t0 > time_budget:
                break
        hist.append(tot / max(n, 1))
        log(f"    [{name} s{seed}] epoch {ep + 1}/{epochs} loss {hist[-1]:.4f} ({time.time() - t0:.0f}s)")
        if time_budget and time.time() - t0 > time_budget:
            log(f"    [{name} s{seed}] time budget reached")
            break
    return model, hist


@torch.no_grad()
def predict_records(model, logs, max_tracks=192, ids=False):
    """One row per (track, frame) inside the window. ids=True also keeps the track index, the frame and the
    predicted mean (v004 per-object analysis)."""
    keys = ("log", "cls", "det", "exist", "tau", "rng", "speed", "pts", "err", "err_al", "err_ac", "nll", "m2", "r", "tr_cov")
    cols = {k: [] for k in keys + (("track", "frame", "mu") if ids else ())}
    for li, L in enumerate(logs):
        for idx in chunks(L, max_tracks):
            B = make_batch(L, idx)
            out = model(B)
            m = B["mask"]
            mu, cov = out["mu"][m], out["cov"][m]
            gt = B["gt"][m]
            d = (gt - mu)[..., None]
            m2 = (d.transpose(-1, -2) @ torch.linalg.solve(cov, d))[..., 0, 0]
            cols["log"].append(np.full(int(m.sum()), li))
            cols["cls"].append(B["cls"][:, None].expand_as(m)[m].numpy())
            cols["det"].append(B["det"][m].numpy()); cols["exist"].append(B["exist"][m].numpy())
            cols["tau"].append(B["tau"][m].numpy()); cols["rng"].append(B["rng"][m].numpy())
            cols["speed"].append(B["gt_vel"][m].norm(dim=-1).numpy()); cols["pts"].append(B["pts"][m].numpy())
            cols["err"].append((gt - mu).norm(dim=-1).numpy())
            # signed error (estimate - truth) along / across the true motion; ahead of the object > 0
            gv = B["gt_vel"][m]
            u = gv / gv.norm(dim=-1, keepdim=True).clamp_min(1e-3)
            e = mu - gt
            cols["err_al"].append((e * u).sum(-1).numpy())
            cols["err_ac"].append((e[:, 0] * -u[:, 1] + e[:, 1] * u[:, 0]).numpy())
            nll = mix_nll(out["mix_pi"][m], out["mix_mu"][m], out["mix_cov"][m], gt) if "mix_pi" in out else gauss_nll(mu, cov, gt)
            cols["nll"].append(nll.detach().numpy()); cols["m2"].append(m2.detach().numpy())
            cols["r"].append(out["r"][m].numpy())
            cols["tr_cov"].append(cov.diagonal(dim1=-2, dim2=-1).sum(-1).numpy())
            if ids:
                cols["track"].append(torch.as_tensor(idx)[:, None].expand_as(m)[m].numpy())
                cols["frame"].append(B["frame"][m].numpy()); cols["mu"].append(mu.detach().numpy())
    return {k: np.concatenate(v) for k, v in cols.items()}
