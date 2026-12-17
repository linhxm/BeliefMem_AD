"""v004 exploratory analysis of the nuScenes memory task (dev folds A and B, CenterPoint detections).

1. records with track ids for KF-Decay, GRU, BGM-motionNoCtx, BGM-robust-beta (inference only) -> runs/v004_eda/
2. per-object table: always-static vs moving objects, class, size; model errors on frames hidden >= 1 s
3. per-scene table: object count, share of always-static objects, ego speed, location, description keywords
4. static-vs-moving cues available online at the last detection before a gap (single-feature AUROC, logistic / boosting)
5. BEV figures of a few scenes (GT, detections, hidden frames, BGM and GRU predictions)
  .venv/Scripts/python scripts/eda_v004.py
"""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from bgm.models import build
from bgm.train import predict_records
from bgm.data import slim

OUT = os.path.join(ROOT, "runs", "v004_eda"); os.makedirs(OUT, exist_ok=True)
FOLDS = [("A", "v003_A", "nusc_train_600+100.pt"), ("B", "v003_B", "nusc_train_100.pt")]
MODELS = ["KF-Decay", "GRU", "BGM-motionNoCtx", "BGM-robust-beta"]
KEYS = ["night", "rain", "parking", "intersection", "construction", "ped", "wait", "traffic", "turn"]
GROUP = ["vehicle", "pedestrian", "two-wheeler"]


def scene_meta():
    tab = os.path.join(ROOT, "data", "nuscenes", "v1.0-trainval")
    lg = {l["token"]: l for l in json.load(open(os.path.join(tab, "log.json")))}
    return {s["name"]: dict(desc=s["description"].lower(), loc=lg[s["log_token"]]["location"])
            for s in json.load(open(os.path.join(tab, "scene.json")))}


def records(fold, tag, logs):
    R = {}
    for m in MODELS:
        f = os.path.join(OUT, f"records_{m}_{fold}.npz")
        if not os.path.exists(f):
            net = build(m, 14); net.load_state_dict(torch.load(os.path.join(ROOT, "runs", tag, f"model_{m}_s0.pt"), weights_only=True))
            net.eval()
            with torch.no_grad():
                np.savez_compressed(f, **predict_records(net, logs, ids=True))
        R[m] = dict(np.load(f))
    return R


def gaps_of(L):
    """Occlusion gaps >= 1 s: (track, last detection frame, first frame after the gap)."""
    out = []; T, t, det, ex = L["T"], L["t"], L["det"], L["exist"]
    for n in range(det.shape[0]):
        f = 0
        while f < T:
            if ex[n, f] and not det[n, f] and f > 0 and det[n, f - 1]:
                g = f
                while g < T and ex[n, g] and not det[n, g]:
                    g += 1
                if t[g - 1] - t[f - 1] >= 1.0:
                    out.append((n, f - 1, g))
                f = g
            else:
                f += 1
    return out


def cue_features(L, n, a):
    """What a tracker knows at the last detection frame a of track n (online)."""
    t, det = L["t"], L["det"][n]
    d = np.where(det[:a + 1])[0]
    vz = np.linalg.norm(L["vz"][n, d], axis=-1)
    z = L["z"][n, d]
    back = d[t[d] <= t[a] - 2.0]
    k0 = back[-1] if len(back) else d[0]
    disp = np.linalg.norm(L["z"][n, a] - L["z"][n, k0]) / max(t[a] - t[k0], 0.5)
    ego_sp = np.linalg.norm(L["ego"][min(a + 1, L["T"] - 1)] - L["ego"][max(a - 1, 0)]) / max(t[min(a + 1, L["T"] - 1)] - t[max(a - 1, 0)], 0.1)
    spread = np.linalg.norm(z - z.mean(0), axis=-1).mean() if len(z) > 1 else 0.0
    return dict(vz_last=vz[-1], vz_mean3=vz[-3:].mean(), vz_max=vz.max(), disp_speed=disp, pos_spread=spread,
                age=t[a] - t[d[0]], ndet=len(d), score=L["score"][n, a], rng=L["rng"][n, a], rad=L["rad"][n],
                ego_speed=ego_sp, group=L["cls"][n], fcls=L["fcls"][n])


def main():
    torch.set_num_threads(12)
    meta = scene_meta()
    obj_rows, scene_rows, cue_rows, figs = [], [], [], []
    for fold, tag, cache in FOLDS:
        logs = [slim(L) for L in torch.load(os.path.join(ROOT, "data", "cache", cache), weights_only=False)]
        R = records(fold, tag, logs)
        g = R["GRU"]
        long_ = g["exist"] & ~g["det"] & (g["tau"] >= 1.0)
        for li, L in enumerate(logs):
            sm = meta[L["name"]]
            spd = np.linalg.norm(np.nan_to_num(L["vel"]), axis=-1)
            alive = L["exist"]
            always_static = np.array([spd[n, alive[n]].max() < 0.5 if alive[n].any() else True for n in range(len(L["cls"]))])
            ego_v = np.linalg.norm(np.diff(L["ego"], axis=0), axis=-1) / np.maximum(np.diff(L["t"]), 1e-3)
            rows_l = long_ & (g["log"] == li)
            sr = dict(fold=fold, scene=L["name"], loc=sm["loc"], desc=sm["desc"], n_obj=len(L["cls"]),
                      frac_static=always_static.mean(), ego_speed=ego_v.mean(), n_long=int(rows_l.sum()),
                      **{f"kw_{k}": k in sm["desc"] for k in KEYS})
            for m in MODELS:
                sr[f"ade_{m}"] = R[m]["err"][rows_l].mean() if rows_l.any() else np.nan
                sr[f"nll_{m}"] = R[m]["nll"][rows_l].mean() if rows_l.any() else np.nan
            scene_rows.append(sr)
            for n in range(len(L["cls"])):
                k = rows_l & (g["track"] == n)
                if not k.any():
                    continue
                orow = dict(fold=fold, scene=L["name"], track=n, group=L["cls"][n], fcls=L["fcls"][n], rad=L["rad"][n],
                            always_static=always_static[n], n_long=int(k.sum()), loc=sm["loc"])
                for m in MODELS:
                    orow[f"ade_{m}"] = R[m]["err"][k].mean(); orow[f"nll_{m}"] = R[m]["nll"][k].mean()
                obj_rows.append(orow)
            for n, a, b in gaps_of(L):
                sp_gap = spd[n, a:b]
                c = cue_features(L, n, a)
                c.update(fold=fold, scene=L["name"], static_gap=bool(spd[n, a] <= 0.5 and sp_gap.max() <= 1.0),
                         always_static=bool(always_static[n]), loc=sm["loc"])
                cue_rows.append(c)
        figs.append((fold, logs, R))
    import pandas as pd
    O, S, C = pd.DataFrame(obj_rows), pd.DataFrame(scene_rows), pd.DataFrame(cue_rows)
    O.to_csv(os.path.join(OUT, "objects.csv"), index=False); S.to_csv(os.path.join(OUT, "scenes.csv"), index=False)
    C.to_csv(os.path.join(OUT, "gap_cues.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    w = lambda df, m: np.average(df[f"ade_{m}"], weights=df["n_long"])
    wn = lambda df, m: np.average(df[f"nll_{m}"], weights=df["n_long"])

    print("\n=== 2. Objects hidden >= 1 s (frame-weighted ADE / NLL) ===")
    for fold in "AB":
        o = O[O.fold == fold]
        print(f"fold {fold}: {len(o)} objects, always-static {o.always_static.mean():.0%} (frames {np.average(o.always_static, weights=o.n_long):.0%})")
        strata = [("always static", o.always_static), ("moves at some point", ~o.always_static)] + [(GROUP[c], o.group == c) for c in range(3)]
        for name, k in strata:
            oo = o[k]
            if len(oo) < 3: continue
            print(f"   {name:20s} n_obj {len(oo):4d} frames {oo.n_long.sum():5d} | " + " | ".join(f"{m[:10]} {w(oo, m):5.2f}/{wn(oo, m):5.2f}" for m in MODELS))

    print("\n=== 3. Scenes (frame-weighted over scenes with hidden >= 1 s frames) ===")
    S2 = S[S.n_long > 0].copy()
    S2["gap_nll"] = S2["nll_BGM-robust-beta"] - S2["nll_GRU"]
    S2["gap_ade"] = S2["ade_BGM-robust-beta"] - S2["ade_GRU"]
    print(f"scenes with long-hidden frames: {len(S2)} of {len(S)}")
    def strat(name, k):
        s = S2[k]
        if s.n_long.sum() < 50: return
        print(f"   {name:34s} scenes {len(s):3d} frames {s.n_long.sum():5d} | ADE BGM-rb {w(s, 'BGM-robust-beta'):5.2f} GRU {w(s, 'GRU'):5.2f} KF {w(s, 'KF-Decay'):5.2f} | "
              f"NLL BGM-rb {wn(s, 'BGM-robust-beta'):5.2f} GRU {wn(s, 'GRU'):5.2f} | share static obj {s.frac_static.mean():.0%} ego {s.ego_speed.mean():4.1f} m/s")
    for loc in sorted(S2["loc"].unique()): strat(f"location {loc}", S2["loc"] == loc)
    for kw in KEYS: strat(f"description has '{kw}'", S2[f"kw_{kw}"])
    for lo, hi in [(0, 30), (30, 60), (60, 1000)]: strat(f"objects in scene {lo}-{hi}", (S2.n_obj >= lo) & (S2.n_obj < hi))
    for lo, hi in [(0, .5), (.5, .75), (.75, 1.01)]: strat(f"share of always-static objects {lo}-{hi}", (S2.frac_static >= lo) & (S2.frac_static < hi))
    for lo, hi in [(0, 1), (1, 5), (5, 100)]: strat(f"ego speed {lo}-{hi} m/s", (S2.ego_speed >= lo) & (S2.ego_speed < hi))
    print("   correlation over scenes of (NLL BGM-rb - GRU) with: " + ", ".join(
        f"{c} {np.corrcoef(S2[c].astype(float), S2['gap_nll'])[0, 1]:+.2f}" for c in ["frac_static", "n_obj", "ego_speed", "n_long"]))

    print("\n=== 4. Static vs moving at the last detection before a gap (online cues) ===")
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict
    y = C["static_gap"].values.astype(int)
    print(f"gaps {len(C)}, static during the gap {y.mean():.0%}")
    feats = ["vz_last", "vz_mean3", "vz_max", "disp_speed", "pos_spread", "age", "ndet", "score", "rng", "rad", "ego_speed"]
    for f in feats:
        au = roc_auc_score(y, -C[f]) if f in ("vz_last", "vz_mean3", "vz_max", "disp_speed", "pos_spread") else roc_auc_score(y, C[f])
        print(f"   {f:12s} AUROC for 'static' {max(au, 1 - au):.3f} ({'low = static' if au >= 0.5 else 'high = static'})")
    for thr in (0.3, 0.5, 1.0):
        pred = C["vz_last"] < thr
        print(f"   rule |vz_last| < {thr}: accuracy {(pred == y).mean():.3f}, moving called static {(pred & (y == 0)).sum()}, static called moving {(~pred & (y == 1)).sum()}")
    X = np.c_[C[feats].values, np.eye(3)[C["group"]], np.eye(7)[C["fcls"]]]
    grp = C["scene"].astype("category").cat.codes.values
    from sklearn.model_selection import GroupKFold
    cv = GroupKFold(5)
    for name, clf in [("logistic", LogisticRegression(max_iter=2000, C=1.0)), ("boosting", HistGradientBoostingClassifier(max_depth=3))]:
        p = cross_val_predict(clf, np.c_[X, np.log1p(np.abs(C[["vz_last", "vz_mean3", "disp_speed"]].values))], y, cv=cv, groups=grp, method="predict_proba")[:, 1]
        print(f"   {name:9s} (5-fold by scene): AUROC {roc_auc_score(y, p):.3f}, accuracy {((p > 0.5) == y).mean():.3f}")

    # ---- 5. figures: per fold, the scene where GRU beats BGM-rb most and the one where BGM-rb beats GRU most
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pick = []
    for fold in "AB":
        s = S2[(S2.fold == fold) & (S2.n_long >= 15)]
        pick += [(fold, s.sort_values("gap_nll").iloc[-1].scene, "GRU wins"), (fold, s.sort_values("gap_nll").iloc[0].scene, "BGM wins")]
    fig, axes = plt.subplots(2, 2, figsize=(16, 15))
    for ax, (fold, scene, why) in zip(axes.ravel(), pick):
        _, logs, R = [x for x in figs if x[0] == fold][0]
        li = [L["name"] for L in logs].index(scene); L = logs[li]
        ax.plot(L["ego"][:, 0], L["ego"][:, 1], "k-", lw=2, label="ego")
        g = R["GRU"]; b = R["BGM-robust-beta"]
        sel = (g["log"] == li) & g["exist"] & ~g["det"] & (g["tau"] >= 1.0)
        tracks = np.unique(g["track"][sel])
        for n in range(len(L["cls"])):
            p = L["pos"][n]; ok = ~np.isnan(p[:, 0])
            moving = np.nanmax(np.linalg.norm(np.nan_to_num(L["vel"][n]), axis=-1)) >= 0.5
            ax.plot(p[ok, 0], p[ok, 1], "-", color="tab:blue" if moving else "0.75", lw=1.5 if n in tracks else 0.6)
            d = L["det"][n]
            if n in tracks:
                ax.plot(L["z"][n, d, 0], L["z"][n, d, 1], ".", color="tab:blue" if moving else "0.4", ms=3)
        k = sel
        ax.plot(L["pos"][g["track"][k], g["frame"][k], 0], L["pos"][g["track"][k], g["frame"][k], 1], "x", color="red", ms=5, label="truth while hidden >= 1 s")
        ax.plot(g["mu"][k, 0], g["mu"][k, 1], "^", color="tab:orange", ms=4, alpha=0.8, label="GRU")
        ax.plot(b["mu"][k, 0], b["mu"][k, 1], "o", color="tab:green", ms=4, alpha=0.8, mfc="none", label="BGM-robust-beta")
        sr = S2[S2.scene == scene].iloc[0]
        ax.set_title(f"fold {fold} {scene} ({why}): {sr['desc'][:60]}\n{sr['loc']}, {sr.n_obj} obj, {sr.frac_static:.0%} always static, ego {sr.ego_speed:.1f} m/s | "
                     f"ADE GRU {sr['ade_GRU']:.2f} BGM {sr['ade_BGM-robust-beta']:.2f}", fontsize=9)
        ax.set_aspect("equal"); ax.legend(fontsize=7, loc="best")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "scenes_bev.png"), dpi=110)
    print("\nfigure:", os.path.join(OUT, "scenes_bev.png"), pick)


if __name__ == "__main__":
    main()
