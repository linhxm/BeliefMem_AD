"""Multi-seed analysis of the paper experiments (scripts/launch_paper.sh) -> runs/analysis/report.md and figures.

Frames scored: hidden for >= 1 s (exist, not detected, time since detection >= 1 s), as in bgm.evaluate.core.
Per model: mean +- sd over seeds of the per-seed metrics. Paired differences X - BeliefMem: the seed-averaged
difference, with a 95% CI from a scene bootstrap (the same resampled scenes for every seed, 1000 resamples), and the
number of seeds in which BeliefMem is better.
  .venv/Scripts/python scripts/analyze.py
"""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from bgm.evaluate import core

RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "analysis")
REF = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else "BeliefMem"   # --ref: smoke test before BeliefMem exists
MAIN = ["KF-Decay", "BF-Const", "BF-Vis", "IMM-Bern", "GRU", "Transformer", "Mamba", "BGM", "BGM-robust-beta", "BeliefMem"]
ABL = ["BeliefMem-noS", "BeliefMem-C", "BeliefMem-fixPi", "BeliefMem-noPartial", "BeliefMem-noCal", "BGM-robust-beta-noNeg"]
CITY = ["KF-Decay", "IMM-Bern", "GRU", "Mamba", "BGM-robust-beta", "BeliefMem"]
FRAC = ["KF-Decay", "IMM-Bern", "GRU", "BeliefMem"]
CHI2 = {0.5: 1.386, 0.68: 2.279, 0.9: 4.605, 0.95: 5.991}
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def load(tag, models):
    R = {}
    for m in models:
        for f in sorted(os.listdir(os.path.join(RUNS, tag))) if os.path.isdir(os.path.join(RUNS, tag)) else []:
            if f.startswith(f"records_{m}_s") and f.endswith(".npz"):
                s = int(f[len(f"records_{m}_s"):-4])
                r = dict(np.load(os.path.join(RUNS, tag, f)))
                r["nll"] = np.clip(r["nll"], None, 50)          # as in bgm.evaluate.core
                R.setdefault(m, {})[s] = r
    return R


def long_mask(r):
    return r["exist"] & ~r["det"] & (r["tau"] >= 1.0)


def per_scene(r, sel, key, n_scenes):
    """per-scene sums and counts of a per-row quantity over the selected rows"""
    w = sel.astype(float)
    return np.bincount(r["log"], r[key] * w, n_scenes), np.bincount(r["log"], w, n_scenes)


def paired(R, models, ref, sel_fn, key, n_scenes, boots):
    """seed-averaged difference model - ref of the mean of `key` over rows sel_fn(r), scene-bootstrap CI."""
    seeds = sorted(set(R[ref]) & set.intersection(*[set(R[m]) for m in models]))
    out = {}
    for m in models:
        if m == ref:
            continue
        d_pt, d_b, wins = [], [], 0
        for s in seeds:
            sel = sel_fn(R[ref][s])
            a_s, n = per_scene(R[m][s], sel, key, n_scenes); b_s, _ = per_scene(R[ref][s], sel, key, n_scenes)
            d_pt.append((a_s.sum() - b_s.sum()) / max(n.sum(), 1)); wins += (b_s.sum() < a_s.sum())
            d_b.append([(a_s[b].sum() - b_s[b].sum()) / max(n[b].sum(), 1) for b in boots])
        d_b = np.mean(d_b, 0)
        out[m] = (np.mean(d_pt), *np.percentile(d_b, [2.5, 97.5]), wins, len(seeds))
    return out


def fmt_ms(v):
    v = np.array([x for x in v if np.isfinite(x)])
    return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else (f"{v.mean():.3f}" if len(v) else "—")


def table_models(R, models, keys, title):
    say(f"\n### {title}\n")
    say("| Model | seeds | " + " | ".join(keys) + " |"); say("|---" * (len(keys) + 2) + "|")
    for m in models:
        if m not in R:
            continue
        cs = [core(R[m][s]) for s in sorted(R[m])]
        say(f"| {m} | {len(cs)} | " + " | ".join(fmt_ms([c[k] for c in cs]) for k in keys) + " |")


def table_paired(R, models, ref, strata, n_scenes, boots, title, keys=("err", "nll")):
    say(f"\n### {title}  (X − {ref}; seed-averaged, scene-bootstrap 95% CI; wins = seeds where {ref} is better)\n")
    say("| Stratum | X | " + " | ".join(f"Δ{k}" for k in keys) + " |"); say("|---|---|" + "---|" * len(keys))
    for sname, fn in strata:
        res = {k: paired(R, [m for m in models if m in R], ref, fn, k, n_scenes, boots) for k in keys}
        for m in res[keys[0]]:
            cells = []
            for k in keys:
                d, lo, hi, w, n = res[k][m]
                cells.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''} ({w}/{n})")
            say(f"| {sname} | {m} | " + " | ".join(cells) + " |")


def main():
    os.makedirs(OUT, exist_ok=True)
    names = json.load(open(os.path.join(RUNS, "main", "eval_scenes.json")))
    S = len(names)
    rng = np.random.default_rng(0); boots = [rng.integers(0, S, S) for _ in range(1000)]
    # scene / object attributes from the val logs
    val = {L["name"]: L for L in (torch.load(os.path.join(ROOT, "data", "cache", "nusc_val_150.pt"), weights_only=False))}
    tab = os.path.join(ROOT, "data", "nuscenes", "v1.0-trainval")
    lg = {l["token"]: l["location"] for l in json.load(open(os.path.join(tab, "log.json")))}
    meta = {s["name"]: (s["description"].lower(), lg[s["log_token"]]) for s in json.load(open(os.path.join(tab, "scene.json")))}
    static_obj = {}
    for li, n in enumerate(names):
        L = val[n]; spd = np.linalg.norm(np.nan_to_num(L["vel"]), axis=-1)
        static_obj[li] = np.array([spd[k, L["exist"][k]].max() < 0.5 if L["exist"][k].any() else True for k in range(len(L["cls"]))])
    is_static = lambda r: np.array([static_obj[l][t] for l, t in zip(r["log"], r["track"])])
    scene_has = lambda kw: np.array([kw in meta[n][0] for n in names])
    city = np.array(["boston" if meta[n][1].startswith("boston") else "singapore" for n in names])

    R = load("main", MAIN)
    say("# Paper experiments: multi-seed analysis\n")
    say(f"val: {S} scenes. Models / seeds available: " + ", ".join(f"{m} ({len(R[m])})" for m in MAIN if m in R))
    if REF not in R:
        say("BeliefMem not available yet"); return
    st_cache = {}

    def stat(r):
        key = id(r)
        if key not in st_cache:
            st_cache[key] = is_static(r)
        return st_cache[key]

    table_models(R, MAIN, ["ADE_long", "hit2_long", "NLL_long", "cov90_long", "AUROC", "ghost@R90", "ADE_mveh_long", "NLL_mveh_long"],
                 "1. Main comparison (mean ± sd over seeds)")
    strata = [("all hidden ≥1 s", long_mask),
              ("always-static objects", lambda r: long_mask(r) & stat(r)),
              ("objects that move", lambda r: long_mask(r) & ~stat(r)),
              ("moving vehicles", lambda r: long_mask(r) & (r["cls"] == 0) & (r["speed"] > 1.0))]
    table_paired(R, MAIN, REF, strata, S, boots, f"2. Paired differences to {REF}")
    tau = [(f"τ {lo}-{hi} s", (lambda lo, hi: lambda r: r["exist"] & ~r["det"] & (r["tau"] >= lo) & (r["tau"] < hi))(lo, hi))
           for lo, hi in [(1, 2), (2, 4), (4, 99)]]
    cls = [(n, (lambda c: lambda r: long_mask(r) & (r["cls"] == c))(c)) for c, n in enumerate(["vehicles", "pedestrians", "two-wheelers"])]
    env = [(f"scenes: {kw}", (lambda m_: lambda r: long_mask(r) & m_[r["log"]])(scene_has(kw))) for kw in ["night", "rain", "parking", "intersection"]] + \
          [(f"city: {c}", (lambda m_: lambda r: long_mask(r) & m_[r["log"]])(city == c)) for c in ["boston", "singapore"]]
    key_models = ["KF-Decay", "IMM-Bern", "GRU", "Mamba", "BGM-robust-beta"]
    table_paired({m: R[m] for m in key_models + [REF] if m in R}, key_models + [REF], REF, tau + cls + env, S, boots,
                 "3. Strata (time since detection, class, environment)")
    # existence and calibration
    say("\n### 4. Existence (missed frames) and calibration (hidden ≥1 s)\n")
    say("| Model | AUROC τ 0-1 | AUROC τ 1-4 | AUROC τ >4 | " + " | ".join(f"cov{int(100 * q)}" for q in CHI2) + " |")
    say("|---" * (4 + len(CHI2)) + "|")
    from sklearn.metrics import roc_auc_score
    for m in MAIN:
        if m not in R:
            continue
        au = {b: [] for b in range(3)}; cov = {q: [] for q in CHI2}
        for s, r in R[m].items():
            miss = ~r["det"]
            for b, (lo, hi) in enumerate([(0, 1), (1, 4), (4, 99)]):
                k = miss & (r["tau"] >= lo) & (r["tau"] < hi)
                y = r["exist"][k]
                if 0 < y.mean() < 1:
                    au[b].append(roc_auc_score(y, r["r"][k]))
            lgm = long_mask(r)
            for q, c in CHI2.items():
                cov[q].append((r["m2"][lgm] <= c).mean())
        say(f"| {m} | " + " | ".join(fmt_ms(au[b]) for b in range(3)) + " | " + " | ".join(fmt_ms(cov[q]) for q in CHI2) + " |")
    # ablations
    A = load("ablation", ABL)
    if A:
        A[REF] = R[REF]
        table_paired(A, ABL + [REF], REF, strata[:3], S, boots, "5. Ablations")
    # one-city training
    C = {c: load(f"city_{c}", CITY) for c in ["boston", "singapore"]}
    if any(C.values()):
        say("\n### 6. Training on one city (ADE_long, mean ± sd over seeds; rows: test city)\n")
        say("| Test city | Train city | " + " | ".join(CITY) + " |"); say("|---" * (len(CITY) + 2) + "|")
        for test in ["boston", "singapore"]:
            mask = city == test
            for train, RR in [("boston", C["boston"]), ("singapore", C["singapore"]), ("both", R)]:
                cells = []
                for m in CITY:
                    if m not in RR:
                        cells.append("—"); continue
                    vals = [r["err"][long_mask(r) & mask[r["log"]]].mean() for r in RR[m].values()]
                    cells.append(fmt_ms(vals))
                say(f"| {test} | {train} | " + " | ".join(cells) + " |")
            for train in ["boston", "singapore"]:
                if REF in C[train]:
                    sf = (lambda m_: lambda r: long_mask(r) & m_[r["log"]])(mask)
                    res = paired(C[train], [m for m in CITY if m in C[train]], REF, sf, "err", S, boots)
                    say(f"| {test} | {train}: X − BeliefMem | " + " | ".join(
                        (f"{res[m][0]:+.3f} [{res[m][1]:+.3f}, {res[m][2]:+.3f}]" if m in res else "—") for m in CITY) + " |")
    # data efficiency
    F = {p: load(f"frac{p}", FRAC) for p in [10, 25, 50]}
    if any(F.values()):
        F[100] = {m: R[m] for m in FRAC if m in R}
        say("\n### 7. Data efficiency (ADE_long / NLL_long, mean ± sd over seeds)\n")
        say("| Train scenes | " + " | ".join(FRAC) + " |"); say("|---" * (len(FRAC) + 1) + "|")
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for p in [10, 25, 50, 100]:
            cells = []
            for m in FRAC:
                if m in F[p]:
                    a = [core(r)["ADE_long"] for r in F[p][m].values()]; n = [core(r)["NLL_long"] for r in F[p][m].values()]
                    cells.append(f"{fmt_ms(a)} / {fmt_ms(n)}")
                else:
                    cells.append("—")
            say(f"| {p}% | " + " | ".join(cells) + " |")
        for m in FRAC:
            xs = [p for p in [10, 25, 50, 100] if m in F[p]]
            for j, k in enumerate(["ADE_long", "NLL_long"]):
                ys = [np.mean([core(r)[k] for r in F[p][m].values()]) for p in xs]
                ax[j].plot(xs, ys, "o-", label=m); ax[j].set_xlabel("% of train scenes"); ax[j].set_ylabel(k); ax[j].set_xscale("log")
        ax[0].legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT, "data_efficiency.png"), dpi=120)
    # parameters
    pf = os.path.join(RUNS, "main", "params.json")
    if os.path.exists(pf):
        P = json.load(open(pf))
        say("\n### 8. Parameters\n")
        say("| " + " | ".join(P) + " |"); say("|---" * len(P) + "|"); say("| " + " | ".join(f"{v:,}" for v in P.values()) + " |")
    # degraded detector at inference and cost (scripts/robustness.py)
    rf = os.path.join(RUNS, "robust", "summary.json")
    if os.path.exists(rf):
        J = json.load(open(rf)); conds = list(J["metrics"])
        rm = [m for m in MAIN if m in R and any(m in J["metrics"][c] for c in conds)]
        for k in ["ADE_long", "NLL_long", "cov90_long"]:
            say(f"\n### 9. Degraded detections at inference: {k} on the clean hidden ≥1 s rows (mean ± sd over seeds)\n")
            say("| Condition | " + " | ".join(rm) + " |"); say("|---" * (len(rm) + 1) + "|")
            say("| clean | " + " | ".join(fmt_ms([core(r)[k] for r in R[m].values()]) for m in rm) + " |")
            for c in conds:
                say(f"| {c} | " + " | ".join(fmt_ms([v[k] for v in J["metrics"][c].get(m, {}).values()]) for m in rm) + " |")
        say("\n### 10. Cost (1 CPU thread, 192 tracks)\n")
        say("| Model | parameters | µs per track-frame |"); say("|---|---|---|")
        for m, v in J["cost"].items():
            say(f"| {m} | {v['params']:,} | {v['us_per_track_frame']:.1f} |")
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\nwritten", os.path.join(OUT, "report.md"))


if __name__ == "__main__":
    main()
