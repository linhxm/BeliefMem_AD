"""Run parts of the paper experiments on Kaggle CPU kernels (private datasets; nuScenes data is never public).

  python kaggle/make_job.py ds                 # new version of the code dataset linhxm/beliefmem-ad-code
  python kaggle/make_job.py push <job>         # build kaggle/jobs/<job>/ and push the kernel
  python kaggle/make_job.py status <job>
  python kaggle/make_job.py pull <job>         # kernel output -> kaggle/out_<job>/, then merge into runs/
  python kaggle/make_job.py schedule <job>...  # push the jobs, at most MAX_RUN at a time; pull and merge each one
                                               # (+<job>: already running, only watched)
Inputs: the code dataset and linhxm/beliefmem-nusc-cache (the local data/cache files, so both machines read the same
bytes). The kernel installs the local versions of torch / numpy / scipy / scikit-learn. Merging copies records,
checkpoints and eval_scenes.json into runs/<tag>/ (never overwriting) and the log as train_log_kaggle_<job>.txt.
"""
import json, os, re, shutil, subprocess, sys, time, zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
USER, DS, CACHE_DS = "linhxm", "beliefmem-ad-code", "beliefmem-nusc-cache"
KAGGLE = os.path.join(ROOT, ".venv", "Scripts", "kaggle")
MAX_RUN = 2

R = "python scripts/run.py --threads 4"
CITY = "KF-Decay IMM-Bern GRU Mamba BGM-robust-beta BeliefMem"
FRAC = "KF-Decay IMM-Bern GRU BeliefMem"
city = lambda s: [(f"city_{c}_s{s}", f"{R} --tag city_{c} --city {c} --models {CITY} --seeds {s}") for c in ("boston", "singapore")]
frac = lambda s: [(f"frac{p}_s{s}", f"{R} --tag frac{p} --train_frac 0.{p} --models {FRAC} --seeds {s}") for p in (10, 25, 50)]
CHECK = [("check", f"{R} --tag kaggle_check --models KF-Decay --seeds 0")]   # same run as runs/main KF-Decay s0
JOBS = {
    "p-s3s0": CHECK + city(0),
    "p-s3s1": city(1),
    "p-s3s2": city(2),
    "p-s4s01": frac(0) + frac(1),
    "p-s4s2": frac(2),
    "p-s2s2a": [("abl_a_s2", f"{R} --tag ablation --models BeliefMem-noS BeliefMem-C BeliefMem-fixPi --seeds 2")],
    "p-s2s2b": [("abl_b_s2", f"{R} --tag ablation --models BeliefMem-noPartial BeliefMem-noCal BGM-robust-beta-noNeg --seeds 2")],
}


def sh(*cmd, capture=False):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=capture, text=True)
    return r if capture else r.returncode


def versions():
    import torch, numpy, scipy, sklearn
    return f"torch=={torch.__version__.split('+')[0]} numpy=={numpy.__version__} scipy=={scipy.__version__} scikit-learn=={sklearn.__version__}"


def build_ds():
    d = os.path.join(ROOT, "kaggle", "code_ds"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    with zipfile.ZipFile(os.path.join(d, "BeliefMem_AD.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for sub, exts in (("src/bgm", (".py",)), ("scripts", (".py", ".sh"))):
            for f in sorted(os.listdir(os.path.join(ROOT, sub))):
                if f.endswith(exts):
                    z.write(os.path.join(ROOT, sub, f), f"BeliefMem_AD/{sub}/{f}")
    json.dump({"title": DS, "id": f"{USER}/{DS}", "licenses": [{"name": "other"}]},
              open(os.path.join(d, "dataset-metadata.json"), "w"), indent=1)
    return d


def push(job):
    d = os.path.join(ROOT, "kaggle", "jobs", job); os.makedirs(d, exist_ok=True)
    tpl = open(os.path.join(ROOT, "kaggle", "runner_template.py"), encoding="utf-8").read()
    open(os.path.join(d, "job.py"), "w", encoding="utf-8").write(
        tpl.replace("__STEPS__", repr(JOBS[job])).replace("__PIP__", repr(versions())))
    json.dump({"id": f"{USER}/beliefmem-ad-{job}", "title": f"beliefmem-ad-{job}", "code_file": "job.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
               "enable_tpu": False, "enable_internet": True,
               "dataset_sources": [f"{USER}/{DS}", f"{USER}/{CACHE_DS}"], "competition_sources": [], "kernel_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    return sh(KAGGLE, "kernels", "push", "-p", d)


def status(job):
    r = sh(KAGGLE, "kernels", "status", f"{USER}/beliefmem-ad-{job}", capture=True)
    m = re.search(r"(complete|error|cancel\w*|running|queued)", (r.stdout + r.stderr).lower())
    return m.group(1) if m else (r.stdout + r.stderr).strip()


def pull(job):
    out = os.path.join(ROOT, "kaggle", f"out_{job}")
    sh(KAGGLE, "kernels", "output", f"{USER}/beliefmem-ad-{job}", "-p", out)
    runs = os.path.join(out, "BeliefMem_AD", "runs")
    if not os.path.isdir(runs):
        print(f"{job}: no runs/ in the output", flush=True); return
    for tag in sorted(os.listdir(runs)):
        src, dst = os.path.join(runs, tag), os.path.join(ROOT, "runs", tag)
        if not os.path.isdir(src):
            shutil.copy(src, os.path.join(ROOT, "runs", f"kaggle_{job}_{tag}")); continue
        os.makedirs(dst, exist_ok=True)
        for f in sorted(os.listdir(src)):
            s = os.path.join(src, f)
            if f == "train_log.txt":
                shutil.copy(s, os.path.join(dst, f"train_log_kaggle_{job}.txt"))
            elif f == "params.json":
                p = os.path.join(dst, f); old = json.load(open(p)) if os.path.exists(p) else {}
                old.update(json.load(open(s))); json.dump(old, open(p, "w"), indent=1)
            elif f == "config.json":
                shutil.copy(s, os.path.join(dst, f"config_kaggle_{job}.json"))
            elif not os.path.exists(os.path.join(dst, f)):
                shutil.copy(s, os.path.join(dst, f)); print(f"  {job}: + runs/{tag}/{f}", flush=True)


def schedule(jobs):
    """jobs in order; '+job' = already pushed and running (adopted after a scheduler restart, not pushed again)"""
    todo = [j for j in jobs if not j.startswith("+")]
    running = {j[1:]: time.time() for j in jobs if j.startswith("+")}
    while todo or running:
        while todo and len(running) < MAX_RUN:
            j = todo.pop(0)
            rc = push(j); print(f"push {j}: rc={rc}", flush=True)
            if rc == 0:
                running[j] = time.time()
        time.sleep(300)
        for j in list(running):
            s = status(j)
            if s in ("running", "queued"):
                continue
            print(f"{j}: {s} after {(time.time() - running.pop(j)) / 3600:.1f} h", flush=True)
            pull(j)
    print("schedule done", flush=True)


def main():
    what = sys.argv[1]
    if what == "ds":
        d = build_ds()
        if sh(KAGGLE, "datasets", "version", "-p", d, "-m", "paper experiments") != 0:
            sh(KAGGLE, "datasets", "create", "-p", d)          # first time (private by default)
    elif what == "push":
        push(sys.argv[2])
    elif what == "status":
        print(status(sys.argv[2]))
    elif what == "pull":
        pull(sys.argv[2])
    elif what == "schedule":
        schedule(sys.argv[2:])


if __name__ == "__main__":
    main()
