"""BeliefMem_AD runner for a Kaggle CPU kernel (Internet ON, dataset linhxm/beliefmem-ad-code attached).

Copies the code dataset to /kaggle/working/BeliefMem_AD, keeps AV2 data and caches in /tmp
(so the kernel output stays small: only runs/ is kept), then runs STEPS in order.
Each step's stdout/stderr goes to runs/kaggle_<name>.txt and its tail is printed.
STEPS is filled in per job by kaggle/make_job.py.
"""
import glob, os, shutil, subprocess, sys, time

STEPS = __STEPS__

src = glob.glob("/kaggle/input/**/bgm/models.py", recursive=True)
if not src:                                                               # dataset kept the zip unextracted
    import zipfile
    z = glob.glob("/kaggle/input/**/BeliefMem_AD*.zip", recursive=True)
    assert z, "code dataset not attached: " + str(glob.glob("/kaggle/input/**", recursive=True)[:20])
    zipfile.ZipFile(z[0]).extractall("/tmp/code")
    src = glob.glob("/tmp/code/**/bgm/models.py", recursive=True)
code = os.path.dirname(os.path.dirname(os.path.dirname(src[0])))          # .../src/bgm/models.py -> root
W = "/kaggle/working/BeliefMem_AD"
shutil.copytree(code, W, dirs_exist_ok=True)
os.makedirs("/tmp/bm_data/av2", exist_ok=True)
for f in glob.glob(os.path.join(W, "data", "av2", "logs_*.txt")):
    shutil.copy(f, "/tmp/bm_data/av2/")
shutil.rmtree(os.path.join(W, "data"), ignore_errors=True)
os.symlink("/tmp/bm_data", os.path.join(W, "data"))
os.chdir(W); os.makedirs("runs", exist_ok=True)
env = dict(os.environ, PYTHONPATH="src", PY=sys.executable, THREADS="4", PYTHONIOENCODING="utf-8")
print("code from", code, "| cpus", os.cpu_count(), flush=True)

t0 = time.time()
for name, cmd in STEPS:
    t1 = time.time()
    with open(f"runs/kaggle_{name}.txt", "w") as fo:
        rc = subprocess.run(cmd, shell=True, env=env, stdout=fo, stderr=subprocess.STDOUT).returncode
    tail = open(f"runs/kaggle_{name}.txt", errors="replace").read()[-3000:]
    print(f"===== {name}: rc={rc}, {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)\n{tail}", flush=True)
    if rc != 0:
        print(f"===== stopping after failed step {name}", flush=True)
        break

os.unlink(os.path.join(W, "data"))                                        # keep data out of the output
for d in ("src", "scripts", "tests", "docs", "kaggle"):
    shutil.rmtree(os.path.join(W, d), ignore_errors=True)
for f in glob.glob(os.path.join(W, "runs", "v001_stage2", "*")):          # input checkpoints, not results
    os.remove(f)
print("done", flush=True)
