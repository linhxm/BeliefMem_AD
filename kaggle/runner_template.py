"""BeliefMem_AD runner for a Kaggle CPU kernel (Internet on; datasets linhxm/beliefmem-ad-code and
linhxm/beliefmem-nusc-cache attached). Installs the local package versions, copies the code to
/kaggle/working/BeliefMem_AD, points data/cache at the cache dataset (read only) and runs STEPS in order.
Each step's output goes to runs/kaggle_<name>.txt; only runs/ stays in the kernel output.
STEPS and PIP are filled in per job by kaggle/make_job.py.
"""
import glob, os, shutil, subprocess, sys, time, zipfile

STEPS = __STEPS__
PIP = __PIP__

subprocess.run(f"{sys.executable} -m pip install -q --index-url https://download.pytorch.org/whl/cpu "
               f"--extra-index-url https://pypi.org/simple {PIP}", shell=True, check=True)
z = glob.glob("/kaggle/input/**/BeliefMem_AD.zip", recursive=True)
if z:
    zipfile.ZipFile(z[0]).extractall("/tmp/code")
src = glob.glob("/tmp/code/**/bgm/models.py", recursive=True) or glob.glob("/kaggle/input/**/bgm/models.py", recursive=True)
assert src, "code dataset not attached"
code = os.path.dirname(os.path.dirname(os.path.dirname(src[0])))          # .../src/bgm/models.py -> root
cache = glob.glob("/kaggle/input/**/nusc_val_150.pt", recursive=True)
assert cache, "cache dataset not attached"
W = "/kaggle/working/BeliefMem_AD"
shutil.copytree(code, W, dirs_exist_ok=True)
os.makedirs(os.path.join(W, "data"), exist_ok=True)
os.symlink(os.path.dirname(cache[0]), os.path.join(W, "data", "cache"))
os.chdir(W); os.makedirs("runs", exist_ok=True)
env = dict(os.environ, PYTHONIOENCODING="utf-8")
ver = subprocess.run([sys.executable, "-c", "import torch,numpy,scipy,sklearn;print(torch.__version__,numpy.__version__,"
                      "scipy.__version__,sklearn.__version__)"], capture_output=True, text=True).stdout.strip()
open("runs/kaggle_env.txt", "w").write(f"cpus {os.cpu_count()} | {ver}\n")
print("code from", code, "| cpus", os.cpu_count(), "|", ver, flush=True)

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

os.unlink(os.path.join(W, "data", "cache"))                               # keep data out of the output
for d in ("src", "scripts", "data"):
    shutil.rmtree(os.path.join(W, d), ignore_errors=True)
print("done", flush=True)
