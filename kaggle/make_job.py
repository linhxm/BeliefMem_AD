"""Package the code as a private Kaggle dataset and push runner kernels.

  python kaggle/make_job.py ds "message"      # create / new version of linhxm/beliefmem-ad-code
  python kaggle/make_job.py push <job>        # build kaggle/jobs/<job>/ from JOBS[job] and push it
  python kaggle/make_job.py pull <job>        # download the kernel output into kaggle/out_<job>/
Kernel outputs hold runs/<tag>/...; copy them into runs/ after checking.
"""
import json, os, shutil, subprocess, sys, zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
USER, DS = "linhxm", "beliefmem-ad-code"
KAGGLE = os.path.join(ROOT, ".venv", "Scripts", "kaggle")

FETCH_TRAIN = ("fetch_train300", "python scripts/fetch_av2.py data/av2 train 300 --lidar --parallel 4")
# nuScenes prepared arrays (meta, GT, CenterPoint detections) from the private dataset linhxm/beliefmem-nusc-prep;
# bgm.nusc builds its caches from them in a minute
NUSC_PREP = ("nusc_prep", "mkdir -p data/nuscenes/prepared && tar -xzf $(find /kaggle/input -name nusc_prepared.tgz | head -1) "
                          "-C data/nuscenes/prepared && ls -la data/nuscenes/prepared")
FOLD_B = ("--tag {tag} --dataset nusc --version v1 --train_logs 600 --dev_logs 100 --dev_first --no_agg --threads 4 "
          "--epochs_bgm {ep} --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4 --seeds 0 --models {models}")
JOBS = {
    # pipeline check: 3 logs, 1 epoch, every step type
    "smoke": [
        ("fetch", "python scripts/fetch_av2.py data/av2 train 3 --lidar"),
        ("reeval", "python scripts/reeval.py --src v001_stage2 --tag smoke_reeval --split train --skip 2 --n 1 "
                   "--threads 4 --models BGM-LM KF-Decay"),
        ("train", "python scripts/run.py --tag smoke_A --version v2 --train_logs 2 --dev_logs 1 --no_agg --threads 4 "
                  "--epochs_bgm 1 --epochs_classical 1 --models BGM-LM-motionNoCtx KF-Decay --seeds 0"),
    ],
    # GĐ0 (H10 on train logs 150-299, unseen by v001 stage-2 checkpoints) + lô A on train 200 / dev 100
    "v002a": [
        FETCH_TRAIN,
        ("reeval", "python scripts/reeval.py --src v001_stage2 --tag v002_reeval --split train --skip 150 --n 150 "
                   "--threads 4 --models BGM-LM BGM-LM-noNeg BGM-LM-meanPD BGM-LM-noVisPD BGM-LM-Decay BGM-LM-noCtx "
                   "BGM BGM-L BGM-M KF-Decay GRU"),
        ("h10", "python scripts/paired_mveh.py --tag v002_reeval --ref BGM-LM "
                "--models BGM-LM-noNeg BGM-LM-meanPD BGM-LM-noVisPD BGM-LM-Decay KF-Decay"),
        ("lotA", "sh scripts/launch_v002_A.sh"),
    ],
    # lô B (component ablations) + lô C (baselines), same split and tag as lô A
    "v002bc": [
        FETCH_TRAIN,
        ("lotBC", "sh scripts/launch_v002_BC.sh"),
    ],
    # v004 H32 replication on nuScenes fold B (runs/v003_B: dev = first 100 train scenes); pipeline check first
    "h32b_smoke": [
        NUSC_PREP,
        ("train", "python scripts/run.py " + FOLD_B.format(tag="smoke_h32b", ep=1, models="BGM-mix")),
    ],
    "h32b": [
        NUSC_PREP,
        ("h32b", "python scripts/run.py " + FOLD_B.format(tag="v003_B", ep=8, models="BGM-mix BGM-robust BGM-robust-beta BGM-qcap")),
    ],
}
EXTRA_DS = {"h32b_smoke": ["beliefmem-nusc-prep"], "h32b": ["beliefmem-nusc-prep"]}   # per-job datasets besides the code


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def build_ds():
    d = os.path.join(ROOT, "kaggle", "code_ds"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    z = zipfile.ZipFile(os.path.join(d, "BeliefMem_AD.zip"), "w", zipfile.ZIP_DEFLATED)
    for sub, exts in (("src/bgm", (".py",)), ("scripts", (".py", ".sh")), ("data/av2", (".txt",)),
                      ("runs/v001_stage2", (".pt",))):
        for f in sorted(os.listdir(os.path.join(ROOT, sub))):
            if f.endswith(exts):
                z.write(os.path.join(ROOT, sub, f), f"BeliefMem_AD/{sub}/{f}")
    z.close()
    json.dump({"title": DS, "id": f"{USER}/{DS}", "licenses": [{"name": "other"}]},
              open(os.path.join(d, "dataset-metadata.json"), "w"), indent=1)
    return d


def main():
    what = sys.argv[1]
    if what == "ds":
        d = build_ds()
        rc = sh(KAGGLE, "datasets", "version", "-p", d, "-m", sys.argv[2] if len(sys.argv) > 2 else "update")
        if rc != 0:
            sh(KAGGLE, "datasets", "create", "-p", d)          # first time (private by default)
    elif what == "push":
        job = sys.argv[2]
        d = os.path.join(ROOT, "kaggle", "jobs", job); os.makedirs(d, exist_ok=True)
        tpl = open(os.path.join(ROOT, "kaggle", "runner_template.py"), encoding="utf-8").read()
        open(os.path.join(d, "job.py"), "w", encoding="utf-8").write(tpl.replace("__STEPS__", repr(JOBS[job])))
        json.dump({"id": f"{USER}/beliefmem-ad-{job}", "title": f"beliefmem-ad-{job}", "code_file": "job.py",
                   "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
                   "enable_tpu": False, "enable_internet": True,
                   "dataset_sources": [f"{USER}/{DS}"] + [f"{USER}/{x}" for x in EXTRA_DS.get(job, [])],
                   "competition_sources": [], "kernel_sources": []},
                  open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        sh(KAGGLE, "kernels", "push", "-p", d)
    elif what == "pull":
        job = sys.argv[2]
        sh(KAGGLE, "kernels", "output", f"{USER}/beliefmem-ad-{job}", "-p", os.path.join(ROOT, "kaggle", f"out_{job}"))


if __name__ == "__main__":
    main()
