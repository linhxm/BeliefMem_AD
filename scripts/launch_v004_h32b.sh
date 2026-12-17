#!/bin/sh
# v004 H32 replication on nuScenes fold B (runs/v003_B: dev = first 100 train scenes), seed 0, same config as v003_B.
# Runs on this machine after the fold-A H32 runs (one training process at a time; Kaggle's 4 cores would be slower).
#   sh scripts/launch_v004_h32b.sh > runs/v004_h32b.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
until grep -q "v004 H32 done" runs/v004_h32.out 2>/dev/null; do sleep 60; done
C="--tag v003_B --dataset nusc --version v1 --train_logs 600 --dev_logs 100 --dev_first --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4"
$PY scripts/run.py $C --models BGM-mix BGM-robust BGM-robust-beta BGM-qcap --seeds 0
echo "v004 H32b done"
