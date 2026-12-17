#!/bin/sh
# v004 H32 (BGM-2 step 1, robust measurement), seed 0, same config and tag as runs/v003_A (cell D) for paired comparison.
# Waits for the factorial runs (launch_v004.sh) to finish: one training process at a time on this machine.
#   sh scripts/launch_v004_h32.sh > runs/v004_h32.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
until grep -q "v004_B done" runs/v004.out 2>/dev/null; do sleep 60; done
C="--tag v003_A --dataset nusc --version v1 --train_logs 600 --dev_logs 100 --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4"
$PY scripts/run.py $C --models BGM-mix BGM-robust BGM-robust-beta BGM-qcap --seeds 0
echo "v004 H32 done"
