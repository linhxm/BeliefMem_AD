#!/bin/sh
# v005 BGM-3, protocol of docs/v005.md Part IV (seed 0, settings fixed before any run).
#  1. dev fold A (train 0-599, dev 600-699, tag v003_A) and fold B (train 100-699, dev 0-99, tag v003_B): implementation check
#   sh scripts/launch_v005.sh > runs/v005.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
A="--tag v003_A --dataset nusc --version v1 --train_logs 600 --dev_logs 100 --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4"
$PY scripts/run.py $A --models BGM3 --seeds 0
echo "v005 fold A done"
B="--tag v003_B --dataset nusc --version v1 --train_logs 600 --dev_logs 100 --dev_first --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4"
$PY scripts/run.py $B --models BGM3 --seeds 0
echo "v005 fold B done"
# step 2 (val) is scripts/launch_v005_val.sh, run only after the dev check
