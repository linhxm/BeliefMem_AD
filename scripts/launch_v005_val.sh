#!/bin/sh
# v005 one-time test on nuScenes val (150 scenes), docs/v005.md Part IV: BGM3 trained on train scenes 0-599
# (runs/v003_A) and the v003_A baselines, no retraining, no change after seeing the result.
#   sh scripts/launch_v005_val.sh > runs/v005_val.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
$PY scripts/reeval.py --dataset nusc --src v003_A --tag v005_val --split val --n 150 --threads ${THREADS:-12}     --models KF-Decay GRU Mamba BGM-motionNoCtx BGM-robust-beta BGM3
echo "v005 val done"
