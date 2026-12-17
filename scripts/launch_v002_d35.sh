#!/bin/sh
# v002 GĐ1b, lô D35: data efficiency with 35 train logs (5%), labels only (v1), 150 val logs.
# Epochs = v001 stage-1 epochs x10 (cap), i.e. 50% of the optimisation steps of the 700-log runs.
# Exploration phase (14/12): seed 0 only; multi-seed confirmation comes later.
#   sh scripts/launch_v002_d35.sh > runs/v002_eff35/launch.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
C="--tag v002_eff35 --version v1 --train_logs 35 --no_agg --threads ${THREADS:-10} --epochs_bgm 20 --epochs_deep 60 --epochs_mamba 30 --epochs_classical 10"
$PY scripts/run.py $C --models BGM GRU KF-Decay Mamba BGM-noCtx --seeds 0
echo "d35 done"
