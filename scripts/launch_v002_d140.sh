#!/bin/sh
# v002 GĐ1b, lô D140 (exploration, seed 0): data efficiency with 140 train logs (20%), labels only (v1), 150 val logs.
# Epochs = v001 stage-1 epochs x5: same number of optimisation steps as the 700-log runs.
# Length-extrapolation runs (--max_tau_pos 2) come after, under tag v002_extra140.
#   sh scripts/launch_v002_d140.sh > runs/v002_eff140/launch.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
E="--version v1 --train_logs 140 --no_agg --threads ${THREADS:-10} --epochs_bgm 10 --epochs_deep 30 --epochs_mamba 15 --epochs_classical 5"
$PY scripts/run.py --tag v002_eff140 $E --models BGM-motionNoCtx BGM GRU KF-Decay Mamba --seeds 0
echo "d140 done"
