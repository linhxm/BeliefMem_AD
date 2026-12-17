#!/bin/sh
# v002 GĐ1b, H16 (exploration, seed 0): position loss only where tau <= 2 s; 140 train logs, v1, val 150.
# Paired references: same models with the full loss in runs/v002_eff140 (+ Transformer, added here).
#   sh scripts/launch_v002_extra140.sh > runs/v002_extra140/launch.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
mkdir -p runs/v002_extra140
E="--version v1 --train_logs 140 --no_agg --threads ${THREADS:-10} --epochs_bgm 10 --epochs_deep 30 --epochs_mamba 15 --epochs_classical 5"
$PY scripts/run.py --tag v002_extra140 $E --max_tau_pos 2.0 --models BGM GRU KF-Decay Mamba Transformer --seeds 0
$PY scripts/run.py --tag v002_eff140 $E --models Transformer --seeds 0
echo "extra140 done"
