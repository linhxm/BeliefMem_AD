#!/bin/sh
# v002 lô A (exploration): v2 features, train on the first 200 LiDAR train logs, evaluate on dev = train logs 200-299, seed 0.
# Order: the D35 finding first (motion without context), its references, then the negative-information variants.
#   sh scripts/launch_v002_A.sh > runs/v002_A/launch.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
mkdir -p runs/v002_A
C="--tag v002_A --version v2 --train_logs 200 --dev_logs 100 --no_agg --threads ${THREADS:-10} --epochs_deep 10 --epochs_mamba 5 --epochs_bgm 4 --epochs_classical 4"
$PY scripts/run.py $C --models BGM-LM-motionNoCtx BGM-LM KF-Decay --seeds 0
$PY scripts/run.py $C --models BGM-LM-noNeg BGM-LM-negCov BGM-LM-negGate --seeds 0
echo "lô A done"
