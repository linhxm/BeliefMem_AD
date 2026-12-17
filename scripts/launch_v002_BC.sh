#!/bin/sh
# v002 lô B + C (exploration, seed 0): v2, train 200 / dev 100 (same split as lô A, tag v002_A so all models pair up).
# B: component ablations of BGM-LM. C: deep and classical baselines with the same 22 features.
#   sh scripts/launch_v002_BC.sh > runs/v002_A/launch_bc.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
mkdir -p runs/v002_A
C="--tag v002_A --version v2 --train_logs 200 --dev_logs 100 --no_agg --threads ${THREADS:-10} --epochs_deep 10 --epochs_mamba 5 --epochs_bgm 4 --epochs_classical 4"
$PY scripts/run.py $C --models BGM-LM-constQ BGM-LM-noAccel BGM-LM-Decay BGM-LM-noCtx --seeds 0
$PY scripts/run.py $C --models GRU Transformer BF-Const BF-VisL Mamba --seeds 0
echo "lô BC done"
