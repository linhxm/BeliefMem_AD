#!/bin/sh
# v003 GĐ0b (exploration, seed 0): memory task on nuScenes with real CenterPoint detections (oracle association),
# train = first 600 nuScenes train scenes, dev = the next 100. v1-style features.
#   sh scripts/launch_v003_A.sh > runs/v003_A/launch.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
mkdir -p runs/v003_A
C="--tag v003_A --dataset nusc --version v1 --train_logs 600 --dev_logs 100 --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4"
$PY scripts/run.py $C --models BGM KF-Decay BF-Const --seeds 0
$PY scripts/run.py $C --models GRU BGM-noCtx Mamba --seeds 0
echo "v003_A done"
# H24 (added before running): learned acceleration removed / motion without context
$PY scripts/run.py $C --models BGM-noAccel BGM-motionNoCtx --seeds 0
echo "v003_A H24 done"
