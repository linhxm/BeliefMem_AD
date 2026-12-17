#!/bin/sh
# v003 H25 (exploration, seed 0): second fold to re-check BGM-motionNoCtx, chosen post hoc on v003_A.
# dev = the first 100 nuScenes train scenes, train = the 600 after them (v003_A used train 0-599, dev 600-699).
#   sh scripts/launch_v003_B.sh > runs/v003_B/launch.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
mkdir -p runs/v003_B
C="--tag v003_B --dataset nusc --version v1 --train_logs 600 --dev_logs 100 --dev_first --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4"
$PY scripts/run.py $C --models KF-Decay BGM-motionNoCtx BGM GRU --seeds 0
echo "v003_B done"
