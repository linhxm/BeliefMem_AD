#!/bin/sh
# v004 GĐ1 (exploration, seed 0): frame rate x detector realism.
#   cell B: AV2 v1 at 2 Hz (stride 5), same logs and epochs as runs/v002_eff140 (cell A, 10 Hz)
#   cell C: nuScenes train 600 / dev 100 with the simulated detector (miss curve fitted to CenterPoint), as runs/v003_A (cell D)
#   sh scripts/launch_v004.sh > runs/v004.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
B="--tag v004_A --version v1 --train_logs 140 --stride 5 --no_agg --threads ${THREADS:-12} --epochs_bgm 10 --epochs_deep 30 --epochs_mamba 15 --epochs_classical 5"
$PY scripts/run.py $B --models KF-Decay BGM BGM-motionNoCtx GRU --seeds 0
echo "v004_A done"
C="--tag v004_B --dataset nusc --nusc_sim --version v1 --train_logs 600 --dev_logs 100 --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4"
$PY scripts/run.py $C --models KF-Decay BGM BGM-motionNoCtx GRU --seeds 0
echo "v004_B done"
