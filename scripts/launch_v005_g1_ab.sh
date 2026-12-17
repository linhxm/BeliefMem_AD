#!/bin/sh
# v005 G1 (leave one city out) and the BGM3 ablations, docs/v005.md (settings of Part IV, seed 0).
#  G1: train on one city's train scenes, evaluate on all 150 val scenes (split by city afterwards)
#  ablations: train on train scenes 0-599 (tag v003_A), then evaluate on val (tag v005_val)
#   sh scripts/launch_v005_g1_ab.sh > runs/v005_g1_ab.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
E="--dataset nusc --version v1 --no_agg --threads ${THREADS:-12} --epochs_bgm 8 --epochs_deep 20 --epochs_mamba 10 --epochs_classical 4 --seeds 0"
for c in boston singapore; do
  $PY scripts/run.py --tag v005_g1_$c --city $c --val_logs 150 $E --models KF-Decay GRU BGM-robust-beta BGM3
  echo "v005 G1 $c done"
done
$PY scripts/run.py --tag v003_A --train_logs 600 --dev_logs 100 $E --models BGM3-noS BGM3-fixPi BGM3-noPartial BGM3-noCal
$PY scripts/reeval.py --dataset nusc --src v003_A --tag v005_val --split val --n 150 --threads ${THREADS:-12} \
    --models BGM3-noS BGM3-fixPi BGM3-noPartial BGM3-noCal
echo "v005 ablations done"
