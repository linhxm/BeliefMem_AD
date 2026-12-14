#!/bin/sh
# v001 stage 2: 150 train / 50 val logs with LiDAR. Two balanced processes (small cache).
# run.py trains every (model x seed) it is given and skips finished ones, so seeds are split per call.
#   sh scripts/launch_v001_stage2.sh > runs/launch_v001_stage2.out 2>&1
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python
mkdir -p data/cache runs/v001_stage2
C="--tag v001_stage2 --version v2 --no_agg --threads 6 --epochs_deep 10 --epochs_mamba 5 --epochs_bgm 4 --epochs_classical 4"  # classical first ran with 1 epoch (under-fitted, archived in runs/v001_stage2/classical_1epoch), final runs use 4
$PY -c "
import sys; sys.path.insert(0,'src')
from bgm.data import build_split
build_split('data/av2','train',None,cache='data/cache/train_150_v2.pt',version='v2')
build_split('data/av2','val',None,cache='data/cache/val_50_v2.pt',version='v2')
print('v2 cache ok')" || exit 1
(
  $PY scripts/run.py $C --models BGM BGM-LM --seeds 0 1 2
  $PY scripts/run.py $C --models BGM-L BGM-M --seeds 0
) > runs/v001_stage2/p1.log 2>&1 &
(
  $PY scripts/run.py $C --models KF-Decay BF-Const BF-VisL GRU Mamba Transformer --seeds 0
  $PY scripts/run.py $C --models KF-Decay BF-VisL GRU Mamba --seeds 1 2
  $PY scripts/run.py $C --models BGM-LM-noNeg BGM-LM-meanPD BGM-LM-noVisPD BGM-LM-Decay BGM-LM-noCtx --seeds 0
) > runs/v001_stage2/p2.log 2>&1 &
wait
echo "v002 runs done"
PYTHONIOENCODING=utf-8 $PY scripts/report.py --tag v001_stage2 --n_boot 300 > runs/v001_stage2/report_stdout.txt 2>&1
echo "report done"
