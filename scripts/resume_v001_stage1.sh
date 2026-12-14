#!/bin/sh
# Resume v001 phase 2. run.py skips any (model, seed) whose records_*.npz already exists,
# so this only trains what is missing, then builds the report.
# One process only: with VS Code open the machine has < 1 GB free RAM.
#   sh scripts/resume_v001_stage1.sh > runs/resume_v001_stage1.out 2>&1
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python
COMMON="--tag v001_stage1 --no_agg --threads 12 --epochs_deep 6 --epochs_mamba 3 --epochs_bgm 2 --epochs_classical 1"
$PY scripts/run.py $COMMON --models GRU Transformer BGM KF-T KF-Decay BF-Const BF-Vis --seeds 1 2 > runs/v001_stage1/p2_resume.log 2>&1
echo "phase 2 done"
PYTHONIOENCODING=utf-8 $PY scripts/report.py --tag v001_stage1 --n_boot 300 > runs/v001_stage1/report_stdout.txt 2>&1
echo "report done"
