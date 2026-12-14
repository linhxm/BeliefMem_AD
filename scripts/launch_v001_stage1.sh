#!/bin/sh
# v001: AV2 train (700 logs) -> val (150 logs). Machine: 16 threads, 7.8 GB RAM -> 2 processes.
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python
mkdir -p data/cache runs/v001_stage1
COMMON="--tag v001_stage1 --no_agg --threads 6 --epochs_deep 6 --epochs_mamba 3 --epochs_bgm 2 --epochs_classical 1"

# 0) re-save caches in slim form (nearest 64 occluders, X float16) to cut RAM
$PY -c "
import sys, torch; sys.path.insert(0,'src')
from bgm.data import build_split
for s in ('train','val'):
    L = build_split('data/av2', s, None, cache=f'data/cache/{s}_{150 if s == 'val' else 700}.pt')
    torch.save(L, f'data/cache/{s}_{150 if s == 'val' else 700}.pt'); print(s, 'slim cache saved', flush=True)" || exit 1

# phase 1: every model, seed 0
$PY scripts/run.py $COMMON --models BGM BGM-noNeg BGM-meanPD BGM-noVisPD BGM-Decay --seeds 0 > runs/v001_stage1/p1a.log 2>&1 &
$PY scripts/run.py $COMMON --models KF-T KF-Decay BF-Const BF-Vis GRU Transformer Mamba GRU-pure Transformer-pure Mamba-pure BGM-noCtx --seeds 0 > runs/v001_stage1/p1b.log 2>&1 &
wait
echo "phase 1 done"
# phase 2: seeds 1, 2 for the main comparison
$PY scripts/run.py $COMMON --models BGM KF-T KF-Decay BF-Const BF-Vis --seeds 1 2 > runs/v001_stage1/p2a.log 2>&1 &
$PY scripts/run.py $COMMON --models Mamba GRU Transformer --seeds 1 2 > runs/v001_stage1/p2b.log 2>&1 &
wait
echo "phase 2 done"
