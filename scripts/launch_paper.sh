#!/bin/sh
# Paper experiments. Every model trained from scratch on all nuScenes train scenes (CenterPoint detections),
# evaluated on the 150 val scenes; fixed settings (scripts/run.py defaults: BeliefMem-family / BGM 8 epochs lr 3e-3,
# deep 20 epochs (Mamba 10) lr 2e-3, classical 4 epochs lr 3e-2); nothing is tuned on val.
#   S1 main comparison, seeds 0-2       runs/main
#   S2 ablations, seeds 0-2             runs/ablation   (reference: BeliefMem in runs/main)
#   S3 one-city training, seeds 0-2     runs/city_boston, runs/city_singapore
#   S4 data efficiency (10/25/50 % of the train scenes, random subset), seeds 0-2   runs/frac<p>
#   S5 main comparison, seeds 3-4       runs/main
#   sh scripts/launch_paper.sh > runs/paper.out 2>&1
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/Scripts/python}
R="$PY scripts/run.py --threads ${THREADS:-12}"
MAIN="KF-Decay BF-Const BF-Vis IMM-Bern GRU Transformer Mamba BGM BGM-robust-beta BeliefMem"
ABL="BeliefMem-noS BeliefMem-C BeliefMem-fixPi BeliefMem-noPartial BeliefMem-noCal BGM-robust-beta-noNeg"
CITY="KF-Decay IMM-Bern GRU Mamba BGM-robust-beta BeliefMem"
FRAC="KF-Decay IMM-Bern GRU BeliefMem"
for s in 0 1 2; do $R --tag main --models $MAIN --seeds $s; echo "S1 seed $s done"; done
for s in 0 1 2; do $R --tag ablation --models $ABL --seeds $s; echo "S2 seed $s done"; done
for s in 0 1 2; do
  for c in boston singapore; do $R --tag city_$c --city $c --models $CITY --seeds $s; done
  echo "S3 seed $s done"
done
for s in 0 1 2; do
  for p in 10 25 50; do $R --tag frac$p --train_frac 0.$p --models $FRAC --seeds $s; done
  echo "S4 seed $s done"
done
for s in 3 4; do $R --tag main --models $MAIN --seeds $s; echo "S5 seed $s done"; done
echo "paper experiments done"
