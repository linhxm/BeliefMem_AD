#!/bin/sh
# v002 GĐ0: LiDAR summaries for the first 300 train logs, then all 150 val logs (existing logs are skipped).
# Train first (14/12): exploration evaluates on held-out train logs; val is kept for the final run.
cd "$(dirname "$0")/.."
export PYTHONPATH=src
./.venv/Scripts/python -m bgm.lidar data/av2 train 300
./.venv/Scripts/python -m bgm.lidar data/av2 val 150
echo "lidar done"
