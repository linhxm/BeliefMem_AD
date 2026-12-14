#!/bin/sh
# v002 GĐ0: LiDAR summaries for all 150 val logs and the first 300 train logs (existing logs are skipped).
cd "$(dirname "$0")/.."
export PYTHONPATH=src
./.venv/Scripts/python -m bgm.lidar data/av2 val 150
./.venv/Scripts/python -m bgm.lidar data/av2 train 300
echo "lidar done"
