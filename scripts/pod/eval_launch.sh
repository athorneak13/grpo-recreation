#!/bin/bash
# usage: eval_launch.sh <name> <model path or HF id>
source /workspace/env.sh
cd /workspace/grpo-recreation
mkdir -p runs/eval
nohup uv run python -u eval.py eval --model "$2" --ks 1 4 8 16 --out runs/eval/$1.json > runs/eval/$1.log 2>&1 < /dev/null &
echo $! > runs/eval/$1.pid
echo "launched $1 pid $(cat runs/eval/$1.pid)"
