#!/bin/bash
# usage: launch.sh <run_name> <TrainConfig kwargs>
set -e
source /workspace/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/grpo-recreation
RUN=$1; shift
mkdir -p runs/$RUN
nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 2 > runs/$RUN/gpu.csv 2>&1 < /dev/null &
echo $! > runs/$RUN/gpu.pid
nohup uv run python -u -c "from train import train, TrainConfig; train(TrainConfig(run_dir=\"runs/$RUN\", $*))" > runs/$RUN/train.log 2>&1 < /dev/null &
echo $! > runs/$RUN/train.pid
echo "launched $RUN pid $(cat runs/$RUN/train.pid)"
