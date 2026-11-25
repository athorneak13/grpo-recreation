#!/bin/bash
# Re-eval base + seed0 (per-question) -> train seed1 -> train seed2 -> eval seeds 1,2 -> compare.
source /workspace/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/grpo-recreation
mkdir -p runs/eval
stage() { echo "$(date -u +%H:%M:%S) STAGE $*" >> runs/pipeline.status; }
ev() { uv run python -u eval.py eval --model "$2" --ks 1 4 8 16 --seed 0 --out runs/eval/$1.json > runs/eval/$1.log 2>&1; }
tr() { uv run python -u -c "from train import train, TrainConfig; train(TrainConfig(run_dir=\"runs/$1\", seed=$2, num_steps=200, micro_batch_size=8, save_every=200, use_wandb=True))" > /dev/null 2> runs/$1.err; }

stage "1 eval base + seed0 (parallel)"
mkdir -p runs/grpo-g8-s1 runs/grpo-g8-s2
ev base Qwen/Qwen2.5-1.5B-Instruct & P1=$!
ev grpo-s0 runs/grpo-g8-s0/checkpoints/step_000200 & P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 -ne 0 ] || [ $R2 -ne 0 ] && { stage "FAILED eval base/s0 ($R1,$R2)"; exit 1; }

for S in 1 2; do
  stage "2 train seed $S"
  uv run python -u -c "from train import train, TrainConfig; train(TrainConfig(run_dir=\"runs/grpo-g8-s$S\", seed=$S, num_steps=200, micro_batch_size=8, save_every=200, use_wandb=True))" > runs/grpo-g8-s$S/train.log 2>&1 \
    || { stage "FAILED train seed $S"; exit 1; }
done

stage "3 eval seeds 1,2 (parallel)"
ev grpo-s1 runs/grpo-g8-s1/checkpoints/step_000200 & P1=$!
ev grpo-s2 runs/grpo-g8-s2/checkpoints/step_000200 & P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 -ne 0 ] || [ $R2 -ne 0 ] && { stage "FAILED eval s1/s2 ($R1,$R2)"; exit 1; }

stage "4 compare"
uv run python compare.py runs/eval/base.json runs/eval/grpo-s0.json runs/eval/grpo-s1.json runs/eval/grpo-s2.json \
  --out runs/eval/compare.json > runs/eval/compare.txt 2>&1
stage "DONE"
