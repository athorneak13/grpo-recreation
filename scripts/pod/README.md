# Pod scripts

The scripts that ran every result in `runs/`, kept exactly as they ran on the RunPod pod
(1× RTX PRO 6000 Blackwell 96 GB, EU-RO-1, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`).
They assume the repo at `/workspace/grpo-recreation` on a network volume mounted at `/workspace`.

| script | what it does |
|---|---|
| `env.sh` | `source` at the start of every SSH session: uv on PATH, venv on container disk (`/root/venv-grpo`, fast imports), uv + HF caches on the volume |
| `launch.sh <run> "<TrainConfig kwargs>"` | starts one training run under `nohup` plus an `nvidia-smi` memory log, in `runs/<run>/` |
| `eval_launch.sh <name> <model>` | starts one `eval.py eval` under `nohup` → `runs/eval/<name>.json` |
| `pipeline.sh` | the chained run: re-eval base + seed 0 → train seeds 1, 2 → eval them → `compare.py` |

Setup on a fresh pod: install uv, copy the repo to `/workspace/grpo-recreation`, `source env.sh`,
`uv sync --group dev --extra wandb`, `uv run wandb login`.

## Which script produced what

| result | command |
|---|---|
| `runs/baseline.json` | `uv run python eval.py baseline --out runs/baseline.json` (by hand) |
| `runs/smoke` | 10 steps, `micro_batch_size=4`, before autocast / activation checkpointing (by hand) |
| `runs/check16` | `launch.sh check16 "num_steps=3, micro_batch_size=16, save_every=1000"` |
| `runs/grpo-g8-s0` | `launch.sh grpo-g8-s0 "num_steps=200, micro_batch_size=8, use_wandb=True"` (seed 0 = default) |
| `runs/eval/*_v0.json` | `eval_launch.sh` — first eval, before `--seed` and per-question output existed |
| `runs/grpo-g8-s1`, `-s2`, `runs/eval/{base,grpo-s0,grpo-s1,grpo-s2}.*`, `compare.*` | `pipeline.sh` |

Notes: `pipeline.sh` defines a `tr()` helper it never calls (the loop inlines the same command).
Seeds 1 and 2 used `save_every=200` (final checkpoint only) to fit the 100 GB volume.
All checkpoints were deleted after evaluation; only metrics, logs, and eval outputs remain.
