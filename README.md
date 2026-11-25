# GRPO recreation

GRPO (Group Relative Policy Optimization, from the DeepSeekMath paper, [arXiv 2402.03300](https://arxiv.org/abs/2402.03300), eq. 3) implemented from scratch in PyTorch and run on `Qwen2.5-1.5B-Instruct` with GSM8K. The goal was to learn how the objective works by building it, not to reproduce the paper's numbers.

The GRPO core was written by hand: `logprobs.py`, `advantages.py`, `loss.py` and `train.py`. Everything around it (data loading, reward, sampling, eval, logging, tests, pod scripts) was written with Claude Code. No TRL.

## Results

Three training runs (seeds 0, 1, 2), each 200 steps, evaluated on all 1,319 GSM8K test questions against the untrained model:

| metric | base | GRPO (mean ± std, 3 seeds) | change |
|---|---|---|---|
| greedy | 73.3 | 75.6 ± 0.8 | +2.3 |
| Pass@1 (T = 0.7) | 69.7 | 73.6 ± 0.2 | +3.9 |
| Pass@4 | 88.0 | 88.8 ± 0.1 | +0.8 |
| Pass@16 | 95.7 | 95.2 ± 0.5 | −0.5 |
| Maj@4 | 78.6 | 80.0 ± 0.2 | +1.4 |
| Maj@16 | 84.7 | 84.6 ± 0.2 | −0.1 |

GRPO made the model's first answer better and did nothing for its best of 16. Pass@1 went up by 3.8 to 4.1 points in every seed. Greedy accuracy went up in every seed too, but by different amounts: seeds 0 and 2 gained 2.7 and 2.8 points (McNemar p = 0.006 and 0.003), and seed 1 gained 1.4 (p = 0.17, not significant alone). At K = 16 neither Pass@K nor Maj@K moved.

The paper's Fig. 7 shows RL raising Maj@K while leaving Pass@K flat. Here Pass@K was flat as well, but Maj@K only rose at small K. That's at this scale (1.5B model, 200 steps, GSM8K only), so it doesn't say much about the paper's setup.

The questions where greedy answers changed were mostly coin flips. For seed 0, the 95 questions it fixed and the 60 it broke both sat at about 8 of 16 sampled answers correct, for the base model and the trained one. Questions the base model already got right became a little more reliable (13.8 → 14.5 of 16 correct). Questions it got wrong barely changed (3.5 → 3.7).

The per-seed paired tests are in [`runs/eval/compare.txt`](runs/eval/compare.txt), and each model's eval numbers are in `runs/eval/{base,grpo-s0,grpo-s1,grpo-s2}.json`. Training curves for each seed are in `runs/grpo-g8-s{0,1,2}/metrics.jsonl`, one JSON line per step. Everything else in `runs/` (logs, per-question outputs) is gitignored.

## Setup

| | paper (§4.2) | here |
|---|---|---|
| model | DeepSeekMath-Instruct 7B | `Qwen/Qwen2.5-1.5B-Instruct` |
| data | ~144K GSM8K + MATH questions | `openai/gsm8k` train split, 7,473 questions |
| reward | trained 7B reward model | 1.0 if the last `\boxed{}` matches the answer after `####`, else 0.0 |
| G (samples per question) | 64 | 8 |
| batch | 1024 | 32 questions × 8 = 256 completions |
| β (KL) / ε (clip) / LR | 0.04 / not stated / 1e-6 | 0.04 / 0.2 / 1e-6 |
| μ (updates per batch) | 1 | 1 |
| max new tokens | 1024 | 512 |
| precision | not stated | bf16 compute (autocast), fp32 master weights and AdamW |

Each run took about 1.55 hours on one RTX PRO 6000 (96 GB) on RunPod, at about 28 seconds per step. The whole project, including the baseline, smoke tests and evals, used about 9 hours of pod time (about $24).

`docs/spec.md` has the full plan, the objective written out, and the hand-computed test cases.

## Running it

```bash
uv sync --group dev                      # add --extra wandb for W&B logging
uv run pytest -q                         # 74 tests; a few download the Qwen tokenizer

uv run python eval.py baseline --out runs/baseline.json
uv run python -c "from train import train, TrainConfig; train(TrainConfig(run_dir='runs/s0', micro_batch_size=8))"
uv run python eval.py eval --model runs/s0/checkpoints/step_000200 --out runs/eval/s0.json
uv run python eval.py eval --model Qwen/Qwen2.5-1.5B-Instruct --out runs/eval/base.json
uv run python compare.py runs/eval/base.json runs/eval/s0.json
```

The runs used `micro_batch_size=8`. The default of 16 peaked at 82.9 GB in a 3-step test, which is too close to 96 GB for 200 steps. Training needs a GPU with at least 80 GB; `micro_batch_size=8` peaked at 60 GB.

`scripts/pod/` has the exact scripts that ran everything on the pod, and its README lists which command produced which result.

## Files

| file | what it does |
|---|---|
| `logprobs.py` | per-token log π(o_t \| q, o_<t), running `lm_head` only on completion positions |
| `advantages.py` | group-relative advantages: (r − mean) / (std + 1e-8) within each group of G |
| `loss.py` | ratio, clip, KL estimator (x − log x − 1), 1/\|o_i\| and 1/G averaging |
| `train.py` | the Algorithm 1 loop: sample, reward, advantages, chunked no-grad passes for π_old and π_ref, μ updates with gradient accumulation |
| `data.py` | GSM8K loading, prompt and chat template |
| `reward.py` | `\boxed{}` extraction and answer normalization |
| `rollout.py` | batched sampling with left-padded prompts and completion masks |
| `eval.py` | greedy accuracy, Pass@K, Maj@K, the pre-training baseline check, per-question output |
| `compare.py` | McNemar tests and bootstrap intervals between eval runs on the same questions |
| `utils.py` | logging (JSONL and W&B), checkpoints, seeding, memory settings |

## Things that went wrong or were surprising

- The first smoke run ran out of memory in step 0's backward pass. The policy was running fully in fp32 with no activation checkpointing. Adding bf16 autocast and activation checkpointing made steps 2.4× faster (66 s → 28 s).
- With bf16 compute, KL stayed flat for the first few steps. At lr = 1e-6 each update is smaller than bf16 can resolve, so the bf16 copy of the weights only changes once the fp32 master weights have built up several steps' worth.
- Qwen's default `generation_config` samples with `top_k=20`, `top_p=0.8` and `repetition_penalty=1.05`. Those are turned off in `rollout.py`, because otherwise the completions don't come from π_old and the ratio and KL are wrong.
- Training reward rose from about 0.75 to about 0.85 in the first 50 steps and then plateaued. By the end, about 65% of groups were all correct or all wrong, so they had zero advantage and gave no gradient.
- Completions got shorter during training (correct answers 283 → 237 tokens), not longer. The length-bias effect that 1/|o_i| averaging is criticized for (Dr. GRPO) didn't show up here.
- About 2 points of the training reward gain came from the model learning to always use `\boxed{}` (format hit rate 96.7% → 98.7%). On the test set, format accounts for at most 0.8 points of the greedy gain.
