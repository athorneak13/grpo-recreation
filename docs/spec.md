# GRPO recreation — spec

Goal: learn GRPO's mechanics by implementing the objective from scratch (DeepSeekMath, Shao et al. 2024, arXiv 2402.03300, §4.1), at small scale. Not a reproduction of the paper's numbers.

## Division of labor (mirrored in the repo CLAUDE.md)

**Adam writes — Claude Code must NOT write or edit these, only review and test them:**
- `logprobs.py` — per-token log π(o_t | q, o_<t) gather + completion mask, for π_θ, π_old, π_ref
- `advantages.py` — group-relative Â
- `loss.py` — ratio, clip, KL estimator, 1/|o_i| and 1/G averaging
- `train.py` — the Algorithm 1 loop (π_old / π_ref / π_θ handling)

**Claude Code writes:**
- `data.py` — GSM8K loading, prompt + chat template
- `reward.py` — `\boxed{}` parser + normalization, with tests
- `rollout.py` — batched `generate`, padding, EOS handling, returns token ids + mask
- `eval.py` — greedy accuracy, Pass@K, Maj@K (paper Fig. 7)
- logging, checkpointing, memory settings
- unit tests for Adam's files using the hand-computed cases below

## Setup

| | paper (§4.2) | ours |
|---|---|---|
| model | DeepSeekMath-Instruct 7B | `Qwen/Qwen2.5-1.5B-Instruct` (general instruct, no math RL yet). Fallback: `Qwen/Qwen2.5-Math-1.5B-Instruct` (84.8% GSM8K CoT per its tech report; already RL-trained, less headroom) |
| GPU | — | 1× RTX PRO 6000 (96 GB), RunPod |
| data | ~144K GSM8K + MATH CoT questions from their SFT set (not released) | `openai/gsm8k`, config `main`, train split; ground truth = number after `####` |
| reward | trained 7B reward model (not released) | rule: last `\boxed{}` matches ground truth → 1.0, else 0.0 |
| G (samples per question) | 64 | 8 (raise to 16 if memory allows) |
| β (KL coef) | 0.04 | 0.04 |
| ε (clip) | not stated in paper | 0.2 (PPO standard) |
| policy LR | 1e-6 | 1e-6 |
| μ (updates per rollout batch) | 1 | 1; then try 2 to watch the clip activate |
| max length | 1024 | 512 new tokens |
| batch | 1024 | ~32 questions × G |
| iterative RL (outer I loop) | 2 iterations, RM retrained | I = 1 (no reward model to retrain) |
| sampling temperature | not stated for training | 1.0 (our choice) |
| precision | — | bf16 weights/activations, fp32 master weights + AdamW |

Prompt: `"{question}\nPlease reason step by step, and put your final answer within \boxed{}."` via the model's chat template.

## Objective (eq. 3, outcome supervision)

For each question q, sample G completions o_1..o_G from π_old.

- Â_i = (r_i − mean(r)) / (std(r) + 1e-8), same value for every token of o_i
- ρ_{i,t} = π_θ(o_{i,t} | ·) / π_old(o_{i,t} | ·) (compute as exp of log-prob difference)
- KL_{i,t} = x − log x − 1, with x = π_ref(o_{i,t} | ·) / π_θ(o_{i,t} | ·)
- per token: min(ρ·Â, clip(ρ, 1−ε, 1+ε)·Â) − β·KL
- average over tokens of o_i (1/|o_i|, masked), then over the G completions (1/G); loss = −objective

## Test cases (hand-computed during the walkthrough)

| test | input | expected |
|---|---|---|
| advantage | r = [1, 0, 0, 0] (population std) | Â ≈ [+1.73, −0.58, −0.58, −0.58] |
| advantage, all equal | r = [1, 1, 1, 1] | Â = [0, 0, 0, 0] (needs the ε in the denominator) |
| advantage, scale-invariance | r = [0.9, 0.8, 0.8, 0.8] | same Â as [1, 0, 0, 0] |
| clip, positive Â | π_old = 0.20, π_θ = 0.30, Â = +1.73 | ratio 1.5 → counted as 1.2; term ≈ 2.08; zero grad wrt ratio |
| clip, negative Â | π_old = 0.20, π_θ = 0.10, Â = −0.6 | ratio 0.5 → counted as 0.8; term = −0.48 |
| inside clip | ratio 1.1, Â = 0.4 | term = 0.44 |
| KL | π_ref = 0.20, π_θ = 0.30 | ≈ 0.072 |
| KL, no drift | π_ref = π_θ | 0 |
| μ = 1 | first update after π_old ← π_θ | ratio = 1 exactly for every token |
| length weighting | Â = −1, lengths 10 vs 100 | per-token weight 0.1 vs 0.01 |

Reward parser cases: `\boxed{72}`/72 → 1; `\boxed{1,200}`/1200 → 1; `\boxed{\$5}`/5 → 1; `\boxed{71}`/72 → 0; no box → 0.

## Before training: baseline check

Run the starting model on ~200 train questions with G = 8. Record:
- greedy accuracy on the GSM8K test split
- fraction of groups that are all-correct or all-wrong (std = 0 → Â = 0 → no policy signal)

If most groups have std = 0, pick a model with more headroom on GSM8K. If the general model rarely uses `\boxed{}`, most rewards will be 0 for format reasons, not math — check format-hit rate too, and switch to the Math-Instruct fallback if it's low.

## Things to watch in training

- mean reward per step, and fraction of zero-std groups
- mean KL to π_ref
- fraction of tokens clipped (should be 0 when μ = 1)
- mean completion length on correct vs. wrong answers (1/|o_i| length bias, Dr. GRPO critique)
- eval: greedy accuracy, Pass@K and Maj@K at K = 1, 4, 8, 16 (does RL lift Maj@K but not Pass@K, as in Fig. 7?)