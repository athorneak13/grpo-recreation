# GRPO recreation

Learning project: implement GRPO (DeepSeekMath, arXiv 2402.03300, eq. 3) from scratch on a ~1.5B model, GSM8K, rule-based reward. Full spec: docs/spec.md.

## Hard rule: Adam writes the GRPO core
Do NOT write or edit these files. Review them, explain issues, and write tests for them only:
- logprobs.py
- advantages.py
- loss.py
- train.py

If a task would require changing one of them, stop and describe the change instead of making it.

## Claude writes
data.py, reward.py, rollout.py, eval.py, logging/checkpointing, and tests (tests/).
Tests for Adam's files use the hand-computed cases in docs/spec.md.

## Conventions
- PyTorch + HF transformers, no TRL for the core.
- bf16 model, fp32 master weights + AdamW.
- Keep functions small and pure where possible so they can be unit-tested.