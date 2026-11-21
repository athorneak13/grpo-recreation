"""Logging, checkpointing, seeding, memory settings, rollout metrics."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import torch


# ---------------------------------------------------------------- setup

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_memory(model, gradient_checkpointing: bool = True) -> None:
    """TF32 matmuls + optional gradient checkpointing (non-reentrant)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if gradient_checkpointing:
        # transformers >= 5 renamed gradient_checkpointing_enable -> activation_checkpointing_enable
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False  # generate() passes use_cache=True explicitly


def gpu_memory_stats() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        "mem/allocated_gb": torch.cuda.memory_allocated() / 2**30,
        "mem/max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
        "mem/reserved_gb": torch.cuda.memory_reserved() / 2**30,
    }


# ---------------------------------------------------------------- logging

class Logger:
    """Appends one JSON line per log() call to {run_dir}/metrics.jsonl; mirrors to wandb if enabled."""

    def __init__(self, run_dir: str | Path, config: dict | None = None, use_wandb: bool = False, project: str = "grpo-recreation"):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "metrics.jsonl"
        self._t0 = time.time()
        if config is not None:
            (self.run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self._wandb = None
        if use_wandb:
            import wandb

            # run name = run_dir's folder name, so W&B runs match runs/<name>/ on disk
            self._wandb = wandb.init(project=project, name=self.run_dir.name, config=config, dir=str(self.run_dir))

    def log(self, metrics: dict, step: int) -> None:
        row = {"step": step, "time_s": round(time.time() - self._t0, 1)}
        row.update({k: _to_py(v) for k, v in metrics.items()})
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if self._wandb is not None:
            self._wandb.log(row, step=step)

    def finish(self) -> None:
        """Close the W&B run (no-op without W&B). Call once after the training loop."""
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None

    def log_samples(self, step: int, questions: list[str], completions: list[str], rewards: list[float], n: int = 4) -> None:
        with (self.run_dir / "samples.jsonl").open("a") as f:
            for q, c, r in list(zip(questions, completions, rewards))[:n]:
                f.write(json.dumps({"step": step, "question": q, "completion": c, "reward": r}) + "\n")


def _to_py(v):
    if isinstance(v, torch.Tensor):
        return v.item() if v.numel() == 1 else v.tolist()
    return v


def rollout_metrics(rewards: torch.Tensor, completion_mask: torch.Tensor, group_size: int,
                    truncated: torch.Tensor | None = None, format_hits: torch.Tensor | None = None) -> dict:
    """Spec 'things to watch' that only depend on the rollout (not on Adam's loss).

    rewards: (N,), completion_mask: (N, L), N = num_groups * group_size, rows grouped contiguously.
    """
    r = rewards.float().view(-1, group_size)
    lengths = completion_mask.sum(-1).float()
    correct = rewards.flatten() > 0.5
    m = {
        "reward/mean": r.mean(),
        "reward/zero_std_group_frac": (r.std(dim=1, unbiased=False) == 0).float().mean(),
        "reward/all_correct_group_frac": (r.min(dim=1).values > 0.5).float().mean(),
        "reward/all_wrong_group_frac": (r.max(dim=1).values < 0.5).float().mean(),
        "len/mean": lengths.mean(),
        "len/correct_mean": lengths[correct].mean() if correct.any() else float("nan"),
        "len/wrong_mean": lengths[~correct].mean() if (~correct).any() else float("nan"),
    }
    if truncated is not None:
        m["len/truncated_frac"] = truncated.float().mean()
    if format_hits is not None:
        m["reward/format_hit_frac"] = format_hits.float().mean()
    return {k: _to_py(v) for k, v in m.items()}


# ---------------------------------------------------------------- checkpointing

def save_checkpoint(out_dir: str | Path, model, tokenizer, optimizer=None, step: int = 0, extra: dict | None = None) -> Path:
    """Saves HF weights (loadable with from_pretrained) + optimizer/RNG/step in trainer_state.pt."""
    d = Path(out_dir) / f"step_{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d, safe_serialization=True)
    tokenizer.save_pretrained(d)
    state = {
        "step": step,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "extra": extra or {},
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, d / "trainer_state.pt")
    return d


def load_trainer_state(ckpt_dir: str | Path, optimizer=None) -> dict:
    state = torch.load(Path(ckpt_dir) / "trainer_state.pt", weights_only=False)
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state


def latest_checkpoint(out_dir: str | Path) -> Path | None:
    ckpts = sorted(Path(out_dir).glob("step_*"))
    return ckpts[-1] if ckpts else None


def env_info() -> dict:
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": os.uname().nodename,
    }
