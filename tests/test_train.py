"""Smoke + correctness tests for Adam's train.train_step on a tiny random Qwen2 (CPU)."""

import copy

import pytest
import torch

import train as train_mod
from data import Example
from train import TrainConfig, train_step

pytestmark = pytest.mark.slow  # needs the Qwen tokenizer (cached after first download)


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")


def tiny_model(tok, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    return Qwen2ForCausalLM(cfg)


BATCH = [Example("What is 1+1?", "2", 0), Example("What is 2+3?", "5", 1)]
G = 4  # N = 8 rows


@pytest.fixture
def fake_rewards(monkeypatch):
    """Random-init model never boxes an answer; force mixed rewards so advantages are nonzero."""
    monkeypatch.setattr(train_mod, "rewards", lambda texts, answers: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0])


def run_step(tok, micro_batch_size, mu=1, optimizer_cls=torch.optim.SGD, lr=1.0):
    policy = tiny_model(tok)
    ref = copy.deepcopy(policy).requires_grad_(False).eval()
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    opt = optimizer_cls(policy.parameters(), lr=lr)
    cfg = TrainConfig(G=G, mu=mu, max_new_tokens=6, micro_batch_size=micro_batch_size)
    torch.manual_seed(123)  # same rollout every call
    out = train_step(policy, ref, opt, tok, BATCH, cfg)
    return policy, ref, before, out


def test_runs_and_updates_policy_only(tok, fake_rewards):
    policy, ref, before, _ = run_step(tok, micro_batch_size=4)
    moved = any(not torch.equal(before[k], v) for k, v in policy.state_dict().items())
    assert moved, "policy weights did not change"
    assert all(torch.equal(before[k], v) for k, v in ref.state_dict().items()), "reference model changed"
    assert all(torch.isfinite(p).all() for p in policy.parameters())


def test_microbatching_does_not_change_the_update(tok, fake_rewards):
    """Chunked gradient accumulation must equal one full-batch backward (SGD so scale matters)."""
    full, _, before, _ = run_step(tok, micro_batch_size=8)    # one chunk
    chunked, _, _, _ = run_step(tok, micro_batch_size=2)      # four chunks
    uneven, _, _, _ = run_step(tok, micro_batch_size=3)       # chunks of 3, 3, 2
    for k in before:
        d_full = full.state_dict()[k] - before[k]
        assert torch.allclose(chunked.state_dict()[k] - before[k], d_full, atol=1e-6), f"{k}: 2-row chunks differ"
        assert torch.allclose(uneven.state_dict()[k] - before[k], d_full, atol=1e-6), f"{k}: uneven chunks differ"


def test_update_matches_full_batch_loss(tok, fake_rewards):
    """The SGD step equals -lr * grad of grpo_loss computed on all N rows at once."""
    from advantages import group_advantages
    from logprobs import get_per_token_logprobs
    from loss import grpo_loss
    from rollout import generate_rollouts
    from data import build_prompt

    policy, _, before, _ = run_step(tok, micro_batch_size=2, lr=1.0)

    ref_policy = tiny_model(tok)
    torch.manual_seed(123)
    ro = generate_rollouts(ref_policy, tok, [build_prompt(tok, e.question) for e in BATCH], G, max_new_tokens=6)
    L = ro.completion_ids.shape[1]
    adv = group_advantages(torch.tensor([1.0, 0, 0, 0, 0, 1, 1, 0]), G)
    with torch.no_grad():
        old = get_per_token_logprobs(ref_policy, ro.sequence_ids, ro.attention_mask, L)
    logp = get_per_token_logprobs(ref_policy, ro.sequence_ids, ro.attention_mask, L)
    grpo_loss(logp, old, old, adv, ro.completion_mask).backward()
    k = "lm_head.weight"
    expected = -ref_policy.lm_head.weight.grad
    assert torch.allclose(policy.state_dict()[k] - before[k], expected, atol=1e-6)


def test_train_end_to_end_writes_logs(tok, tmp_path):
    """train() runs 2 steps on the tiny model and writes config.json + one metrics row per step."""
    import json

    from train import train

    policy = tiny_model(tok)
    ref = copy.deepcopy(policy)
    examples = [Example(f"What is {i}+{i}?", str(2 * i), i) for i in range(6)]
    cfg = TrainConfig(questions_per_step=2, G=4, mu=1, max_new_tokens=6, micro_batch_size=3,
                      num_steps=2, run_dir=str(tmp_path / "run"))
    torch.manual_seed(0)
    train(cfg, policy=policy, ref_model=ref, tokenizer=tok, examples=examples)

    run = tmp_path / "run"
    config = json.loads((run / "config.json").read_text())
    assert config["G"] == 4 and config["num_steps"] == 2

    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 1]
    for key in ("reward/mean", "reward/zero_std_group_frac", "reward/format_hit_frac", "kl", "clip_frac", "loss", "len/mean"):
        assert key in rows[0], f"missing metric {key}"
    assert rows[0]["kl"] == pytest.approx(0.0, abs=1e-6)   # policy == ref before any update
    assert all(r["clip_frac"] == 0.0 for r in rows)        # mu = 1: ratio is exactly 1
    assert not ref.training and not any(p.requires_grad for p in ref.parameters())

    # final step always checkpoints; weights reload with from_pretrained, trainer state has the optimizer
    from transformers import AutoModelForCausalLM

    ckpt = run / "checkpoints" / "step_000002"
    assert (ckpt / "trainer_state.pt").exists()
    reloaded = AutoModelForCausalLM.from_pretrained(ckpt)
    assert torch.equal(reloaded.lm_head.weight, policy.lm_head.weight)
    assert "optimizer" in torch.load(ckpt / "trainer_state.pt", weights_only=False)
