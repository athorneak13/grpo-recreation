"""Tests for Adam's logprobs.get_per_token_logprobs (do not edit logprobs.py from here)."""

import pytest
import torch

from logprobs import get_per_token_logprobs


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def reference(model, ids, am, L):
    """Straightforward version: full logits, shift by one, gather."""
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=am, position_ids=pos).logits.float()
    logp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return logp[:, -L:]


def test_shape_and_range(tiny):
    ids = torch.randint(0, 50, (3, 10))
    out = get_per_token_logprobs(tiny, ids, torch.ones_like(ids), completion_len=4)
    assert out.shape == (3, 4)
    assert out.dtype == torch.float32
    assert (out <= 0).all()


def test_matches_reference_unpadded(tiny):
    ids = torch.randint(0, 50, (2, 12))
    am = torch.ones_like(ids)
    with torch.no_grad():
        assert torch.allclose(get_per_token_logprobs(tiny, ids, am, 5), reference(tiny, ids, am, 5), atol=1e-5)


def test_off_by_one_alignment(tiny):
    """Logprob of token t must come from logits at t-1: check against a manual last-token computation."""
    ids = torch.randint(0, 50, (1, 8))
    with torch.no_grad():
        out = get_per_token_logprobs(tiny, ids, torch.ones_like(ids), completion_len=1)
        logits_prev = tiny(ids[:, :-1]).logits[0, -1].float()
    expected = torch.log_softmax(logits_prev, -1)[ids[0, -1]]
    assert out[0, 0].item() == pytest.approx(expected.item(), abs=1e-5)


def test_left_padding_matches_unpadded_row(tiny):
    """A left-padded row gives the same completion logprobs as the same row run alone."""
    row = torch.randint(1, 50, (7,))
    other = torch.randint(1, 50, (10,))
    ids = torch.stack([torch.cat([torch.zeros(3, dtype=torch.long), row]), other])
    am = torch.stack([torch.cat([torch.zeros(3, dtype=torch.long), torch.ones(7, dtype=torch.long)]), torch.ones(10, dtype=torch.long)])
    with torch.no_grad():
        batched = get_per_token_logprobs(tiny, ids, am, 4)[0]
        solo = get_per_token_logprobs(tiny, row.unsqueeze(0), torch.ones(1, 7, dtype=torch.long), 4)[0]
    assert torch.allclose(batched, solo, atol=1e-5)


def test_deterministic_ratio_is_one(tiny):
    """Spec 'mu = 1' case: same weights, same inputs -> ratio exp(logp - old_logp) == 1 exactly."""
    ids = torch.randint(0, 50, (4, 9))
    am = torch.ones_like(ids)
    with torch.no_grad():
        old = get_per_token_logprobs(tiny, ids, am, 5)
    new = get_per_token_logprobs(tiny, ids, am, 5)
    assert torch.equal(torch.exp(new - old), torch.ones_like(new))


def test_gradients_flow(tiny):
    tiny.zero_grad()
    ids = torch.randint(0, 50, (2, 8))
    get_per_token_logprobs(tiny, ids, torch.ones_like(ids), 3).sum().backward()
    assert tiny.lm_head.weight.grad is not None and tiny.lm_head.weight.grad.abs().sum() > 0
    assert tiny.model.layers[0].self_attn.q_proj.weight.grad is not None
    tiny.zero_grad()


def test_works_on_rollout_layout(tiny):
    """Rollout passes sequence_ids / attention_mask / completion_ids.shape[1]."""
    from rollout import completion_mask_from_ids

    prompt = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]])
    pmask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    comp = torch.tensor([[11, 2, 2], [12, 13, 14]])
    cmask, _ = completion_mask_from_ids(comp, [2])
    ids, am = torch.cat([prompt, comp], 1), torch.cat([pmask, cmask], 1)
    with torch.no_grad():
        out = get_per_token_logprobs(tiny, ids, am, comp.shape[1])
        ref = reference(tiny, ids, am, comp.shape[1])
    m = cmask.bool()
    assert torch.allclose(out[m], ref[m], atol=1e-5)
