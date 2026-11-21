import pytest
import torch

from rollout import completion_mask_from_ids, generate_rollouts, position_ids_from_mask
from utils import rollout_metrics

EOS = [9, 10]


def test_mask_up_to_and_including_first_eos():
    ids = torch.tensor([
        [1, 2, 9, 9, 9],    # eos at 2, then eos-as-pad
        [1, 2, 3, 4, 5],    # truncated
        [10, 9, 0, 0, 0],   # eos first token
    ])
    mask, trunc = completion_mask_from_ids(ids, EOS)
    assert mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]
    assert trunc.tolist() == [False, True, False]


def test_position_ids_left_padding():
    am = torch.tensor([[0, 0, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    assert position_ids_from_mask(am).tolist() == [[0, 0, 0, 1, 2, 2], [0, 1, 2, 3, 4, 5]]


def test_rollout_metrics():
    r = torch.tensor([1., 0, 0, 0,  1, 1, 1, 1,  0, 0, 0, 0])
    cm = torch.ones(12, 10)
    cm[0, 5:] = 0
    m = rollout_metrics(r, cm, group_size=4)
    assert m["reward/zero_std_group_frac"] == pytest.approx(2 / 3)
    assert m["reward/all_correct_group_frac"] == pytest.approx(1 / 3)
    assert m["reward/all_wrong_group_frac"] == pytest.approx(1 / 3)
    assert m["len/correct_mean"] == pytest.approx((5 + 40) / 5)


@pytest.mark.slow
def test_generate_rollouts_tiny_model():
    from transformers import AutoTokenizer, GenerationConfig, Qwen2Config, Qwen2ForCausalLM

    from data import build_prompt

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = Qwen2ForCausalLM(cfg)
    # mimic Qwen's shipped generation_config (truncating sampler + two EOS ids)
    model.generation_config = GenerationConfig.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    model.train()
    prompts = [build_prompt(tok, "hi"), build_prompt(tok, "a much longer question than the other one, really")]
    torch.manual_seed(0)
    ro = generate_rollouts(model, tok, prompts, group_size=3, max_new_tokens=8)

    assert model.training  # mode restored
    N, P = 6, ro.prompt_len
    assert ro.sequence_ids.shape[0] == N and ro.num_groups == 2
    assert torch.equal(ro.sequence_ids[:, P:], ro.completion_ids)
    # rows of a group share the prompt
    assert torch.equal(ro.sequence_ids[0, :P], ro.sequence_ids[2, :P])
    # left padding: shorter prompt is padded on the left
    assert ro.attention_mask[0, 0] == 0 and ro.attention_mask[3, 0] == 1
    assert torch.equal(ro.attention_mask[:, P:], ro.completion_mask)
    assert len(ro.completion_texts) == N

    # positions consistent with generation: a forward pass with these position_ids reproduces
    # the same logits for the completion as an unpadded forward pass on a single row.
    model.eval()
    with torch.no_grad():
        full = model(ro.sequence_ids, attention_mask=ro.attention_mask, position_ids=ro.position_ids).logits
        real = ro.attention_mask[0].bool()
        solo = model(ro.sequence_ids[0, real].unsqueeze(0)).logits
    assert torch.allclose(full[0, real], solo[0], atol=1e-4)
