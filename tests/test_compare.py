import math

import pytest
import torch

from compare import across_runs, compare_runs, mcnemar_exact, paired_binary, paired_bootstrap_ci
from eval import per_question_path, read_per_question, write_per_question


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)
    # 7 vs 2: two-sided = 2 * P(X <= 2 | n=9, p=.5)
    assert mcnemar_exact(7, 2) == pytest.approx(2 * (1 + 9 + 36) / 512)
    assert mcnemar_exact(2, 7) == mcnemar_exact(7, 2)  # symmetric


def test_mcnemar_same_net_gain_different_evidence():
    # the example from the walkthrough: both are +35 net, very different strength
    assert mcnemar_exact(60, 25) < 0.001
    assert 0.01 < mcnemar_exact(150, 115) < 0.05


def test_paired_bootstrap_constant_and_centered():
    mean, lo, hi = paired_bootstrap_ci([0.25] * 50, n_boot=500)
    assert mean == lo == hi == 0.25
    diffs = [1.0, -1.0] * 200
    mean, lo, hi = paired_bootstrap_ci(diffs, n_boot=2000)
    assert mean == 0 and lo < 0 < hi


def test_paired_binary_counts():
    ref = [True, True, False, False, True]
    new = [True, False, True, True, True]
    r = paired_binary(ref, new)
    assert (r["fixed"], r["broken"]) == (2, 1)
    assert r["diff"] == pytest.approx(1 / 5)


def _row(idx, answer, greedy_correct, preds):
    return {"idx": idx, "question": f"q{idx}", "answer": answer, "greedy_pred": None,
            "greedy_correct": greedy_correct, "sample_preds": preds, "n_samples": len(preds),
            "n_correct": sum(p == answer for p in preds)}


def test_compare_runs_end_to_end():
    ref = {0: _row(0, "5", False, ["5", "6", "6", "6"]),   # maj wrong, pass right
           1: _row(1, "7", True, ["7", "7", "7", "1"]),
           2: _row(2, "9", False, ["1", "2", "3", "4"])}
    new = {0: _row(0, "5", True, ["5", "5", "5", "6"]),    # fixed on greedy and maj
           1: _row(1, "7", True, ["7", "7", "7", "7"]),
           2: _row(2, "9", False, ["2", "9", "3", "4"])}   # fixed on pass@4 only (4-way tie -> first seen "2")
    c = compare_runs(ref, new)
    assert c["greedy"]["fixed"] == 1 and c["greedy"]["broken"] == 0
    assert c["maj@4"]["fixed"] == 1
    assert c["pass@4"]["fixed"] == 1
    assert c["pass@1"]["diff"] == pytest.approx(((3 - 1) + (4 - 3) + (1 - 0)) / 4 / 3)


def test_compare_runs_rejects_mismatched_questions():
    with pytest.raises(ValueError):
        compare_runs({0: _row(0, "1", True, ["1"])}, {1: _row(1, "1", True, ["1"])})


def test_across_runs_mean_std():
    s = across_runs([{"eval/greedy_acc": 0.75}, {"eval/greedy_acc": 0.77}, {"eval/greedy_acc": 0.76, "model": "x"}])
    assert s["eval/greedy_acc"]["mean"] == pytest.approx(0.76)
    assert s["eval/greedy_acc"]["std"] == pytest.approx(0.01)


def test_per_question_roundtrip(tmp_path):
    out = str(tmp_path / "x.json")
    assert per_question_path(out).endswith("x.per_question.jsonl")
    rows = {3: _row(3, "4", True, ["4"]), 1: _row(1, "2", False, ["3"])}
    write_per_question(per_question_path(out), rows)
    assert read_per_question(per_question_path(out)) == rows


@pytest.mark.slow
def test_eval_fills_per_question_tiny_model():
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    from data import Example
    from eval import greedy_accuracy, sampled_metrics

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
    exs = [Example("What is 1+1?", "2", 10), Example("What is 2+2?", "4", 11)]
    pq = {}
    greedy_accuracy(model, tok, exs, max_new_tokens=4, per_question=pq)
    sampled_metrics(model, tok, exs, ks=[1, 2], max_new_tokens=4, per_question=pq)
    assert sorted(pq) == [10, 11]
    for row in pq.values():
        assert {"greedy_correct", "greedy_text", "sample_preds", "n_correct", "n_samples"} <= row.keys()
        assert row["n_samples"] == 2 and len(row["sample_preds"]) == 2
