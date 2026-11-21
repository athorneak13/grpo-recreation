import pytest

from data import Example, batches, build_prompt, user_message


def test_user_message():
    assert user_message("What is 2+2?") == "What is 2+2?\nPlease reason step by step, and put your final answer within \\boxed{}."


def test_batches_drop_last_and_cover():
    exs = [Example(str(i), str(i), i) for i in range(10)]
    bs = list(batches(exs, 3, seed=1))
    assert len(bs) == 3 and all(len(b) == 3 for b in bs)
    assert len({e.idx for b in bs for e in b}) == 9


@pytest.mark.slow
def test_chat_template_qwen():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    p = build_prompt(tok, "What is 2+2?")
    assert p.endswith("<|im_start|>assistant\n")
    assert "within \\boxed{}." in p
