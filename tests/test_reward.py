import pytest

from reward import extract_last_boxed, normalize_answer, parse_gsm8k_answer, reward


# spec cases
@pytest.mark.parametrize("completion,gt,expected", [
    (r"so \boxed{72}", "72", 1.0),
    (r"\boxed{1,200}", "1200", 1.0),
    (r"\boxed{\$5}", "5", 1.0),
    (r"\boxed{71}", "72", 0.0),
    ("the answer is 72", "72", 0.0),
])
def test_spec_cases(completion, gt, expected):
    assert reward(completion, gt) == expected


@pytest.mark.parametrize("completion,gt,expected", [
    (r"\boxed{5} wait no \boxed{6}", "6", 1.0),         # last box wins
    (r"\boxed{5} wait no \boxed{6}", "5", 0.0),
    (r"\boxed{\frac{1}{2}}", "0.5", 1.0),               # nested braces
    (r"\boxed{72.00}", "72", 1.0),
    (r"\boxed{ 72 }", "72", 1.0),
    (r"\boxed{\text{72 dollars}}", "72", 1.0),
    (r"\boxed{18 dollars}", "18", 1.0),
    (r"\boxed{50\%}", "50", 1.0),
    (r"\boxed{-3}", "-3", 1.0),
    (r"\boxed{-3}", "3", 0.0),
    (r"\boxed{$1,000,000$}", "1000000", 1.0),
    (r"\boxed{}", "0", 0.0),                              # empty box
    (r"\boxed{72", "72", 0.0),                            # truncated, unbalanced
    (r"\boxed{7} then \boxed{72", "7", 1.0),              # unbalanced last box -> fall back to earlier
])
def test_edge_cases(completion, gt, expected):
    assert reward(completion, gt) == expected


def test_extract_nested():
    assert extract_last_boxed(r"x \boxed{\frac{3}{4}} y") == r"\frac{3}{4}"
    assert extract_last_boxed("no box") is None


def test_normalize_numbers():
    assert normalize_answer("1,200") == "1200"
    assert normalize_answer("3.50") == "7/2"
    assert normalize_answer("+4") == "4"
    assert normalize_answer("5.") == "5"


def test_parse_gsm8k_answer():
    assert parse_gsm8k_answer("He has 3+4=<<3+4=7>>7 apples.\n#### 7") == "7"
    assert parse_gsm8k_answer("...\n#### 1,234") == "1234"
    with pytest.raises(ValueError):
        parse_gsm8k_answer("no marker")
