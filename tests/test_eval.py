import math

import pytest

from eval import majority_vote, maj_at_k, pass_at_k


def test_pass_at_k_bounds():
    assert pass_at_k(16, 0, 1) == 0.0
    assert pass_at_k(16, 16, 1) == 1.0
    assert pass_at_k(16, 1, 1) == pytest.approx(1 / 16)
    assert pass_at_k(16, 1, 16) == 1.0


def test_pass_at_k_formula():
    # n=4, c=1, k=2: 1 - C(3,2)/C(4,2) = 1 - 3/6
    assert pass_at_k(4, 1, 2) == pytest.approx(0.5)
    assert pass_at_k(10, 3, 4) == pytest.approx(1 - math.comb(7, 4) / math.comb(10, 4))


def test_pass_at_k_monotone_in_k():
    vals = [pass_at_k(16, 3, k) for k in (1, 4, 8, 16)]
    assert vals == sorted(vals)


def test_majority_vote():
    assert majority_vote(["1", "2", "2", None]) == "2"
    assert majority_vote([None, None]) is None
    assert majority_vote(["1", "2"]) == "1"  # tie -> first seen without rng


def test_maj_at_k():
    answers = ["7"] * 6 + ["8"] * 2
    assert maj_at_k(answers, "7", k=8) == 1.0
    assert maj_at_k(answers, "8", k=8) == 0.0
    assert maj_at_k(answers, "7", k=1, n_resamples=2000) == pytest.approx(0.75, abs=0.05)
    # gt is normalized
    assert maj_at_k(["1200"] * 3, "1,200", k=3) == 1.0


def test_maj_beats_pass1_when_majority_correct():
    answers = ["7"] * 5 + ["1", "2", "3"]
    assert maj_at_k(answers, "7", k=8) == 1.0
    assert pass_at_k(8, 5, 1) < 1.0
