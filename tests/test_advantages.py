"""Tests for Adam's advantages.group_advantages (spec hand-computed cases)."""

import math

import pytest
import torch

from advantages import group_advantages

A_POS = 3 / math.sqrt(3)   # 1.732...
A_NEG = -1 / math.sqrt(3)  # -0.577...


def test_spec_one_correct():
    a = group_advantages(torch.tensor([1., 0, 0, 0]), G=4)
    assert torch.allclose(a, torch.tensor([A_POS, A_NEG, A_NEG, A_NEG]), atol=1e-6)


def test_spec_all_equal_is_zero_not_nan():
    for r in ([1., 1, 1, 1], [0., 0, 0, 0]):
        a = group_advantages(torch.tensor(r), G=4)
        assert torch.equal(a, torch.zeros(4))


def test_spec_scale_invariance():
    a = group_advantages(torch.tensor([0.9, 0.8, 0.8, 0.8]), G=4)
    b = group_advantages(torch.tensor([1., 0, 0, 0]), G=4)
    assert torch.allclose(a, b, atol=1e-5)


def test_population_std_not_sample_std():
    # sample std (N-1) would give 1.5 / -0.5 for this group
    a = group_advantages(torch.tensor([1., 0, 0, 0]), G=4)
    assert a[0].item() == pytest.approx(1.732, abs=1e-3)


def test_groups_are_contiguous_rows_and_independent():
    # rollout layout: row r belongs to group r // G
    r = torch.tensor([1., 0, 0, 0,   1, 1, 1, 1,   0, 1, 0, 0])
    a = group_advantages(r, G=4)
    assert torch.allclose(a[:4], torch.tensor([A_POS, A_NEG, A_NEG, A_NEG]), atol=1e-6)
    assert torch.equal(a[4:8], torch.zeros(4))
    assert torch.allclose(a[8:], torch.tensor([A_NEG, A_POS, A_NEG, A_NEG]), atol=1e-6)


def test_zero_mean_unit_std_per_group():
    torch.manual_seed(0)
    r = torch.randint(0, 2, (64,)).float()
    a = group_advantages(r, G=8).view(-1, 8)
    nonconst = r.view(-1, 8).std(-1) > 0
    assert torch.allclose(a.mean(-1), torch.zeros(8), atol=1e-6)
    assert torch.allclose(a[nonconst].std(-1, correction=0), torch.ones(int(nonconst.sum())), atol=1e-5)


def test_shape_dtype_and_bad_G():
    a = group_advantages(torch.tensor([1, 0, 1, 0, 0, 0]), G=2)  # int rewards ok
    assert a.shape == (6,) and a.dtype == torch.float32
    with pytest.raises(AssertionError):
        group_advantages(torch.zeros(6), G=4)


def test_G8_one_correct():
    # what you'll see most early on: one hit in a group of 8
    a = group_advantages(torch.tensor([1., 0, 0, 0, 0, 0, 0, 0]), G=8)
    assert a[0].item() == pytest.approx(math.sqrt(7), abs=1e-5)       # +2.65
    assert a[1].item() == pytest.approx(-1 / math.sqrt(7), abs=1e-5)  # -0.38
