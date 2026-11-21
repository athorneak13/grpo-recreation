"""Tests for Adam's loss.grpo_loss (spec hand-computed cases). loss = -objective."""

import math

import pytest
import torch

from loss import grpo_loss

L = math.log


def one_token(p_theta, p_old, p_ref, adv, beta=0.0, eps=0.2):
    logp = torch.tensor([[L(p_theta)]], requires_grad=True)
    loss = grpo_loss(logp, torch.tensor([[L(p_old)]]), torch.tensor([[L(p_ref)]]),
                     torch.tensor([adv]), torch.ones(1, 1), epsilon=eps, beta=beta)
    return loss, logp


def test_returns_scalar():
    loss, _ = one_token(0.3, 0.2, 0.2, 1.0)
    assert isinstance(loss, torch.Tensor) and loss.dim() == 0


def test_spec_clip_positive_adv():
    # ratio 1.5 -> counted as 1.2; term = 1.2 * 1.73 ~= 2.08; no grad through the clipped side
    loss, logp = one_token(0.30, 0.20, 0.30, adv=1.73)
    assert loss.item() == pytest.approx(-1.2 * 1.73, abs=1e-5)
    loss.backward()
    assert logp.grad.abs().item() < 1e-7


def test_spec_clip_negative_adv():
    # ratio 0.5 -> counted as 0.8; term = -0.48
    loss, logp = one_token(0.10, 0.20, 0.10, adv=-0.6)
    assert loss.item() == pytest.approx(0.48, abs=1e-5)
    loss.backward()
    assert logp.grad.abs().item() < 1e-7


def test_spec_inside_clip():
    # ratio 1.1, adv 0.4 -> 0.44, and the gradient is live
    loss, logp = one_token(0.22, 0.20, 0.22, adv=0.4)
    assert loss.item() == pytest.approx(-0.44, abs=1e-5)
    loss.backward()
    assert logp.grad.abs().item() > 0


def test_spec_kl_value():
    # pi_ref = 0.2, pi_theta = 0.3 -> KL ~= 0.072; adv = 0 isolates the KL term; loss = +beta * KL
    kl = 2 / 3 - L(2 / 3) - 1
    assert kl == pytest.approx(0.072, abs=1e-3)
    for beta in (1.0, 0.04):
        loss, _ = one_token(0.30, 0.30, 0.20, adv=0.0, beta=beta)
        assert loss.item() == pytest.approx(beta * kl, abs=1e-6)


def test_spec_kl_no_drift():
    loss, _ = one_token(0.25, 0.25, 0.25, adv=0.0, beta=0.04)
    assert loss.item() == pytest.approx(0.0, abs=1e-7)


def test_spec_mu1_ratio_is_one():
    # first update after pi_old <- pi_theta: loss = -mean(adv) when beta=0
    logp = torch.log(torch.rand(4, 6) * 0.9 + 0.05).requires_grad_()
    adv = torch.tensor([1.73, -0.58, -0.58, -0.58])
    loss = grpo_loss(logp, logp.detach(), logp.detach(), adv, torch.ones(4, 6), beta=0.0)
    assert loss.item() == pytest.approx(-adv.mean().item(), abs=1e-5)


def test_spec_length_weighting():
    # adv = -1, lengths 10 vs 100 -> per-token weight 1/|o| = 0.1 vs 0.01 (then 1/G with G = 2)
    logp = torch.full((2, 100), L(0.5), requires_grad=True)
    mask = torch.zeros(2, 100)
    mask[0, :10] = 1
    mask[1, :] = 1
    grpo_loss(logp, logp.detach(), logp.detach(), torch.tensor([-1.0, -1.0]), mask, beta=0.0).backward()
    g = logp.grad
    G = 2
    assert g[0, 0].item() == pytest.approx(0.1 / G, rel=1e-5)   # ratio=1 -> d(-term)/dlogp = -adv/|o|/G
    assert g[1, 0].item() == pytest.approx(0.01 / G, rel=1e-5)
    assert torch.all(g[0, 10:] == 0)                              # masked tokens get no gradient


def test_masked_positions_ignored():
    torch.manual_seed(0)
    logp = torch.log(torch.rand(3, 8) * 0.9 + 0.05)
    old = torch.log(torch.rand(3, 8) * 0.9 + 0.05)
    ref = torch.log(torch.rand(3, 8) * 0.9 + 0.05)
    adv = torch.tensor([1.0, -0.5, 0.3])
    mask = torch.ones(3, 8)
    mask[:, 5:] = 0
    base = grpo_loss(logp, old, ref, adv, mask)
    junk = logp.clone()
    junk[:, 5:] = -50.0
    assert grpo_loss(junk, old, ref, adv, mask).item() == pytest.approx(base.item(), abs=1e-6)


def test_masked_garbage_no_nan_grad():
    # after-EOS positions can hold extreme logprobs; must not produce inf/NaN in loss or grad
    logp = torch.tensor([[L(0.5), -100.0]], requires_grad=True)
    ref = torch.tensor([[L(0.5), 0.0]])
    loss = grpo_loss(logp, logp.detach(), ref, torch.tensor([1.0]), torch.tensor([[1.0, 0.0]]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logp.grad).all()


def test_masked_garbage_ratio_no_nan_grad():
    # mu >= 2: pi_theta and pi_old can differ wildly on after-EOS positions; exp(logp - old_logp) must not overflow
    logp = torch.tensor([[L(0.5), 0.0]], requires_grad=True)
    old = torch.tensor([[L(0.5), -100.0]])
    loss = grpo_loss(logp, old, logp.detach(), torch.tensor([1.0]), torch.tensor([[1.0, 0.0]]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logp.grad).all()
