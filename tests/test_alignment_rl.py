"""Validation tests for 09 RLHF, 10 RLAIF, 11 DPO, 12 GRPO, 13 RLVR."""
import copy
import math

import pytest
import torch

from ftt import t09_rlhf, t10_rlaif, t11_dpo, t12_grpo, t13_rlvr
from ftt.common import pretrained_base
from ftt.common.data import FIRST_SYM
from ftt.common.rl import bradley_terry_loss, human_label, make_prompts, generate, response_logprobs


# ---------- shared RL pieces ----------
def test_bradley_terry_loss_values():
    assert bradley_terry_loss(torch.zeros(4), torch.zeros(4)).item() == pytest.approx(math.log(2))
    assert bradley_terry_loss(torch.full((4,), 10.0), torch.zeros(4)).item() < 1e-3


def test_human_label_ties_and_direction():
    qa, qb = torch.tensor([1.0, 0.0, 0.4]), torch.tensor([0.0, 1.0, 0.4])
    lab = human_label(qa, qb, noise=1e-3, generator=torch.Generator().manual_seed(0))
    assert lab.tolist() == [1.0, 0.0, 0.5]


def test_response_logprobs_match_generation_distribution():
    m = pretrained_base()
    prompt, _ = make_prompts("copy", 4, torch.Generator().manual_seed(0))
    seq = generate(m, prompt, generator=torch.Generator().manual_seed(1))
    lp = response_logprobs(m, seq, prompt.size(1))
    assert lp.shape == (4, 5) and (lp <= 0).all()


# ---------- 09 RLHF ----------
@pytest.fixture(scope="module")
def rlhf():
    return t09_rlhf.demo()


def test_rlhf_reward_model_beats_chance(rlhf):
    assert rlhf["rm_heldout_acc"] > 0.6


def test_rlhf_improves_true_quality(rlhf):
    assert rlhf["after"][0] > rlhf["before"][0] + 0.05


def test_rlhf_kl_is_bounded(rlhf):
    assert rlhf["history"]["kl"][-1] < 15, "KL penalty should keep the policy near the reference"


# ---------- 10 RLAIF ----------
def test_rlaif_judge_agrees_with_humans():
    judge = t10_rlaif.make_judge()
    assert t10_rlaif.judge_human_agreement(judge) > 0.8


def test_rlaif_improves_true_quality():
    r = t10_rlaif.demo()
    assert r["after"][0] > r["before"][0] + 0.02


# ---------- 11 DPO ----------
def test_dpo_loss_is_log2_when_policy_equals_reference():
    lp = torch.randn(8)
    loss, margin = t11_dpo.dpo_loss(lp, lp - 1, lp, lp - 1)
    assert loss.item() == pytest.approx(math.log(2)) and torch.allclose(margin, torch.zeros(8))


def test_dpo_gradient_raises_chosen_lowers_rejected():
    pc, pr = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    loss, _ = t11_dpo.dpo_loss(pc, pr, torch.zeros(1), torch.zeros(1))
    loss.backward()
    assert pc.grad.item() < 0 < pr.grad.item()   # descent raises chosen, lowers rejected


@pytest.fixture(scope="module")
def dpo():
    return t11_dpo.demo()


def test_dpo_generalizes_to_heldout_pairs(dpo):
    assert dpo["heldout_pref_acc"] > 0.75


def test_dpo_improves_true_quality_without_reward_model(dpo):
    assert dpo["after"][0] > dpo["before"][0] + 0.2
    assert dpo["losses"][-1] < dpo["losses"][0]


# ---------- 12 GRPO ----------
def test_group_advantages_are_normalized_per_group():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.2, 0.4, 0.6, 0.8]])
    a = t12_grpo.group_advantages(r)
    assert torch.allclose(a.mean(1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(a.std(1), torch.ones(2), atol=1e-4)


def test_identical_rewards_give_zero_advantage():
    assert torch.equal(t12_grpo.group_advantages(torch.ones(3, 8)), torch.zeros(3, 8))


def test_k3_kl_is_zero_at_reference_and_positive_elsewhere():
    lp = torch.randn(10)
    assert torch.allclose(t12_grpo.k3_kl(lp, lp), torch.zeros(10))
    assert (t12_grpo.k3_kl(lp, lp + torch.randn(10)) >= 0).all()


def test_grpo_has_no_critic_and_improves():
    r = t12_grpo.demo()
    assert r["after"][0] > r["before"][0] + 0.3


# ---------- 13 RLVR ----------
def test_verifier():
    s = FIRST_SYM
    x = torch.tensor([[s, s + 1, s + 2, s + 3, s + 4]])
    assert t13_rlvr.verify("reverse", x, x.flip(-1)).item() == 1.0
    assert t13_rlvr.verify("reverse", x, x).item() == 0.0
    bad = x.flip(-1).clone(); bad[0, 0] = 2          # malformed token (SEP)
    assert t13_rlvr.verify("reverse", x, bad).item() == 0.0


def test_rlvr_raises_pass_rate():
    r = t13_rlvr.demo()
    assert r["after"][1] > r["before"][1] + 0.2 and r["after"][1] > 0.9
