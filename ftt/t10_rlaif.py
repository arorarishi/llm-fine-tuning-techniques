"""10 - RLAIF: RL from AI Feedback
(Bai et al., 2022 "Constitutional AI", arXiv:2212.08073; Lee et al., 2023, arXiv:2309.00267)

Same pipeline as RLHF (pairs -> reward model -> PPO), but the preference
labels come from an AI judge instead of humans. That makes labels cheap and
scalable; the catch is that the policy inherits the judge's blind spots.

The judge here is a separate, stronger LM (lightly fine-tuned on the task). It
prefers the response it assigns the higher log-likelihood. We measure how often
the AI labels agree with the ground-truth human preference.
"""
import torch

from .common import freeze, pretrained_base, train
from .common.data import SEQ_N
from .common.rl import make_prompts, generate, response_logprobs, true_quality
from .t09_rlhf import run_pipeline

N_PROMPT = SEQ_N + 2


def make_judge(task="reverse", sft_steps=12, seed=0):
    """A 'stronger' model: the base LM with a little supervised training on the task."""
    judge = pretrained_base(seed)
    train(judge, judge.parameters(), task, steps=sft_steps, lr=3e-3, seed=seed + 7)
    return freeze(judge.eval())


def ai_labeler(judge):
    @torch.no_grad()
    def label(x, a, b):
        # the judge's 'opinion' = how likely it finds each response (a stand-in for an LLM-as-judge prompt)
        sa = response_logprobs(judge, a, N_PROMPT).sum(-1)
        sb = response_logprobs(judge, b, N_PROMPT).sum(-1)
        return torch.where(sa == sb, torch.full_like(sa, 0.5), (sa > sb).float())
    return label


@torch.no_grad()
def judge_human_agreement(judge, task="reverse", n=4000, seed=5, base_seed=0):
    """Fraction of (non-tied) pairs where the AI judge picks the truly better response."""
    g = torch.Generator().manual_seed(seed)
    policy = pretrained_base(base_seed)
    prompt, x = make_prompts(task, n, g)
    a, b = generate(policy, prompt, generator=g), generate(policy, prompt, generator=g)
    qa, qb = true_quality(task, x, a[:, N_PROMPT:]), true_quality(task, x, b[:, N_PROMPT:])
    ai = ai_labeler(judge)(x, a, b)
    m = qa != qb                           # only pairs where a careful human has a preference
    return ((ai[m] == 1) == (qa[m] > qb[m])).float().mean().item()


def demo(seed=0, task="reverse"):
    judge = make_judge(task, seed=seed)
    out = run_pipeline(ai_labeler(judge), task=task, seed=seed)   # identical to RLHF, only the labeler differs
    out["judge_agreement"] = judge_human_agreement(judge, task, base_seed=seed)
    return out


if __name__ == "__main__":
    r = demo()
    print(f"RLAIF judge-human agreement {r['judge_agreement']:.2f}  RM held-out acc {r['rm_heldout_acc']:.2f}  "
          f"quality {r['before'][0]:.2f} -> {r['after'][0]:.2f}")
