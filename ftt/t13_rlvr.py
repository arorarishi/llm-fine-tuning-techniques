"""13 - RLVR: RL with Verifiable Rewards (Lambert et al., 2024, "Tulu 3", arXiv:2411.15124;
used at scale in DeepSeek-R1, arXiv:2501.12948)

Idea: for tasks whose answers can be *checked by a program* (math with a known
answer, code with unit tests, format constraints), skip the learned reward
model entirely. The reward is simply 1 if the verifier passes and 0 otherwise.
No reward model means nothing to over-optimize or hack, as long as the
verifier itself is correct.

RLVR is a reward *source*, not an optimizer: here it is plugged into GRPO (12).
It starts from a lightly SFT-ed checkpoint because a binary reward gives no
learning signal if the model never gets anything right (all-zero groups).
"""
import copy

import torch

from .common import freeze, pretrained_base, set_seed, train
from .common.data import FIRST_SYM, N_SYM, solve
from .common.rl import policy_quality
from .t12_grpo import grpo_train


def verify(task: str, x: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
    """The verifier: well-formed (only data symbols) AND exactly correct -> 1.0, else 0.0."""
    # format check: special tokens (PAD/SEP/...) in the answer = malformed, no credit
    well_formed = ((response >= FIRST_SYM) & (response < FIRST_SYM + N_SYM)).all(-1)
    target = torch.stack([solve(task, xi) for xi in x])
    correct = (response == target).all(-1)
    return (well_formed & correct).float()   # binary: no partial credit, nothing to game


def demo(seed=0, task="reverse", sft_steps=10, steps=80):
    set_seed(seed)
    policy = pretrained_base(seed)
    train(policy, policy.parameters(), task, steps=sft_steps, lr=3e-3, seed=seed + 3)   # brief SFT warm-up
    ref = freeze(copy.deepcopy(policy))
    before = policy_quality(policy, task)
    # same GRPO optimizer as 12; only the reward source changes (verifier instead of partial credit)
    hist = grpo_train(policy, ref, lambda x, r: verify(task, x, r), task, steps=steps, seed=seed)
    after = policy_quality(policy, task)
    return {"policy": policy, "before": before, "after": after, "history": hist}


if __name__ == "__main__":
    r = demo()
    h = r["history"]
    print(f"RLVR exact-match (pass@1) {r['before'][1]:.2f} -> {r['after'][1]:.2f}  "
          f"groups with no signal: {h['zero_adv_frac'][0]:.2f} -> {h['zero_adv_frac'][-1]:.2f}")
