"""09 - RLHF: Reinforcement Learning from Human Feedback
(Christiano et al., 2017; Ouyang et al., 2022 "InstructGPT", arXiv:2203.02155)

Three stages:
1. Collect pairs of model responses and ask humans which one is better.
2. Train a reward model with the Bradley-Terry loss  -log sigmoid(r_chosen - r_rejected).
3. Optimize the policy with PPO against the reward model, with a KL penalty that
   keeps it close to the reference (pre-RL) model so it cannot drift into
   reward-hacking gibberish.

The "human" here is simulated: it prefers the response with more correct
positions, with Bradley-Terry label noise.
"""
import copy

import torch

from .common import freeze, pretrained_base, set_seed
from .common.rl import (RewardModel, collect_pairs, human_label, policy_quality, ppo_train,
                        preference_accuracy, train_reward_model, true_quality)
from .common.data import SEQ_N

N_PROMPT = SEQ_N + 2


def human_labeler(task, generator=None):
    def label(x, a, b):
        qa = true_quality(task, x, a[:, N_PROMPT:])
        qb = true_quality(task, x, b[:, N_PROMPT:])
        return human_label(qa, qb, noise=0.1, generator=generator)
    return label


def run_pipeline(labeler, task="reverse", n_pairs=30000, rm_steps=400, ppo_steps=100, seed=0):
    g = set_seed(seed)
    policy = pretrained_base(seed)
    ref = freeze(copy.deepcopy(policy))   # frozen snapshot: the KL anchor

    # 1) preference data from the current policy
    chosen, rejected, _ = collect_pairs(policy, task, n_pairs, labeler, g)
    n_train = int(0.9 * len(chosen))      # hold out 10% to check the RM generalizes

    # 2) reward model (initialized from the base LM, as in InstructGPT)
    rm = RewardModel(pretrained_base(seed))
    train_reward_model(rm, chosen[:n_train], rejected[:n_train], steps=rm_steps, seed=seed)
    rm_acc = preference_accuracy(rm, chosen[n_train:], rejected[n_train:])
    freeze(rm)                            # the RM is fixed during RL (the policy can over-optimize it)

    # 3) PPO against the reward model
    before = policy_quality(policy, task)
    # PPO sees only the *learned* reward rm(seq), never the true quality
    hist = ppo_train(policy, ref, rm, task, steps=ppo_steps, seed=seed)
    after = policy_quality(policy, task)
    return {"policy": policy, "reward_model": rm, "rm_heldout_acc": rm_acc,
            "before": before, "after": after, "history": hist, "n_pairs": len(chosen)}


def demo(seed=0, task="reverse"):
    g = torch.Generator().manual_seed(seed + 1)
    return run_pipeline(human_labeler(task, g), task=task, seed=seed)


if __name__ == "__main__":
    r = demo()
    print(f"RLHF  RM held-out acc {r['rm_heldout_acc']:.2f}  "
          f"quality {r['before'][0]:.2f} -> {r['after'][0]:.2f}  final KL {r['history']['kl'][-1]:.2f}")
