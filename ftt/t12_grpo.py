"""12 - GRPO: Group Relative Policy Optimization (Shao et al., 2024, "DeepSeekMath", arXiv:2402.03300)

Idea: PPO needs a value network (critic) as a baseline, as large as the policy.
GRPO drops it. For each prompt, sample a *group* of G responses, score them,
and use the group-normalized reward as the advantage:

    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)

Then apply the PPO clipped objective per token plus a KL penalty to the
reference model (the paper's unbiased "k3" estimator). If every response in a
group gets the same reward, the advantages are zero: that prompt teaches
nothing, which is why GRPO wants prompts of the right difficulty.
"""
import copy

import torch

from .common import freeze, pretrained_base, set_seed
from .common.data import SEQ_N
from .common.rl import generate, make_prompts, policy_quality, response_logprobs, true_quality

N_PROMPT = SEQ_N + 2


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """rewards: (n_prompts, G) -> advantages of the same shape, normalized within each group."""
    mean = rewards.mean(1, keepdim=True)
    std = rewards.std(1, keepdim=True)     # all-equal group -> std 0 -> advantage 0 (eps avoids 0/0)
    return (rewards - mean) / (std + eps)


def k3_kl(logp, ref_logp):
    """Per-token unbiased, always-positive KL estimator used by GRPO."""
    d = ref_logp - logp
    return d.exp() - d - 1                 # >= 0 always, and exactly 0 when logp == ref_logp


def grpo_train(policy, ref, reward_fn, task, steps=80, n_prompts=16, group=8, epochs=2,
               clip=0.2, beta=0.04, lr=3e-4, seed=0):
    """reward_fn(x, response) -> (B,) rewards. Returns history of mean reward."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    hist = {"reward": [], "zero_adv_frac": []}
    for _ in range(steps):
        prompt, x = make_prompts(task, n_prompts, g)
        # G copies of each prompt -> G sampled answers per prompt form one group
        prompt, x = prompt.repeat_interleave(group, 0), x.repeat_interleave(group, 0)
        seq = generate(policy, prompt, generator=g)
        with torch.no_grad():
            r = reward_fn(x, seq[:, N_PROMPT:]).view(n_prompts, group)
            # the group mean replaces PPO's critic as the baseline
            adv = group_advantages(r).view(-1, 1)                 # broadcast over tokens
            old_lp = response_logprobs(policy, seq, N_PROMPT)
            ref_lp = response_logprobs(ref, seq, N_PROMPT)
        for _ in range(epochs):
            lp = response_logprobs(policy, seq, N_PROMPT)
            ratio = (lp - old_lp).exp()
            pg = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)   # PPO-style clipping
            # KL goes in the loss (not the reward, as in PPO-RLHF)
            loss = -(pg - beta * k3_kl(lp, ref_lp)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist["reward"].append(r.mean().item())
        # fraction of prompts that taught nothing this step (all answers scored the same)
        hist["zero_adv_frac"].append((r.std(1) == 0).float().mean().item())
    return hist


def demo(seed=0, task="reverse", steps=80):
    set_seed(seed)
    policy = pretrained_base(seed)
    ref = freeze(copy.deepcopy(policy))
    reward = lambda x, resp: true_quality(task, x, resp)      # dense partial-credit reward
    before = policy_quality(policy, task)
    hist = grpo_train(policy, ref, reward, task, steps=steps, seed=seed)
    after = policy_quality(policy, task)
    return {"policy": policy, "before": before, "after": after, "history": hist}


if __name__ == "__main__":
    r = demo()
    print(f"GRPO quality {r['before'][0]:.2f} -> {r['after'][0]:.2f}  exact {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
