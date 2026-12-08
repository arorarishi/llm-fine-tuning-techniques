"""11 - DPO: Direct Preference Optimization (Rafailov et al., 2023, arXiv:2305.18290)

Idea: the RLHF objective (maximize reward with a KL penalty to a reference
model) has a closed-form optimal policy. Rearranging it turns the reward into
  r(x, y) = beta * log(pi(y|x) / pi_ref(y|x))  (+ a term that cancels in pairs)
so the Bradley-Terry preference loss can be written directly in terms of the
policy:

  L = -log sigmoid( beta * [ (log pi(y_w) - log pi_ref(y_w)) - (log pi(y_l) - log pi_ref(y_l)) ] )

No reward model and no sampling inside the training loop, just a classification-style loss on
(chosen, rejected) pairs.
"""
import copy

import torch
import torch.nn.functional as F

from .common import freeze, pretrained_base, set_seed
from .common.data import SEQ_N
from .common.rl import collect_pairs, policy_quality, response_logprobs
from .t09_rlhf import human_labeler

N_PROMPT = SEQ_N + 2


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta: float = 0.1):
    """Inputs are summed response log-probs, shape (B,). Returns (loss, implicit reward margin)."""
    # implicit reward of y is beta * log(pi(y)/pi_ref(y)); the margin compares chosen vs rejected
    margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean(), beta * margin


def seq_logp(model, seq):
    return response_logprobs(model, seq, N_PROMPT).sum(-1)


def train_dpo(policy, ref, chosen, rejected, steps=300, beta=0.1, lr=3e-4, batch_size=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    with torch.no_grad():
        ref_c, ref_r = seq_logp(ref, chosen), seq_logp(ref, rejected)   # precompute once (ref is frozen)
    losses = []
    for _ in range(steps):
        i = torch.randint(0, len(chosen), (batch_size,), generator=g)
        # offline: the pairs were sampled once up front; no generation inside the loop
        loss, _ = dpo_loss(seq_logp(policy, chosen[i]), seq_logp(policy, rejected[i]), ref_c[i], ref_r[i], beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def implicit_reward_accuracy(policy, ref, chosen, rejected, beta=0.1):
    _, m = dpo_loss(seq_logp(policy, chosen), seq_logp(policy, rejected),
                    seq_logp(ref, chosen), seq_logp(ref, rejected), beta)
    return (m > 0).float().mean().item()   # how often the implicit reward ranks the held-out pair right


def demo(seed=0, task="reverse", n_prompts=30000, steps=300):
    g = set_seed(seed)
    policy = pretrained_base(seed)
    ref = freeze(copy.deepcopy(policy))
    chosen, rejected, _ = collect_pairs(policy, task, n_prompts,
                                        human_labeler(task, torch.Generator().manual_seed(seed + 1)), g)
    n_train = int(0.9 * len(chosen))
    before = policy_quality(policy, task)
    losses = train_dpo(policy, ref, chosen[:n_train], rejected[:n_train], steps=steps, seed=seed)
    after = policy_quality(policy, task)
    acc = implicit_reward_accuracy(policy, ref, chosen[n_train:], rejected[n_train:])
    return {"policy": policy, "ref": ref, "before": before, "after": after, "losses": losses,
            "heldout_pref_acc": acc}


if __name__ == "__main__":
    r = demo()
    print(f"DPO  held-out preference acc {r['heldout_pref_acc']:.2f}  "
          f"loss {r['losses'][0]:.3f} -> {r['losses'][-1]:.3f}  quality {r['before'][0]:.2f} -> {r['after'][0]:.2f}")
