"""Shared pieces for the preference / RL techniques (09-13).

Environment: the prompt is [TASK, x1..x5, SEP] and the policy samples a
5-token response. The "true" quality of a response (what a careful human would
judge) is the fraction of positions that match the correct answer. Each
technique sees a different, *weaker* signal than this ground truth:

* RLHF   - noisy pairwise human preferences  -> reward model -> PPO
* RLAIF  - pairwise preferences from an AI judge -> reward model -> PPO
* DPO    - the same pairwise preferences, no reward model, no RL loop
* GRPO   - a scalar reward, critic-free group-relative policy gradient
* RLVR   - a binary, programmatically verified reward (exact match)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import SEQ_N, SEP, TASKS, FIRST_SYM, N_SYM, solve


def make_prompts(task: str, batch_size: int, generator=None):
    x = torch.randint(FIRST_SYM, FIRST_SYM + N_SYM, (batch_size, SEQ_N), generator=generator)
    tid = torch.full((batch_size, 1), TASKS[task])
    sep = torch.full((batch_size, 1), SEP)
    return torch.cat([tid, x, sep], 1), x


@torch.no_grad()
def generate(policy, prompt, n_new: int = SEQ_N, temperature: float = 1.0, generator=None):
    seq = prompt
    for _ in range(n_new):
        # no KV cache: sequences are ~12 tokens, so re-running the full prefix is cheap
        logits = policy(seq)[:, -1] / temperature
        nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=generator)
        seq = torch.cat([seq, nxt], 1)
    return seq


def response_logprobs(model, seq, n_prompt: int):
    """Per-token log-probs of the response tokens, shape (B, n_response)."""
    # logits at position t predict token t+1, so the response starts one position early
    logits = model(seq[:, :-1])[:, n_prompt - 1:]
    return torch.gather(F.log_softmax(logits, -1), 2, seq[:, n_prompt:].unsqueeze(-1)).squeeze(-1)


def true_quality(task: str, x, response) -> torch.Tensor:
    """Ground-truth utility in [0, 1]: fraction of correct positions."""
    target = torch.stack([solve(task, xi) for xi in x])
    return (response == target).float().mean(-1)


def exact_match(task: str, x, response) -> torch.Tensor:
    target = torch.stack([solve(task, xi) for xi in x])
    return (response == target).all(-1).float()


# ----- preference data ------------------------------------------------------------

def human_label(qa, qb, noise: float = 0.1, generator=None):
    """Bradley-Terry human: prefers higher quality, with label noise.

    Returns 1.0 if a is preferred, 0.0 if b is preferred and 0.5 for a tie
    (equal quality), like the "about the same" button in real labeling tools.
    """
    # Bradley-Terry: P(a > b) = sigmoid((q_a - q_b) / noise); small noise = reliable labeler
    p_a = torch.sigmoid((qa - qb) / noise)
    return torch.where(qa == qb, torch.full_like(qa, 0.5), torch.bernoulli(p_a, generator=generator))


def collect_pairs(policy, task, n_pairs, labeler, generator=None):
    """Sample two responses per prompt from `policy` and label them.

    labeler(x, seq_a, seq_b) -> 1.0 where a is preferred, 0.0 where b is, 0.5 for a tie.
    Identical responses and ties are dropped. Returns (chosen, rejected, x).
    """
    prompt, x = make_prompts(task, n_pairs, generator)
    a = generate(policy, prompt, generator=generator)
    b = generate(policy, prompt, generator=generator)
    keep = (a != b).any(-1)                       # identical pairs carry no preference signal
    a, b, x = a[keep], b[keep], x[keep]
    label = labeler(x, a, b)
    keep = label != 0.5
    a, b, x, label = a[keep], b[keep], x[keep], label[keep]
    pref_a = label.bool().unsqueeze(-1)
    chosen, rejected = torch.where(pref_a, a, b), torch.where(pref_a, b, a)
    return chosen, rejected, x


# ----- reward model -----------------------------------------------------------------

class RewardModel(nn.Module):
    """LM backbone + scalar head on the final token's hidden state."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.score = nn.Linear(backbone.cfg.d_model, 1)

    def forward(self, seq):
        _, h = self.backbone(seq, return_hidden=True)
        return self.score(h[:, -1]).squeeze(-1)   # one scalar per sequence, read at the last token


def bradley_terry_loss(r_chosen, r_rejected):
    # maximize P(chosen > rejected) = sigmoid(r_c - r_r); loss is log 2 when the RM can't tell
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def train_reward_model(rm, chosen, rejected, steps=200, lr=1e-3, batch_size=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(rm.parameters(), lr=lr)
    for _ in range(steps):
        i = torch.randint(0, len(chosen), (batch_size,), generator=g)
        loss = bradley_terry_loss(rm(chosen[i]), rm(rejected[i]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return rm


@torch.no_grad()
def preference_accuracy(score_fn, chosen, rejected):
    return (score_fn(chosen) > score_fn(rejected)).float().mean().item()


# ----- PPO (used by RLHF and RLAIF) ----------------------------------------------------

def ppo_train(policy, ref, reward_fn, task, steps=60, batch_size=64, epochs=4, clip=0.2,
              beta=0.05, lr=1e-4, seed=0):
    """Sequence-level PPO with a KL penalty to the reference model and a learned value baseline.

    reward_fn(seq) -> (B,) scalar reward. Returns history of mean reward and mean KL.
    """
    g = torch.Generator().manual_seed(seed)
    n_prompt = SEQ_N + 2
    critic = nn.Linear(policy.cfg.d_model, 1)          # value head V(prompt): the baseline GRPO drops
    opt = torch.optim.AdamW(list(policy.parameters()) + list(critic.parameters()), lr=lr)
    hist = {"reward": [], "kl": []}
    for _ in range(steps):
        prompt, _ = make_prompts(task, batch_size, g)
        seq = generate(policy, prompt, generator=g)
        with torch.no_grad():
            old_lp = response_logprobs(policy, seq, n_prompt)   # pi_old, fixed for this batch
            ref_lp = response_logprobs(ref, seq, n_prompt)
            kl = (old_lp - ref_lp).sum(-1)                      # sampled KL(pi || pi_ref) per sequence
            r = reward_fn(seq)
            total = r - beta * kl                                   # KL-shaped reward
        for _ in range(epochs):
            _, h = policy(seq[:, :n_prompt], return_hidden=True)
            value = critic(h[:, -1].detach()).squeeze(-1)       # detach: critic doesn't move the LM
            adv = (total - value).detach()                      # advantage = reward - baseline
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            # importance ratio pi_new / pi_old per token
            ratio = (response_logprobs(policy, seq, n_prompt) - old_lp).exp()
            a = adv.unsqueeze(-1)
            # PPO clip: take the pessimistic bound so one batch can't move the policy too far
            pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            loss = pg + 0.5 * F.mse_loss(value, total)           # policy loss + value regression
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist["reward"].append(r.mean().item())
        hist["kl"].append(kl.mean().item())
    return hist


@torch.no_grad()
def policy_quality(policy, task, n=512, seed=999, temperature=1.0):
    """Mean ground-truth quality and exact-match rate of sampled responses."""
    g = torch.Generator().manual_seed(seed)
    prompt, x = make_prompts(task, n, g)
    seq = generate(policy, prompt, temperature=temperature, generator=g)
    resp = seq[:, SEQ_N + 2:]
    return true_quality(task, x, resp).mean().item(), exact_match(task, x, resp).mean().item()
