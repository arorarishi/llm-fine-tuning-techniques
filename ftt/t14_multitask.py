"""14 - Multi-Task Tuning (MT-DNN: Liu et al., 2019; T5: Raffel et al., 2020; T0 / FLAN)

Idea: fine-tune one model on several tasks *at the same time* instead of one
after another. Two things to get right:

1. Mixing: datasets have very different sizes. T5 uses temperature-scaled
   sampling, p_i proportional to n_i ** (1 / T). T=1 is size-proportional;
   larger T flattens toward uniform so small tasks are not drowned out.
2. Forgetting: sequential fine-tuning (task A, then task B) tends to overwrite A.
   Joint training keeps both. This demo measures exactly that.
"""
import torch

from .common import evaluate, lm_loss, make_batch, pretrained_base, train, set_seed


def mixing_weights(sizes: dict, temperature: float = 1.0) -> dict:
    w = {k: n ** (1.0 / temperature) for k, n in sizes.items()}   # T5 temperature scaling
    z = sum(w.values())
    return {k: v / z for k, v in w.items()}


def sample_mixture(sizes: dict, batch_size: int, temperature: float, generator=None) -> list:
    w = mixing_weights(sizes, temperature)
    names = list(w)
    idx = torch.multinomial(torch.tensor([w[n] for n in names]), batch_size, replacement=True,
                            generator=generator)
    return [names[i] for i in idx]


def train_multitask(model, sizes: dict, steps: int, temperature: float = 2.0, lr=3e-3, seed=0):
    """Joint training: every batch is a fresh temperature-sampled mix of tasks."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        # every batch contains several tasks, so no task is ever 'finished' and then forgotten
        x, y = make_batch(sample_mixture(sizes, 64, temperature, g), generator=g)
        loss = lm_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def demo(seed=0, steps=300, tasks=("reverse", "inc")):
    set_seed(seed)
    a, b = tasks
    # Sequential: A then B
    seq = pretrained_base(seed)
    train(seq, seq.parameters(), a, steps=steps, lr=3e-3, seed=seed)
    seq_after_a = evaluate(seq, a)          # task A is learned here ...
    # ... and then training only on B overwrites it (catastrophic forgetting)
    train(seq, seq.parameters(), b, steps=steps, lr=3e-3, seed=seed + 1)
    sequential = {t: evaluate(seq, t) for t in tasks}

    # Joint multi-task with temperature sampling (same total number of steps)
    mt = pretrained_base(seed)
    sizes = {a: 5_000, b: 1_000}           # imbalanced datasets
    # 2*steps: same total compute as the sequential run (steps on A + steps on B)
    losses = train_multitask(mt, sizes, steps=2 * steps, temperature=2.0, seed=seed)
    joint = {t: evaluate(mt, t) for t in tasks}
    return {"sequential_after_first": seq_after_a, "sequential": sequential,
            "multitask": joint, "losses": losses, "model": mt}


if __name__ == "__main__":
    r = demo()
    print("mixing weights T=1:", mixing_weights({"big": 5000, "small": 1000}, 1.0))
    print("mixing weights T=2:", mixing_weights({"big": 5000, "small": 1000}, 2.0))
    print("sequential:", {k: round(v[1], 2) for k, v in r["sequential"].items()},
          "(first task right after training:", round(r["sequential_after_first"][1], 2), ")")
    print("multi-task:", {k: round(v[1], 2) for k, v in r["multitask"].items()})
