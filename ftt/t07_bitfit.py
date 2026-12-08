"""07 - BitFit: bias-only fine-tuning (Ben Zaken et al., 2021, arXiv:2106.10199)

Idea: freeze every weight matrix and train only the bias terms (linear and
LayerNorm biases). That is a tiny fraction of parameters, needs no extra modules
and adds zero inference cost.
"""
from .common import count_params, evaluate, freeze, pretrained_base, train, trainable, set_seed


def apply_bitfit(model):
    freeze(model)
    for name, p in model.named_parameters():
        if name.endswith(".bias"):     # linear + LayerNorm biases; every weight matrix stays frozen
            p.requires_grad_(True)
    return model


def demo(seed=0, task="reverse", steps=300):
    set_seed(seed)
    model = apply_bitfit(pretrained_base(seed))
    before = evaluate(model, task)
    # biases are few and small, so BitFit tolerates (and needs) a larger learning rate
    losses = train(model, trainable(model), task, steps=steps, lr=3e-2, seed=seed)
    after = evaluate(model, task)
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True), "total": count_params(model)}


if __name__ == "__main__":
    r = demo()
    print(f"BitFit trainable {r['trainable']}/{r['total']}  acc {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
