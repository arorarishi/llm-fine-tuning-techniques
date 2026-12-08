"""01 - LoRA: Low-Rank Adaptation (Hu et al., 2021, arXiv:2106.09685)

Idea: freeze W and learn a low-rank update  W' = W + (alpha / r) * B @ A
with A in R^{r x d_in}, B in R^{d_out x r}, r << d. B starts at zero, so the
adapted model is *exactly* the base model at step 0.
"""
import math

import torch
import torch.nn as nn

from .common import evaluate, freeze, pretrained_base, train, trainable, count_params, set_seed


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))   # zero => B@A = 0 at init
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))           # A random, like nn.Linear
        self.merged = False

    def delta_weight(self):
        return self.scale * self.lora_B @ self.lora_A

    def forward(self, x):
        out = self.base(x)
        if not self.merged:
            # x -> A (d_in -> r) -> B (r -> d_out): never builds the full d_out x d_in matrix
            out = out + self.scale * (x @ self.lora_A.T) @ self.lora_B.T
        return out

    @torch.no_grad()
    def merge(self):
        """Fold the update into W for zero-overhead inference."""
        if not self.merged:
            self.base.weight += self.delta_weight()   # W' = W + (alpha/r) B A, then drop the side path
            self.merged = True


def apply_lora(model, targets=("q", "v", "k", "o", "fc1", "fc2"), r=4, alpha=8.0, wrapper=LoRALinear):
    freeze(model)                                # base weights stay fixed; only lora_A/B train
    for blk in model.blocks:
        for parent in (blk.attn, blk.mlp):
            for name in targets:                 # which projections get a low-rank update
                layer = getattr(parent, name, None)
                # duck-typed so QLoRA's 4-bit QuantLinear can be wrapped too
                if hasattr(layer, "in_features") and not isinstance(layer, LoRALinear):
                    setattr(parent, name, wrapper(getattr(parent, name), r=r, alpha=alpha))
    return model


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def demo(seed=0, task="reverse", steps=300):
    set_seed(seed)
    model = apply_lora(pretrained_base(seed))
    before = evaluate(model, task)
    losses = train(model, trainable(model), task, steps=steps, lr=1e-2, seed=seed)
    after = evaluate(model, task)
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True), "total": count_params(model)}


if __name__ == "__main__":
    r = demo()
    print(f"LoRA  trainable {r['trainable']}/{r['total']}  acc {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
