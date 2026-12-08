"""04 - Adapter Tuning (Houlsby et al., 2019, arXiv:1902.00751)

Idea: insert a small bottleneck MLP (down-project -> nonlinearity -> up-project,
with its own residual) after the attention and feed-forward sub-layers of each
block. Only the adapters train. The up-projection starts at zero, so each
adapter is the identity at step 0 and the model starts as the base model.
"""
import torch.nn as nn
import torch.nn.functional as F

from .common import count_params, evaluate, freeze, pretrained_base, train, trainable, set_seed


class Adapter(nn.Module):
    def __init__(self, d_model: int, bottleneck: int = 16):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck)
        self.up = nn.Linear(bottleneck, d_model)
        # zero up-projection => adapter(h) = h at step 0, so training starts from the base model
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(h)))   # d -> bottleneck -> d, plus its own skip connection


def apply_adapters(model, bottleneck: int = 16):
    freeze(model)
    for blk in model.blocks:
        # fill the identity slots TinyLM leaves after attention and after the MLP
        blk.adapter_attn = Adapter(model.cfg.d_model, bottleneck)
        blk.adapter_mlp = Adapter(model.cfg.d_model, bottleneck)
    return model


def demo(seed=0, task="reverse", steps=300):
    set_seed(seed)
    model = apply_adapters(pretrained_base(seed))
    before = evaluate(model, task)
    losses = train(model, trainable(model), task, steps=steps, lr=1e-2, seed=seed)
    after = evaluate(model, task)
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True), "total": count_params(model)}


if __name__ == "__main__":
    r = demo()
    print(f"Adapter trainable {r['trainable']}  acc {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
