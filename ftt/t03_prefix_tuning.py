"""03 - Prefix Tuning (Li & Liang, 2021, arXiv:2101.00190)

Idea: keep the LM frozen and learn continuous key/value vectors that are
prepended to the attention of *every* layer. Real tokens can attend to the
prefix, so it steers the computation at every depth. The paper trains the
prefix through an MLP reparameterization for stability; after training the MLP
can be discarded and only the resulting key/value tensors kept.
"""
import torch
import torch.nn as nn

from .common import count_params, evaluate, freeze, pretrained_base, train, set_seed


class PrefixEncoder(nn.Module):
    def __init__(self, cfg, prefix_len: int = 8, hidden: int = 128):
        super().__init__()
        self.cfg, self.P = cfg, prefix_len
        self.prefix_tokens = nn.Parameter(torch.randn(prefix_len, cfg.d_model) * 0.02)
        # reparameterization MLP: one small vector per prefix slot -> K and V for every layer
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, hidden), nn.Tanh(),
                                 nn.Linear(hidden, cfg.n_layer * 2 * cfg.d_model))

    def forward(self, batch_size: int):
        c = self.cfg
        kv = self.mlp(self.prefix_tokens)                               # P, L*2*d
        # split into (layer, K/V, head) and move the prefix axis next to d_head
        kv = kv.view(self.P, c.n_layer, 2, c.n_head, c.d_head).permute(1, 2, 3, 0, 4)
        # same prefix for every example in the batch (expand = no copy)
        kv = kv.unsqueeze(2).expand(-1, -1, batch_size, -1, -1, -1)     # L,2,B,h,P,dh
        return [(kv[i, 0], kv[i, 1]) for i in range(c.n_layer)]


class PrefixTuned(nn.Module):
    def __init__(self, base, prefix_len: int = 8):
        super().__init__()
        self.base = freeze(base)                     # the LM itself never changes
        self.prefix = PrefixEncoder(base.cfg, prefix_len)

    def forward(self, idx):
        return self.base(idx, prefix_kv=self.prefix(idx.size(0)))


def demo(seed=0, task="reverse", steps=300):
    set_seed(seed)
    model = PrefixTuned(pretrained_base(seed))
    before = evaluate(model, task)
    losses = train(model, model.prefix.parameters(), task, steps=steps, lr=3e-3, seed=seed)
    after = evaluate(model, task)
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True)}


if __name__ == "__main__":
    r = demo()
    print(f"Prefix trainable {r['trainable']}  acc {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
