"""06 - P-Tuning (Liu et al., 2021, "GPT Understands, Too", arXiv:2103.10385)

Idea: like soft prompts, but the virtual-token embeddings are *produced* by a
small prompt encoder (a bidirectional LSTM + MLP) instead of being free
parameters. The encoder couples the virtual tokens, which the paper found makes
optimization faster and more stable. After training, the encoder output can be
cached and the encoder thrown away.

P-Tuning v2 (Liu et al., 2022) moves the trainable prompts into every layer,
which makes it essentially Prefix Tuning (03).
"""
import torch
import torch.nn as nn

from .common import count_params, evaluate, pretrained_base, train, set_seed
from .t08_prompt_tuning import SoftPromptModel


class PromptEncoder(nn.Module):
    def __init__(self, n_virtual: int, d_model: int, hidden: int = 64):
        super().__init__()
        self.inputs = nn.Parameter(torch.randn(n_virtual, d_model) * 0.02)
        self.lstm = nn.LSTM(d_model, hidden, batch_first=True, bidirectional=True)
        self.mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, d_model))

    def forward(self):
        # the BiLSTM lets every virtual token depend on its neighbours (the paper's key change)
        h, _ = self.lstm(self.inputs.unsqueeze(0))
        return self.mlp(h).squeeze(0)                     # n_virtual, d_model


class PTuningModel(SoftPromptModel):
    def __init__(self, base, n_virtual: int = 8):
        super().__init__(base, n_virtual)
        del self.soft_prompt                              # replaced by the encoder
        self.encoder = PromptEncoder(n_virtual, base.cfg.d_model)

    def prompt_embeddings(self, batch_size):
        # recomputed every forward during training; cache it once training is done
        return self.encoder().unsqueeze(0).expand(batch_size, -1, -1)


def demo(seed=0, task="reverse", steps=300):
    set_seed(seed)
    model = PTuningModel(pretrained_base(seed))
    before = evaluate(model, task)
    losses = train(model, model.encoder.parameters(), task, steps=steps, lr=1e-2, seed=seed)
    after = evaluate(model, task)
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True)}


if __name__ == "__main__":
    r = demo()
    print(f"P-Tuning trainable {r['trainable']}  acc {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
