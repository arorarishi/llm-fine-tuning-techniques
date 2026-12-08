"""08 - Soft Prompts / Prompt Tuning (Lester et al., 2021, arXiv:2104.08691)

Idea: learn a handful of "virtual token" embeddings that are prepended to the
input embeddings. The model is untouched; only those embeddings (P x d numbers)
train. The paper recommends initializing them from real vocabulary embeddings.

Compared with Prefix Tuning (03): soft prompts live only at the input layer.
Compared with P-Tuning (06): no prompt encoder, the embeddings are trained directly.
"""
import torch
import torch.nn as nn

from .common import count_params, evaluate, freeze, pretrained_base, train, set_seed


class SoftPromptModel(nn.Module):
    """Prepends n_virtual learned embeddings; returns logits for the real tokens only."""

    def __init__(self, base, n_virtual: int = 8):
        super().__init__()
        self.base, self.n_virtual = freeze(base), n_virtual
        # Lester et al.: initialize from real vocabulary embeddings, not random noise
        idx = torch.randint(0, base.cfg.vocab_size, (n_virtual,))
        self.soft_prompt = nn.Parameter(base.tok_emb.weight[idx].detach().clone())

    def prompt_embeddings(self, batch_size):
        return self.soft_prompt.unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, idx):
        # [virtual tokens | real tokens] at the input layer only (prefix tuning: every layer)
        emb = torch.cat([self.prompt_embeddings(idx.size(0)), self.base.tok_emb(idx)], 1)
        # drop the virtual positions so logits line up with the real tokens/labels
        return self.base(inputs_embeds=emb)[:, self.n_virtual:]


def demo(seed=0, task="reverse", steps=300):
    set_seed(seed)
    model = SoftPromptModel(pretrained_base(seed))
    before = evaluate(model, task)
    losses = train(model, [model.soft_prompt], task, steps=steps, lr=3e-2, seed=seed)
    after = evaluate(model, task)
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True)}


if __name__ == "__main__":
    r = demo()
    print(f"SoftPrompt trainable {r['trainable']}  acc {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
