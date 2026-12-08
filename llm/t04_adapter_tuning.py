"""04 - Adapter Tuning on a real LLM (Houlsby et al., 2019, arXiv:1902.00751)

Insert a bottleneck MLP (down -> GELU -> up, with its own residual) after the
attention output and after the MLP of every decoder layer. Only the adapters
train. PEFT has no Houlsby adapter, so this file adds them by hand in ~20 lines.
Math version: ftt/t04_adapter_tuning.py

    python -m llm.t04_adapter_tuning [--smoke]
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import finish, gsm8k_sft, load_model, output_path, parse_args, run_sft

NAME, TITLE = "t04_adapter_tuning", "04 Adapter Tuning"


class Adapter(nn.Module):
    def __init__(self, d_model, bottleneck=64):
        super().__init__()
        self.down, self.up = nn.Linear(d_model, bottleneck), nn.Linear(bottleneck, d_model)
        nn.init.zeros_(self.up.weight)        # identity at init: training starts from the base model
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(h)))


def add_adapters(model, bottleneck=64):
    for p in model.parameters():
        p.requires_grad_(False)               # freeze the whole LLM
    d = model.config.hidden_size
    for layer in model.model.layers:          # Llama/Qwen/Mistral-style decoder layout
        # attention sub-layer output = o_proj; MLP sub-layer output = mlp(...)
        layer.self_attn.o_proj = nn.Sequential(layer.self_attn.o_proj, Adapter(d, bottleneck))
        layer.mlp = nn.Sequential(layer.mlp, Adapter(d, bottleneck))
    return model.to(model.dtype)              # adapters in the same dtype as the base (bf16 on GPU)


def main():
    cfg, args = parse_args(__doc__)
    model = add_adapters(load_model(cfg.model_id))
    trainer, tok, tr = run_sft(NAME, cfg, gsm8k_sft(cfg), learning_rate=1e-4, model=model)
    # custom modules aren't a PEFT format, so save just the adapter weights (a few MB)
    os.makedirs(output_path(cfg, NAME), exist_ok=True)
    torch.save({n: p for n, p in trainer.model.named_parameters() if p.requires_grad},
               os.path.join(output_path(cfg, NAME), "adapters.pt"))
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr, save=False)


if __name__ == "__main__":
    main()
