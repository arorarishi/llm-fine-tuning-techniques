"""A tiny GPT-style language model, small enough to train on a laptop CPU in seconds.

It exposes three hooks so every fine-tuning technique in this repo can plug in
without monkey-patching:

* ``prefix_kv``      - per-layer (key, value) tensors prepended inside attention
                       (Prefix Tuning, P-Tuning v2)
* ``inputs_embeds``  - feed embeddings instead of token ids
                       (Prompt Tuning / Soft Prompts, P-Tuning)
* ``block.adapter_attn`` / ``block.adapter_mlp`` - identity slots after each
                       sub-layer (Adapter Tuning)
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32
    d_model: int = 64
    n_layer: int = 2
    n_head: int = 4
    max_len: int = 64

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.n_head, self.d_head = cfg.n_head, cfg.d_head
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def _split(self, x):
        B, T, _ = x.shape
        # (B, T, d) -> (B, heads, T, d_head): every head attends independently
        return x.view(B, T, self.n_head, self.d_head).transpose(1, 2)  # B,h,T,dh

    def forward(self, x, prefix_kv=None):
        B, T, D = x.shape
        q, k, v = self._split(self.q(x)), self._split(self.k(x)), self._split(self.v(x))
        P = 0
        if prefix_kv is not None:
            pk, pv = prefix_kv  # each B,h,P,dh
            P = pk.size(2)
            # Prefix Tuning: learned K/V slots are placed *before* the real keys/values,
            # so every query can read them. Queries are not extended (prefix makes no output).
            k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
        # prefix positions are always visible; real tokens are causal
        # row i (query i) may see columns 0..P+i: all P prefix slots + real tokens 0..i
        mask = torch.ones(T, P + T, dtype=torch.bool, device=x.device).tril(diagonal=P)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn, self.mlp = Attention(cfg), MLP(cfg)
        self.adapter_attn: nn.Module = nn.Identity()
        self.adapter_mlp: nn.Module = nn.Identity()

    def forward(self, x, prefix_kv=None):
        # Pre-LayerNorm residual block. The adapter slot wraps the sub-layer *output*,
        # before it is added back to the residual stream (Houlsby placement).
        x = x + self.adapter_attn(self.attn(self.ln1(x), prefix_kv))
        x = x + self.adapter_mlp(self.mlp(self.ln2(x)))
        return x


class TinyLM(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, idx=None, inputs_embeds=None, prefix_kv=None, return_hidden=False):
        # Soft prompts / P-Tuning pass ready-made embeddings (virtual tokens + real tokens)
        x = self.tok_emb(idx) if inputs_embeds is None else inputs_embeds
        T = x.size(1)
        x = x + self.pos_emb(torch.arange(T, device=x.device))
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if prefix_kv is None else prefix_kv[i])   # one (K, V) prefix per layer
        h = self.ln_f(x)
        logits = self.head(h)
        # reward models and the PPO critic read the final hidden state h
        return (logits, h) if return_hidden else logits
