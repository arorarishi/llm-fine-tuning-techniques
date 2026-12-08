"""Shared training / evaluation helpers and the cached 'pretrained' base model."""
import copy
import functools

import torch
import torch.nn.functional as F

from .data import make_batch
from .model import Config, TinyLM


def set_seed(seed: int = 0) -> torch.Generator:
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def count_params(model, only_trainable=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not only_trainable)


def lm_loss(logits, labels):
    # flatten (B, T, V) -> (B*T, V); ignore_index skips the -100 prompt positions
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)


def train(forward, params, task, steps=300, lr=3e-3, batch_size=64, seed=0):
    """forward(input_ids) -> logits aligned with input_ids. Returns per-step losses."""
    g = torch.Generator().manual_seed(seed)              # private data stream: same batches every run
    # only `params` are optimized: this is how each PEFT method restricts what trains
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        x, y = make_batch(task, batch_size, generator=g)
        loss = lm_loss(forward(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def evaluate(forward, task, batches=4, batch_size=256, seed=123):
    """Returns (loss, token accuracy on answer tokens)."""
    g = torch.Generator().manual_seed(seed)
    tot_loss, correct, count = 0.0, 0, 0
    for _ in range(batches):
        x, y = make_batch(task, batch_size, generator=g)
        logits = forward(x)
        tot_loss += lm_loss(logits, y).item()
        m = y != -100                                     # score answer tokens only
        correct += (logits.argmax(-1)[m] == y[m]).sum().item()
        count += m.sum().item()
    return tot_loss / batches, correct / count


@functools.lru_cache(maxsize=None)
def _pretrained(seed: int):
    # fork_rng: building (or not building, when cached) the base model must not
    # change the global RNG stream, so every demo is reproducible on its own.
    with torch.random.fork_rng(), torch.enable_grad():
        torch.manual_seed(seed)
        model = TinyLM(Config())
        # "Pre-training": the base model learns copy + sort. Fine-tuning targets are new tasks.
        train(model, model.parameters(), ["copy", "sort"] * 32, steps=400, lr=3e-3, seed=seed)
    return model.eval()


def pretrained_base(seed: int = 0) -> TinyLM:
    """A fresh copy of the cached base model (pre-trained on copy + sort)."""
    return copy.deepcopy(_pretrained(seed))
