"""02 - QLoRA: LoRA on a 4-bit quantized base (Dettmers et al., 2023, arXiv:2305.14314)

Idea: store the frozen base weights in 4-bit NormalFloat (NF4) with one absmax
scale per block of 64 values, dequantize on the fly in forward, and train LoRA
adapters in full precision on top. Gradients flow *through* the frozen 4-bit
weights into the adapters only.

This is a readable reference implementation (pure PyTorch); production code
uses bitsandbytes CUDA kernels and also quantizes the absmax scales
("double quantization") and uses paged optimizers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import count_params, evaluate, freeze, pretrained_base, train, trainable, set_seed
from .t01_lora import apply_lora

# The 16 NF4 levels: quantiles of N(0, 1) rescaled to [-1, 1] (from the paper / bitsandbytes)
NF4 = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
])


def quantize_nf4(w: torch.Tensor, block: int = 64):
    """Returns (packed uint8 codes, per-block absmax, original shape)."""
    flat = w.detach().float().reshape(-1)
    pad = (-flat.numel()) % block
    flat = F.pad(flat, (0, pad)).view(-1, block)
    # one scale per block of 64: an outlier only hurts the precision of its own block
    absmax = flat.abs().amax(1, keepdim=True).clamp_min(1e-12)
    # normalize to [-1, 1], then snap each value to the nearest of the 16 NF4 levels
    codes = (flat / absmax).unsqueeze(-1).sub(NF4).abs().argmin(-1).to(torch.uint8).reshape(-1)
    if codes.numel() % 2:
        codes = F.pad(codes, (0, 1))
    packed = (codes[0::2] << 4) | codes[1::2]          # two 4-bit codes per byte
    return packed, absmax.squeeze(1), w.shape


def dequantize_nf4(packed, absmax, shape, block: int = 64):
    codes = torch.stack([packed >> 4, packed & 0xF], 1).reshape(-1).long()
    n = absmax.numel() * block
    vals = NF4[codes[:n]].view(-1, block) * absmax.unsqueeze(1)   # code -> level -> rescale
    return vals.reshape(-1)[: torch.Size(shape).numel()].view(shape)


class QuantLinear(nn.Module):
    """Frozen linear layer whose weight lives in 4-bit NF4."""

    def __init__(self, linear: nn.Linear, block: int = 64):
        super().__init__()
        self.in_features, self.out_features, self.block = linear.in_features, linear.out_features, block
        packed, absmax, shape = quantize_nf4(linear.weight, block)
        # buffers, not Parameters: the 4-bit base is stored but never receives gradients
        self.register_buffer("packed", packed)
        self.register_buffer("absmax", absmax)
        self.shape = shape
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def weight(self):
        return dequantize_nf4(self.packed, self.absmax, self.shape, self.block)

    def forward(self, x):
        # dequantize on the fly; autograd flows through to x (and on to the LoRA path)
        return F.linear(x, self.weight(), self.bias)

    def storage_bytes(self):
        return self.packed.numel() + self.absmax.numel() * 4   # 0.5 B/weight + 4 B per 64-block


def quantize_model(model, block: int = 64):
    freeze(model)
    for blk in model.blocks:
        for parent in (blk.attn, blk.mlp):
            for name, layer in list(parent.named_children()):
                if isinstance(layer, nn.Linear):
                    setattr(parent, name, QuantLinear(layer, block))
    return model


def demo(seed=0, task="reverse", steps=300):
    set_seed(seed)
    model = apply_lora(quantize_model(pretrained_base(seed)))   # quantize first, then add LoRA
    before = evaluate(model, task)
    losses = train(model, trainable(model), task, steps=steps, lr=1e-2, seed=seed)
    after = evaluate(model, task)
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True)}


if __name__ == "__main__":
    r = demo()
    print(f"QLoRA trainable {r['trainable']}  acc {r['before'][1]:.2f} -> {r['after'][1]:.2f}")
