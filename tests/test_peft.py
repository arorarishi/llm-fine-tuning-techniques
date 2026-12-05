"""Validation tests for the parameter-efficient methods: 01 LoRA, 02 QLoRA, 03 Prefix,
04 Adapters, 06 P-Tuning, 07 BitFit, 08 Soft Prompts."""
import pytest
import torch
import torch.nn as nn

from ftt import (t01_lora, t02_qlora, t03_prefix_tuning, t04_adapter_tuning, t06_p_tuning,
                 t07_bitfit, t08_prompt_tuning)
from ftt.common import make_batch, pretrained_base


@pytest.fixture(scope="module")
def x():
    return make_batch("reverse", 8, generator=torch.Generator().manual_seed(1))[0]


# ---------- 01 LoRA ----------
class TestLoRA:
    def test_identity_at_init(self, x):
        base = pretrained_base()
        lora = t01_lora.apply_lora(pretrained_base())
        assert torch.allclose(base(x), lora(x), atol=1e-6), "B=0 => adapted model == base at step 0"

    def test_only_lora_params_train(self):
        m = t01_lora.apply_lora(pretrained_base())
        names = [n for n, p in m.named_parameters() if p.requires_grad]
        assert names and all("lora_" in n for n in names)

    def test_update_is_low_rank(self):
        m = t01_lora.apply_lora(pretrained_base(), r=4)
        mod = t01_lora.lora_modules(m)[0]
        nn.init.normal_(mod.lora_B)
        assert torch.linalg.matrix_rank(mod.delta_weight()) <= 4

    def test_merge_matches_unmerged(self, x):
        r = t01_lora.demo(steps=30)
        m = r["model"]
        y1 = m(x)
        for mod in t01_lora.lora_modules(m):
            mod.merge()
        assert torch.allclose(y1, m(x), atol=1e-4)

    def test_learns_new_task(self):
        r = t01_lora.demo()
        assert r["after"][1] > 0.95 and r["before"][1] < 0.4
        assert r["trainable"] / r["total"] < 0.1


# ---------- 02 QLoRA ----------
class TestQLoRA:
    def test_nf4_roundtrip_error_is_small(self):
        w = torch.randn(128, 64)
        packed, absmax, shape = t02_qlora.quantize_nf4(w)
        wq = t02_qlora.dequantize_nf4(packed, absmax, shape)
        rel = (w - wq).norm() / w.norm()
        assert rel < 0.12, f"NF4 relative error too high: {rel:.3f}"

    def test_exact_levels_survive(self):
        block = t02_qlora.NF4.repeat(4)   # 64 values that are exactly NF4 levels (absmax = 1)
        packed, absmax, shape = t02_qlora.quantize_nf4(block)
        assert torch.allclose(t02_qlora.dequantize_nf4(packed, absmax, shape), block)

    def test_storage_is_about_4_bits(self):
        lin = nn.Linear(256, 256)
        q = t02_qlora.QuantLinear(lin)
        bits_per_weight = 8 * q.storage_bytes() / lin.weight.numel()
        assert bits_per_weight < 4.6   # 4 bits + one fp32 absmax per 64 weights = 4.5

    def test_base_has_no_trainable_or_float_weights(self):
        m = t01_lora.apply_lora(t02_qlora.quantize_model(pretrained_base()))
        assert all("lora_" in n or not p.requires_grad for n, p in m.named_parameters())
        assert any(isinstance(mod, t02_qlora.QuantLinear) for mod in m.modules())

    def test_learns_new_task(self):
        r = t02_qlora.demo()
        assert r["after"][1] > 0.95


# ---------- 03 Prefix Tuning ----------
class TestPrefix:
    def test_prefix_shapes(self):
        cfg = pretrained_base().cfg
        kv = t03_prefix_tuning.PrefixEncoder(cfg, prefix_len=5)(batch_size=3)
        assert len(kv) == cfg.n_layer
        assert kv[0][0].shape == (3, cfg.n_head, 5, cfg.d_head)

    def test_base_frozen(self):
        m = t03_prefix_tuning.PrefixTuned(pretrained_base())
        assert not any(p.requires_grad for p in m.base.parameters())

    def test_learns_new_task(self):
        r = t03_prefix_tuning.demo()
        assert r["after"][1] > r["before"][1] + 0.4
        assert all(torch.equal(a, b) for a, b in zip(r["model"].base.parameters(), pretrained_base().parameters()))


# ---------- 04 Adapters ----------
class TestAdapters:
    def test_identity_at_init(self, x):
        base = pretrained_base()
        m = t04_adapter_tuning.apply_adapters(pretrained_base())
        assert torch.allclose(base(x), m(x), atol=1e-6)

    def test_only_adapters_train(self):
        m = t04_adapter_tuning.apply_adapters(pretrained_base())
        assert all("adapter_" in n for n, p in m.named_parameters() if p.requires_grad)

    def test_learns_new_task(self):
        r = t04_adapter_tuning.demo()
        assert r["after"][1] > 0.95 and r["trainable"] / r["total"] < 0.1


# ---------- 06 P-Tuning ----------
class TestPTuning:
    def test_prompts_come_from_encoder(self):
        m = t06_p_tuning.PTuningModel(pretrained_base(), n_virtual=6)
        assert not hasattr(m, "soft_prompt")
        assert m.prompt_embeddings(2).shape == (2, 6, m.base.cfg.d_model)
        assert all(n.startswith("encoder.") for n, p in m.named_parameters() if p.requires_grad)

    def test_output_aligned_to_real_tokens(self, x):
        m = t06_p_tuning.PTuningModel(pretrained_base())
        assert m(x).shape[:2] == x.shape

    def test_improves_over_base(self):
        r = t06_p_tuning.demo()
        assert r["after"][0] < r["before"][0] * 0.6
        assert r["after"][1] > r["before"][1] + 0.2


# ---------- 07 BitFit ----------
class TestBitFit:
    def test_only_biases_train(self):
        m = t07_bitfit.apply_bitfit(pretrained_base())
        names = [n for n, p in m.named_parameters() if p.requires_grad]
        assert names and all(n.endswith(".bias") for n in names)

    def test_weights_unchanged_after_training(self):
        r = t07_bitfit.demo(steps=50)
        base = pretrained_base().state_dict()
        for n, p in r["model"].state_dict().items():
            if not n.endswith(".bias"):
                assert torch.equal(p, base[n]), n

    def test_tiny_fraction_and_learns(self):
        r = t07_bitfit.demo()
        assert r["trainable"] / r["total"] < 0.02
        assert r["after"][1] > r["before"][1] + 0.3


# ---------- 08 Soft Prompts ----------
class TestSoftPrompts:
    def test_only_prompt_trains(self):
        m = t08_prompt_tuning.SoftPromptModel(pretrained_base(), n_virtual=8)
        assert [n for n, p in m.named_parameters() if p.requires_grad] == ["soft_prompt"]
        assert m.soft_prompt.numel() == 8 * m.base.cfg.d_model

    def test_init_from_vocab_embeddings(self):
        m = t08_prompt_tuning.SoftPromptModel(pretrained_base())
        vocab = m.base.tok_emb.weight
        assert all((vocab == row).all(-1).any() for row in m.soft_prompt)

    def test_improves_over_base(self):
        r = t08_prompt_tuning.demo()
        assert r["after"][0] < r["before"][0] * 0.6
        assert r["after"][1] > r["before"][1] + 0.2
