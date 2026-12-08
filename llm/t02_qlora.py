"""02 - QLoRA: LoRA on a 4-bit quantized LLM (Dettmers et al., 2023, arXiv:2305.14314)

Load the frozen base in 4-bit NormalFloat (NF4) with double quantization of the
block scales, compute in bf16, and train LoRA adapters on top. Same quality as
LoRA at roughly a quarter of the base-weight memory.  Math version: ftt/t02_qlora.py

Needs a CUDA GPU and `pip install bitsandbytes` (its 4-bit kernels are CUDA-first).

    python -m llm.t02_qlora
"""
import sys

import torch
from peft import LoraConfig, prepare_model_for_kbit_training

from .common import finish, gsm8k_sft, load_model, parse_args, run_sft

NAME, TITLE = "t02_qlora", "02 QLoRA"


def main():
    cfg, args = parse_args(__doc__)
    if not torch.cuda.is_available():
        sys.exit("QLoRA needs a CUDA GPU (bitsandbytes 4-bit kernels). Run t01_lora for the CPU-friendly version.")
    from transformers import BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",             # the 16 NF4 levels (see NF4 table in ftt/t02_qlora.py)
        bnb_4bit_use_double_quant=True,        # also quantize the per-block absmax scales
        bnb_4bit_compute_dtype=torch.bfloat16, # dequantize to bf16 for each matmul
    )
    model = load_model(cfg.model_id, quantization_config=bnb)
    # casts norms to fp32 and enables input grads so gradients reach the adapters through 4-bit layers
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer, tok, tr = run_sft(NAME, cfg, gsm8k_sft(cfg), learning_rate=2e-4, model=model, peft_config=lora)
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr, base_bits=4)


if __name__ == "__main__":
    main()
