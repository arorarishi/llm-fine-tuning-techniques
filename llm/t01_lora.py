"""01 - LoRA on a real LLM (Hu et al., 2021, arXiv:2106.09685)

Freeze every weight W of the LLM and learn a low-rank update W + (alpha/r)*B@A on
all linear layers. Trains ~1% of the parameters; the adapter can be merged into W
afterwards for zero inference overhead.  Math version: ftt/t01_lora.py

Task: GSM8K (grade-school math) with supervised fine-tuning.

    python -m llm.t01_lora            # real run (GPU recommended)
    python -m llm.t01_lora --smoke    # 2-step plumbing check on CPU
"""
from peft import LoraConfig

from .common import finish, gsm8k_sft, parse_args, run_sft

NAME, TITLE = "t01_lora", "01 LoRA"


def main():
    cfg, args = parse_args(__doc__)
    lora = LoraConfig(
        r=16,                        # rank of the update: the capacity knob
        lora_alpha=32,               # scale = alpha / r; alpha = 2r is the common default
        lora_dropout=0.05,
        target_modules="all-linear", # q,k,v,o + MLP projections (QLoRA paper: all layers matter)
        task_type="CAUSAL_LM",
    )
    # B starts at zero, so step 0 is exactly the base model (tested in tests/test_peft.py for ftt/)
    trainer, tok, tr = run_sft(NAME, cfg, gsm8k_sft(cfg), learning_rate=2e-4, peft_config=lora)
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr)


if __name__ == "__main__":
    main()
