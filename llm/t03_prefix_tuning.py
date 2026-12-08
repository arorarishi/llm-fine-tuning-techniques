"""03 - Prefix Tuning on a real LLM (Li & Liang, 2021, arXiv:2101.00190)

Keep the LLM frozen; learn key/value vectors that are prepended to the attention
of every layer. Trained through an MLP reparameterization (prefix_projection)
for stability, as in the paper.  Math version: ftt/t03_prefix_tuning.py

    python -m llm.t03_prefix_tuning [--smoke]
"""
from peft import PrefixTuningConfig

from .common import finish, gsm8k_sft, parse_args, run_sft

NAME, TITLE = "t03_prefix_tuning", "03 Prefix Tuning"


def main():
    cfg, args = parse_args(__doc__)
    prefix = PrefixTuningConfig(
        num_virtual_tokens=20,      # prefix length per layer
        prefix_projection=True,     # train through an MLP (the paper's reparameterization)
        encoder_hidden_size=512,    # hidden size of that MLP
        task_type="CAUSAL_LM",
    )
    # prompt-style methods need a much larger learning rate than weight-space methods
    # gradient checkpointing (TRL's default) drops the prefix from the attention mask -> shape
    # mismatch, so it is off here; prefix tuning trains few parameters, memory is not the issue
    trainer, tok, tr = run_sft(NAME, cfg, gsm8k_sft(cfg), learning_rate=1e-2, peft_config=prefix,
                               gradient_checkpointing=False)
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr)


if __name__ == "__main__":
    main()
