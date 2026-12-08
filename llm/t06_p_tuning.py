"""06 - P-Tuning on a real LLM (Liu et al., 2021, "GPT Understands, Too", arXiv:2103.10385)

Virtual-token embeddings are produced by a small prompt encoder (a bidirectional
LSTM, as in the paper) instead of being free parameters, then prepended to the
input.  Math version: ftt/t06_p_tuning.py

    python -m llm.t06_p_tuning [--smoke]
"""
from peft import PromptEncoderConfig, PromptEncoderReparameterizationType

from .common import finish, gsm8k_sft, parse_args, run_sft

NAME, TITLE = "t06_p_tuning", "06 P-Tuning"


def main():
    cfg, args = parse_args(__doc__)
    ptune = PromptEncoderConfig(
        num_virtual_tokens=20,
        encoder_reparameterization_type=PromptEncoderReparameterizationType.LSTM,  # paper's choice (PEFT default: MLP)
        encoder_hidden_size=128,
        task_type="CAUSAL_LM",
    )
    trainer, tok, tr = run_sft(NAME, cfg, gsm8k_sft(cfg), learning_rate=1e-3, peft_config=ptune)
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr)


if __name__ == "__main__":
    main()
