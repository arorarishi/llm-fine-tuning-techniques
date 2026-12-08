"""05 - Instruction Tuning (FLAN: Wei et al., 2021, arXiv:2109.01652; InstructGPT SFT stage)

Full supervised fine-tuning of the base LLM on (instruction, response) pairs from
many tasks (Alpaca-cleaned, 52K examples) so it learns to follow instructions in
general. TRL applies the chat template (fixed prompt format) and trains on the
response tokens only (loss masking).  Math version: ftt/t05_instruction_tuning.py

    python -m llm.t05_instruction_tuning [--smoke]
"""
from .common import alpaca_sft, finish, parse_args, run_sft

NAME, TITLE = "t05_instruction_tuning", "05 Instruction Tuning"


def main():
    cfg, args = parse_args(__doc__)
    # all weights train (no peft_config), so use a small learning rate
    trainer, tok, tr = run_sft(NAME, cfg, alpaca_sft(cfg), learning_rate=1e-5)
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr)


if __name__ == "__main__":
    main()
