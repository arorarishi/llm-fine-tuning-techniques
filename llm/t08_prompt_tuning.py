"""08 - Soft Prompts / Prompt Tuning on a real LLM (Lester et al., 2021, arXiv:2104.08691)

Learn only a few virtual-token embeddings prepended to the input; the LLM is
untouched. Initialized from the embeddings of a real text prompt, as the paper
recommends. Expect it to trail LoRA on a 0.5B model: the paper shows prompt
tuning only catches up with full fine-tuning at ~10B parameters.
Math version: ftt/t08_prompt_tuning.py

    python -m llm.t08_prompt_tuning [--smoke]
"""
from peft import PromptTuningConfig, PromptTuningInit

from .common import finish, gsm8k_sft, parse_args, run_sft

NAME, TITLE = "t08_prompt_tuning", "08 Soft Prompts"


def main():
    cfg, args = parse_args(__doc__)
    soft = PromptTuningConfig(
        num_virtual_tokens=20,
        prompt_tuning_init=PromptTuningInit.TEXT,     # start from real token embeddings
        prompt_tuning_init_text="Solve this grade-school math problem step by step:",
        tokenizer_name_or_path=cfg.model_id,
        task_type="CAUSAL_LM",
    )
    trainer, tok, tr = run_sft(NAME, cfg, gsm8k_sft(cfg), learning_rate=3e-2, peft_config=soft)
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr)


if __name__ == "__main__":
    main()
