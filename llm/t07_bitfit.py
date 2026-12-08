"""07 - BitFit: bias-only fine-tuning on a real LLM (Ben Zaken et al., 2021, arXiv:2106.10199)

Freeze every weight matrix; train only bias terms. Many modern LLMs have *no*
biases (Llama, SmolLM, Mistral), which makes BitFit impossible there. Qwen2.5 keeps
biases on the q/k/v projections, which is one reason it is the default model.
Math version: ftt/t07_bitfit.py

    python -m llm.t07_bitfit [--smoke]
"""
import sys

from .common import finish, gsm8k_sft, load_model, parse_args, run_sft

NAME, TITLE = "t07_bitfit", "07 BitFit"


def apply_bitfit(model):
    n = 0
    for name, p in model.named_parameters():
        p.requires_grad_(name.endswith(".bias"))     # biases train, everything else frozen
        n += p.requires_grad
    if n == 0:
        sys.exit(f"{model.config._name_or_path} has no bias terms, so BitFit has nothing to train. "
                 "Pick a model with biases (e.g. Qwen2.5).")
    return model


def main():
    cfg, args = parse_args(__doc__)
    model = apply_bitfit(load_model(cfg.model_id))
    # very few parameters -> a larger learning rate than full fine-tuning
    trainer, tok, tr = run_sft(NAME, cfg, gsm8k_sft(cfg), learning_rate=1e-3, model=model)
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr)


if __name__ == "__main__":
    main()
