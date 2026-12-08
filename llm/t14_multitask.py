"""14 - Multi-Task Tuning on a real LLM (MT-DNN: Liu et al., 2019; T5: Raffel et al., 2020)

One LoRA fine-tune on three tasks at once (GSM8K math, Alpaca instructions, SST-2
sentiment), mixed with T5's temperature-scaled sampling p_i ~ n_i^(1/T) so the
small task is not drowned out. `--sequential` trains the same tasks one after
another with the same total steps, to measure forgetting of the first task.
Math version: ftt/t14_multitask.py (mixing_weights is imported from there).

    python -m llm.t14_multitask [--smoke]
    python -m llm.t14_multitask --sequential [--smoke]
"""
from dataclasses import replace

from datasets import interleave_datasets
from peft import LoraConfig, get_peft_model

from ftt.t14_multitask import mixing_weights

from .common import Tracker, alpaca_sft, finish, gsm8k_sft, load_model, parse_args, run_sft, sst2_sft

TITLE = "14 Multi-Task"
# full train-split sizes on the Hub: the imbalance temperature sampling corrects for
REAL_SIZES = {"gsm8k": 7_473, "alpaca": 51_760, "sst2": 67_349}
TEMPERATURE = 2.0                                       # T=1 size-proportional, larger -> more uniform


def lora_model(cfg):
    return get_peft_model(load_model(cfg.model_id), LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                               target_modules="all-linear", task_type="CAUSAL_LM"))


def main():
    cfg, args = parse_args(__doc__, lambda p: p.add_argument("--sequential", action="store_true",
                                                             help="train tasks one after another (forgetting baseline)"))
    tasks = {"gsm8k": gsm8k_sft(cfg), "alpaca": alpaca_sft(cfg), "sst2": sst2_sft(cfg)}
    model = lora_model(cfg)
    if args.sequential:
        name, title = "t14_sequential", "14 Sequential (baseline)"
        step_cfg = replace(cfg, max_steps=max(1, cfg.max_steps // len(tasks)))   # same total compute
        with Tracker() as tr:
            for task, ds in tasks.items():                 # GSM8K first: does it survive the later tasks?
                trainer, tok, _ = run_sft(f"{name}/{task}", step_cfg, ds, learning_rate=2e-4, model=model)
        finish(name, title, cfg, args, trainer.model, tok, tr, order=list(tasks))
        return
    weights = mixing_weights(REAL_SIZES, TEMPERATURE)
    mixed = interleave_datasets([tasks[k] for k in weights], probabilities=list(weights.values()),
                                seed=cfg.seed, stopping_strategy="all_exhausted")
    trainer, tok, tr = run_sft("t14_multitask", cfg, mixed, learning_rate=2e-4, model=model)
    finish("t14_multitask", TITLE, cfg, args, trainer.model, tok, tr, mixing_weights=weights)


if __name__ == "__main__":
    main()
