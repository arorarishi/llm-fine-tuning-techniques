"""Shared plumbing for the llm/ scripts: CLI, model loading, datasets, timing,
SFT runner and the results file every technique writes.

Data formats follow TRL's conventions so the trainers can apply the chat
template themselves:

* SFT:         {"prompt": [user msg], "completion": [assistant msg]}
               TRL trains on the completion only (the same loss masking as
               ftt/t05_instruction_tuning.py).
* RL prompts:  {"prompt": [user msg], "answer": "72"}  (answer is used by reward functions)
* Preferences: {"chosen": [user, assistant], "rejected": [user, assistant]}
"""
import argparse
import json
import os
import re
import resource
import time
from dataclasses import asdict, replace

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import DEFAULT, SMOKE, Config

GSM8K_INSTRUCTION = "Solve the problem step by step. End with a line '#### <number>'."


# ----- CLI -----------------------------------------------------------------------------

def parse_args(description: str, extra=None):
    """Common flags for every script. Returns (cfg, args)."""
    p = argparse.ArgumentParser(description=description.split("\n")[0])
    p.add_argument("--smoke", action="store_true", help="tiny model, 2 steps: check the script runs")
    p.add_argument("--model", help="override Config.model_id")
    p.add_argument("--max_steps", type=int, help="override Config.max_steps")
    p.add_argument("--no_eval", action="store_true", help="train only, skip the evaluation suite")
    if extra:
        extra(p)
    args = p.parse_args()
    cfg: Config = SMOKE if args.smoke else DEFAULT
    if args.model:
        cfg = replace(cfg, model_id=args.model)
    if args.max_steps:
        cfg = replace(cfg, max_steps=args.max_steps)
    torch.manual_seed(cfg.seed)
    return cfg, args


# ----- models ------------------------------------------------------------------------------

def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:                      # some LMs ship without one
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id: str, **kw):
    # bf16 on GPU halves memory; CPU (smoke runs) stays in fp32 for portability.
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)


def count_params(model):
    """(trainable, total). PEFT's counter handles 4-bit weights (QLoRA) correctly."""
    if hasattr(model, "get_nb_trainable_parameters"):
        return model.get_nb_trainable_parameters()
    total = sum(p.numel() for p in model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad), total


class Tracker:
    """Wall time and peak memory of the block it wraps (GPU memory on CUDA, process RSS on CPU)."""

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0
        if torch.cuda.is_available():
            self.peak_gb = torch.cuda.max_memory_allocated() / 1e9
        else:                                       # ru_maxrss is KiB on Linux
            self.peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        return False


# ----- datasets ----------------------------------------------------------------------------

def gsm8k_final_answer(solution: str) -> str:
    """GSM8K solutions end with '#### 72'."""
    return solution.split("####")[-1].strip().replace(",", "")


def extract_answer(text: str) -> str | None:
    """The model's final number: after '####' if present, else the last number in the text."""
    if "####" in text:
        text = text.split("####")[-1]
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _user(text):
    return [{"role": "user", "content": text}]


def _assistant(text):
    return [{"role": "assistant", "content": text}]


def gsm8k_sft(cfg, split="train", n=None):
    ds = load_dataset(*cfg.gsm8k, split=f"{split}[:{n or cfg.n_train}]")
    # '<<48/2=24>>' are calculator annotations; strip them so the model learns plain text
    return ds.map(lambda r: {"prompt": _user(f"{r['question']}\n{GSM8K_INSTRUCTION}"),
                             "completion": _assistant(re.sub(r"<<[^>]*>>", "", r["answer"]))},
                  remove_columns=ds.column_names)


def gsm8k_prompts(cfg, split="train", n=None):
    """Prompts + the reference answer, for RL reward functions and evaluation."""
    ds = load_dataset(*cfg.gsm8k, split=f"{split}[:{n or cfg.n_rl_prompts}]")
    return ds.map(lambda r: {"prompt": _user(f"{r['question']}\n{GSM8K_INSTRUCTION}"),
                             "answer": gsm8k_final_answer(r["answer"])},
                  remove_columns=ds.column_names)


def alpaca_sft(cfg, n=None):
    ds = load_dataset(cfg.alpaca, split=f"train[:{n or cfg.n_train}]")

    def fmt(r):
        q = r["instruction"] + (f"\n\n{r['input']}" if r["input"] else "")
        return {"prompt": _user(q), "completion": _assistant(r["output"])}
    return ds.map(fmt, remove_columns=ds.column_names)


def sst2_sft(cfg, n=None):
    ds = load_dataset(cfg.sst2, split=f"train[:{n or cfg.n_train}]")
    return ds.map(lambda r: {"prompt": _user(f"Is the sentiment of this review positive or negative?\n\n{r['sentence']}"),
                             "completion": _assistant("positive" if r["label"] == 1 else "negative")},
                  remove_columns=ds.column_names)


def preference_pairs(cfg, split="train", n=None):
    ds = load_dataset(cfg.prefs, split=f"{split}[:{n or cfg.n_pref}]")
    return ds.select_columns(["chosen", "rejected"])


def preference_prompts(cfg, split="train", n=None):
    """Just the user turn of each preference pair: prompts for on-policy RL."""
    ds = load_dataset(cfg.prefs, split=f"{split}[:{n or cfg.n_rl_prompts}]")
    return ds.map(lambda r: {"prompt": r["chosen"][:-1]}, remove_columns=ds.column_names)


# ----- training ------------------------------------------------------------------------------

def output_path(cfg, name):
    return os.path.join(cfg.output_dir, name)


def common_training_args(cfg, name, **overrides) -> dict:
    """Arguments shared by every TRL config (SFT / DPO / Reward / GRPO / RLOO)."""
    args = dict(
        output_dir=output_path(cfg, name), max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        logging_steps=max(1, cfg.max_steps // 20), save_strategy="no", report_to="none",
        seed=cfg.seed, bf16=torch.cuda.is_available(), use_cpu=not torch.cuda.is_available(),
    )
    args.update(overrides)
    return args


def run_sft(name, cfg, train_ds, learning_rate, model=None, peft_config=None, **sft_overrides):
    """Supervised fine-tuning with TRL. Returns (trainer, tokenizer, tracker).

    sft_overrides go into SFTConfig (e.g. gradient_checkpointing=False)."""
    from trl import SFTConfig, SFTTrainer

    tok = load_tokenizer(cfg.model_id)
    model = model if model is not None else load_model(cfg.model_id)
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=train_ds, peft_config=peft_config,
        args=SFTConfig(**common_training_args(cfg, name, learning_rate=learning_rate,
                                              max_length=cfg.max_length, **sft_overrides)),
    )
    with Tracker() as tr:
        trainer.train()
    return trainer, tok, tr


def last_log(trainer, key):
    """Most recent value of a logged metric (e.g. GRPO's frac_reward_zero_std)."""
    for entry in reversed(trainer.state.log_history):
        if key in entry:
            return entry[key]
    return None


# ----- results -------------------------------------------------------------------------------

def finish(name, title, cfg, args, model, tok, tracker, save=True, **extra):
    """Save the checkpoint, run the evaluation suite and write results/<name>.json."""
    from .eval import evaluate_all

    trainable, total = count_params(model)
    if save:
        model.save_pretrained(output_path(cfg, name))
        tok.save_pretrained(output_path(cfg, name))
    record = {
        "technique": name, "title": title, "model_id": cfg.model_id, "device": device(),
        "max_steps": cfg.max_steps, "train_seconds": round(tracker.seconds, 1),
        "peak_mem_gb": round(tracker.peak_gb, 3),
        "trainable_params": int(trainable), "total_params": int(total), **extra,
        "config": asdict(cfg),
    }
    if not args.no_eval:
        model.eval()
        record["eval"] = evaluate_all(model, tok, cfg)
    os.makedirs(cfg.results_dir, exist_ok=True)
    path = os.path.join(cfg.results_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2, default=str)
    print(f"\n{title}: trainable {trainable:,}/{total:,} ({100 * trainable / total:.2f}%), "
          f"{tracker.seconds:.0f}s, peak {tracker.peak_gb:.2f} GB, eval {record.get('eval')}\n-> {path}")
    return record
