"""The shared evaluation suite: the same three tests for every fine-tuned model.

* gsm8k_acc    - exact-match accuracy on GSM8K test questions (the target skill)
* arc_easy_acc - multiple-choice accuracy on ARC-Easy (general knowledge: did
                 fine-tuning damage what the model already knew?)
* reward       - mean score an off-the-shelf reward model gives the model's answers
                 to UltraFeedback prompts (helpfulness, what alignment methods target)

Together with trainable-parameter share, peak memory and training time these
become the axes of the spider chart (llm/plot_radar.py).

    python -m llm.eval --base           # score the untouched base model -> results/llm/base.json
    python -m llm.eval --base --smoke
"""
import json
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import (extract_answer, gsm8k_prompts, load_model, load_tokenizer, parse_args,
                     preference_prompts)
from datasets import load_dataset


def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def generate(model, tok, conversations, max_new_tokens, batch_size):
    """Greedy chat completions for a list of conversations (lists of {role, content})."""
    tok.padding_side = "left"           # decoder-only: pad on the left so generation continues the text
    outs = []
    for i in range(0, len(conversations), batch_size):
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                 for c in conversations[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(_device(model))
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        # keep only the new tokens (prompt-learning PEFT models already strip their virtual tokens)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    return outs


def gsm8k_accuracy(model, tok, cfg):
    ds = gsm8k_prompts(cfg, "test", cfg.n_eval_gsm8k)
    preds = generate(model, tok, ds["prompt"], cfg.eval_max_new_tokens, cfg.eval_batch_size)
    return sum(extract_answer(p) == a for p, a in zip(preds, ds["answer"])) / len(ds)


@torch.no_grad()
def arc_accuracy(model, tok, cfg):
    """Zero-shot: pick the answer letter with the highest next-token logit (no generation)."""
    ds = load_dataset(*cfg.arc, split=f"test[:{cfg.n_eval_arc}]")
    tok.padding_side = "left"
    correct = 0
    for r in ds:
        labels = r["choices"]["label"]           # usually A-D, sometimes 1-4
        options = "\n".join(f"{l}. {t}" for l, t in zip(labels, r["choices"]["text"]))
        text = f"Question: {r['question']}\n{options}\nAnswer:"
        enc = tok(text, return_tensors="pt").to(_device(model))
        logits = model(**enc).logits[0, -1]       # distribution over the next token
        ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in labels]
        correct += labels[int(torch.argmax(logits[ids]))] == r["answerKey"]
    tok.padding_side = "right"
    return correct / len(ds)


@torch.no_grad()
def reward_score(model, tok, cfg):
    ds = preference_prompts(cfg, "test", cfg.n_eval_reward)
    answers = generate(model, tok, ds["prompt"], cfg.eval_max_new_tokens, cfg.eval_batch_size)
    rm_tok = AutoTokenizer.from_pretrained(cfg.eval_reward_model_id)
    rm = AutoModelForSequenceClassification.from_pretrained(cfg.eval_reward_model_id).to(_device(model)).eval()
    if rm_tok.pad_token is None:
        rm_tok.pad_token = rm_tok.eos_token
    rm.config.pad_token_id = rm_tok.pad_token_id
    scores = []
    for i in range(0, len(ds), cfg.eval_batch_size):
        qs = [p[-1]["content"] for p in ds["prompt"][i:i + cfg.eval_batch_size]]
        enc = rm_tok(qs, answers[i:i + cfg.eval_batch_size], return_tensors="pt", padding=True,
                     truncation=True, max_length=512).to(_device(model))
        scores += rm(**enc).logits[:, 0].float().tolist()
    del rm
    return sum(scores) / len(scores)


def evaluate_all(model, tok, cfg) -> dict:
    out = {"gsm8k_acc": gsm8k_accuracy(model, tok, cfg),
           "arc_easy_acc": arc_accuracy(model, tok, cfg),
           "reward": reward_score(model, tok, cfg)}
    print("eval:", {k: round(v, 4) for k, v in out.items()})
    return out


def main():
    cfg, args = parse_args(__doc__, lambda p: p.add_argument("--base", action="store_true", required=True,
                                                             help="evaluate the untouched base model"))
    tok = load_tokenizer(cfg.model_id)
    model = load_model(cfg.model_id).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    record = {"technique": "base", "title": "Base model (no fine-tuning)", "model_id": cfg.model_id,
              "eval": evaluate_all(model, tok, cfg)}
    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, "base.json"), "w") as f:
        json.dump(record, f, indent=2)


if __name__ == "__main__":
    main()
