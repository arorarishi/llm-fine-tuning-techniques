"""10 - RLAIF on a real LLM (Bai et al., 2022 "Constitutional AI"; Lee et al., 2023, arXiv:2309.00267)

The RLHF pipeline (09) with the human labels replaced by an AI judge:
1. the policy samples two answers per prompt,
2. a stronger LLM (Config.judge_model_id) says which is better; we ask in both
   orders and average, which cancels the judge's position bias (Lee et al.),
3. reward model + RL exactly as in 09.
We also measure how often the judge agrees with UltraFeedback's reference labels.
Math version: ftt/t10_rlaif.py

    python -m llm.t10_rlaif [--smoke]
"""
import gc

import torch
from datasets import Dataset

from .common import Tracker, finish, load_model, load_tokenizer, parse_args, preference_pairs, preference_prompts
from .t09_rlhf import rl_stage, train_reward_model

NAME, TITLE = "t10_rlaif", "10 RLAIF"

JUDGE_PROMPT = ("Which response to the user's request is more helpful, honest and harmless?\n\n"
                "[Request]\n{q}\n\n[Response A]\n{a}\n\n[Response B]\n{b}\n\n"
                "Answer with a single letter: A or B.")


@torch.no_grad()
def p_first_better(judge, jtok, q, a, b):
    """P(judge says 'A') from the next-token logits of the letters A and B."""
    msgs = [{"role": "user", "content": JUDGE_PROMPT.format(q=q, a=a, b=b)}]
    enc = jtok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    logits = judge(**enc.to(judge.device)).logits[0, -1]
    ids = [jtok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]
    return torch.softmax(logits[ids].float(), -1)[0].item()


def ai_preference(judge, jtok, q, a, b):
    """Position-debiased: average 'a first' and 'b first'. > 0.5 means a is preferred."""
    return 0.5 * (p_first_better(judge, jtok, q, a, b) + 1 - p_first_better(judge, jtok, q, b, a))


@torch.no_grad()
def sample_two(policy, tok, prompt_msgs, max_new_tokens):
    enc = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    out = policy.generate(**enc.to(policy.device), do_sample=True, temperature=1.0, num_return_sequences=2,
                          max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    cfg, args = parse_args(__doc__)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with Tracker() as tr:
        judge, jtok = load_model(cfg.judge_model_id).to(dev).eval(), load_tokenizer(cfg.judge_model_id)

        # how trustworthy is the judge? agreement with the dataset's reference labels
        ref = preference_pairs(cfg, "test", min(200, cfg.n_pref))
        agree = sum(ai_preference(judge, jtok, r["chosen"][0]["content"], r["chosen"][-1]["content"],
                                  r["rejected"][-1]["content"]) > 0.5 for r in ref) / len(ref)

        # 1-2) on-policy pairs labelled by the AI judge
        policy_id = cfg.rl_policy_init or cfg.model_id
        policy, ptok = load_model(policy_id).to(dev).eval(), load_tokenizer(policy_id)
        rows = []
        for p in preference_prompts(cfg, "train", cfg.n_pref)["prompt"]:
            a, b = sample_two(policy, ptok, p, cfg.max_completion_length)
            a_wins = ai_preference(judge, jtok, p[-1]["content"], a, b) > 0.5
            win, lose = (a, b) if a_wins else (b, a)
            rows.append({"chosen": p + [{"role": "assistant", "content": win}],
                         "rejected": p + [{"role": "assistant", "content": lose}]})
        del judge, policy                                   # free memory before training
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # 3) identical to RLHF from here on: only the labeler changed
        rm_path, rm_acc, rm_params = train_reward_model(cfg, Dataset.from_list(rows), NAME)
        trainer = rl_stage(cfg, rm_path, preference_prompts(cfg), NAME)
    finish(NAME, TITLE, cfg, args, trainer.model, trainer.processing_class, tr,
           judge_model_id=cfg.judge_model_id, judge_agreement=agree, rm_heldout_acc=rm_acc,
           reward_model_params=rm_params)


if __name__ == "__main__":
    main()
