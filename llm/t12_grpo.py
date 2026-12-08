"""12 - GRPO on a real LLM (Shao et al., 2024, "DeepSeekMath", arXiv:2402.03300)

For each GSM8K question sample a group of G answers, score them, and use the
group-normalized reward (r - mean) / std as the advantage: no critic network.
The reward here is *shaped* (partial credit for a well-formatted wrong answer);
13 RLVR uses the same optimizer with a strict binary verifier instead.
Math version: ftt/t12_grpo.py

    python -m llm.t12_grpo [--smoke]
"""
from trl import GRPOConfig, GRPOTrainer

from .common import (Tracker, common_training_args, extract_answer, finish, gsm8k_prompts, last_log,
                     load_tokenizer, parse_args)

NAME, TITLE = "t12_grpo", "12 GRPO"


def shaped_reward(completions, answer, **_):
    """1.0 correct, 0.2 for a '#### <number>' answer that is wrong, 0 otherwise."""
    out = []
    for c, a in zip(completions, answer):
        text = c[0]["content"]                  # conversational completion: [{"role": "assistant", ...}]
        pred = extract_answer(text)
        out.append(1.0 if pred == a else 0.2 if "####" in text and pred is not None else 0.0)
    return out


def grpo(cfg, name, reward_fn):
    policy_id = cfg.rl_policy_init or cfg.model_id
    return GRPOTrainer(
        model=policy_id,
        reward_funcs=reward_fn,
        processing_class=load_tokenizer(policy_id),
        train_dataset=gsm8k_prompts(cfg, "train"),
        args=GRPOConfig(**common_training_args(cfg, name, learning_rate=1e-6),
                        num_generations=cfg.num_generations,   # group size G
                        max_completion_length=cfg.max_completion_length,
                        beta=0.04,                             # k3 KL penalty to the reference (paper value)
                        temperature=1.0),
    )


def main():
    cfg, args = parse_args(__doc__)
    trainer = grpo(cfg, NAME, shaped_reward)
    with Tracker() as tr:
        trainer.train()
    # share of groups where every answer got the same reward (zero advantage = no signal)
    finish(NAME, TITLE, cfg, args, trainer.model, trainer.processing_class, tr,
           final_frac_zero_std=last_log(trainer, "frac_reward_zero_std"))


if __name__ == "__main__":
    main()
