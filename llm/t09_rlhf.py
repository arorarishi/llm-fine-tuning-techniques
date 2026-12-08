"""09 - RLHF on a real LLM (Christiano et al., 2017; Ouyang et al., 2022 "InstructGPT", arXiv:2203.02155)

Two stages on human preference data (UltraFeedback chosen/rejected pairs):
1. Reward model: the base LLM with a scalar head, trained with the Bradley-Terry
   loss -log sigmoid(r_chosen - r_rejected).
2. RL: optimize the policy against that reward model with a KL penalty to the
   starting policy.

TRL removed its PPOTrainer, so stage 2 uses RLOO (REINFORCE Leave-One-Out,
Ahmadian et al., 2024, arXiv:2402.14740): same objective, but each sample's
baseline is the mean reward of the *other* samples for that prompt instead of a
learned critic. PPO itself is written out in ftt/common/rl.py (ppo_train).
Math version: ftt/t09_rlhf.py

    python -m llm.t09_rlhf [--smoke]
"""
from trl import RewardConfig, RewardTrainer, RLOOConfig, RLOOTrainer

from .common import (Tracker, common_training_args, finish, load_tokenizer, output_path, parse_args,
                     preference_pairs, preference_prompts)

NAME, TITLE = "t09_rlhf", "09 RLHF"


def train_reward_model(cfg, pairs, name):
    """Stage 1. Returns (saved path, held-out preference accuracy, #params)."""
    tok = load_tokenizer(cfg.model_id)
    n_train = int(0.9 * len(pairs))                       # hold out 10% to check the RM generalizes
    trainer = RewardTrainer(
        model=cfg.model_id,                                # InstructGPT: RM initialized from the LM itself
        processing_class=tok,
        train_dataset=pairs.select(range(n_train)),
        args=RewardConfig(**common_training_args(cfg, f"{name}/reward_model", learning_rate=1e-5,
                                                 max_length=cfg.pref_max_length)),
    )
    trainer.train()
    held_out = trainer.evaluate(pairs.select(range(n_train, len(pairs))))
    acc = next((v for k, v in held_out.items() if k.endswith("accuracy")), None)
    path = output_path(cfg, f"{name}/reward_model")
    trainer.save_model(path)                               # RLOO loads the RM + its tokenizer from here
    return path, acc, sum(p.numel() for p in trainer.model.parameters())


def rl_stage(cfg, reward_model_path, prompts, name):
    """Stage 2: on-policy RL against the frozen reward model, KL-anchored to the start policy."""
    policy_id = cfg.rl_policy_init or cfg.model_id
    trainer = RLOOTrainer(
        model=policy_id,
        reward_funcs=reward_model_path,                    # frozen during RL: the policy can over-optimize it
        processing_class=load_tokenizer(policy_id),
        train_dataset=prompts,
        args=RLOOConfig(**common_training_args(cfg, f"{name}/policy", learning_rate=1e-6),
                        num_generations=cfg.num_generations,      # k samples per prompt -> leave-one-out baseline
                        max_completion_length=cfg.max_completion_length,
                        beta=0.05,                                # KL penalty weight
                        temperature=1.0),
    )
    trainer.train()
    return trainer


def main():
    cfg, args = parse_args(__doc__)
    with Tracker() as tr:
        rm_path, rm_acc, rm_params = train_reward_model(cfg, preference_pairs(cfg), NAME)
        trainer = rl_stage(cfg, rm_path, preference_prompts(cfg), NAME)
    finish(NAME, TITLE, cfg, args, trainer.model, trainer.processing_class, tr,
           rm_heldout_acc=rm_acc, reward_model_params=rm_params)


if __name__ == "__main__":
    main()
