"""13 - RLVR on a real LLM (Lambert et al., 2024, "Tulu 3", arXiv:2411.15124; DeepSeek-R1)

Reinforcement learning with a *verifiable* reward: a program checks the final
GSM8K answer and returns 1 or 0. No reward model to hack, no partial credit.
Plugged into the same GRPO optimizer as 12, so the only difference between the
two runs is the reward source.  Math version: ftt/t13_rlvr.py

If the start model almost never gets an answer right, every group scores 0 and
nothing is learned; set Config.rl_policy_init to an SFT checkpoint (e.g. 01's
LoRA merged) to warm-start, as the toy version does.

    python -m llm.t13_rlvr [--smoke]
"""
from .common import Tracker, extract_answer, finish, last_log, parse_args
from .t12_grpo import grpo

NAME, TITLE = "t13_rlvr", "13 RLVR"


def verifier(completions, answer, **_):
    """Binary: the final number must exactly equal the reference answer."""
    return [float(extract_answer(c[0]["content"]) == a) for c, a in zip(completions, answer)]


def main():
    cfg, args = parse_args(__doc__)
    trainer = grpo(cfg, NAME, verifier)
    with Tracker() as tr:
        trainer.train()
    finish(NAME, TITLE, cfg, args, trainer.model, trainer.processing_class, tr,
           final_frac_zero_std=last_log(trainer, "frac_reward_zero_std"))


if __name__ == "__main__":
    main()
