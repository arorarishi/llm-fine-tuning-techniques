"""11 - DPO on a real LLM (Rafailov et al., 2023, arXiv:2305.18290)

Train directly on (chosen, rejected) pairs with
  L = -log sigmoid( beta * [ (log pi(y_w) - log pi_ref(y_w)) - (log pi(y_l) - log pi_ref(y_l)) ] )
No reward model, no sampling during training. TRL keeps a frozen copy of the
starting model as pi_ref.  Math version: ftt/t11_dpo.py

    python -m llm.t11_dpo [--smoke]
"""
from trl import DPOConfig, DPOTrainer

from .common import Tracker, common_training_args, finish, load_tokenizer, parse_args, preference_pairs

NAME, TITLE = "t11_dpo", "11 DPO"


def main():
    cfg, args = parse_args(__doc__)
    tok = load_tokenizer(cfg.model_id)
    trainer = DPOTrainer(
        model=cfg.model_id,                    # ref model = frozen copy of this, created by TRL
        processing_class=tok,
        train_dataset=preference_pairs(cfg, "train"),
        args=DPOConfig(**common_training_args(cfg, NAME, learning_rate=5e-7, max_length=cfg.pref_max_length),
                       beta=0.1),              # strength of the implicit KL constraint
    )
    with Tracker() as tr:
        trainer.train()
    # held-out: how often the implicit reward beta*log(pi/pi_ref) ranks chosen above rejected
    held_out = trainer.evaluate(preference_pairs(cfg, "test", min(200, cfg.n_pref)))
    finish(NAME, TITLE, cfg, args, trainer.model, tok, tr,
           heldout_pref_acc=held_out.get("eval_rewards/accuracies"))


if __name__ == "__main__":
    main()
