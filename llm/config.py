"""Every model, dataset and size choice for the llm/ scripts, in one place.

Values tagged ``TODO(...)`` are placeholders chosen as sensible defaults; confirm or
replace them before a real run (they are all listed in TODO.md). Any field can
also be changed from the command line of any script, e.g.

    python -m llm.t01_lora --model HuggingFaceTB/SmolLM2-135M --max_steps 200

``--smoke`` swaps in SMOKE below: a 2M-parameter test model and two training
steps, so you can check that a script runs end to end on a CPU in seconds.
Smoke numbers are meaningless; they only prove the plumbing works.
"""
from dataclasses import dataclass, replace


@dataclass
class Config:
    # ---- models -------------------------------------------------------------
    # The base LLM every technique starts from. Small + has bias terms (BitFit
    # needs them) + a chat template. Alternatives: "HuggingFaceTB/SmolLM2-135M"
    # (faster, but no biases), "Qwen/Qwen2.5-1.5B" (stronger, needs more memory).
    model_id: str = "Qwen/Qwen2.5-0.5B"                                    # TODO(model)
    # RLAIF (10): the "AI feedback" judge. Should be stronger than the policy.
    judge_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"                     # TODO(judge)
    # Evaluation only: an off-the-shelf reward model that scores chat responses,
    # used for the "preference reward" axis of the spider chart.
    eval_reward_model_id: str = "OpenAssistant/reward-model-deberta-v3-large-v2"  # TODO(eval-rm)
    # RL techniques (09, 10, 12, 13) start from this checkpoint. None = model_id.
    # InstructGPT-style would be the output of 05 (e.g. "outputs/t05_instruction_tuning").
    rl_policy_init: str | None = None                                      # TODO(rl-init)

    # ---- datasets (Hugging Face Hub ids) --------------------------------------
    gsm8k: tuple = ("openai/gsm8k", "main")          # target task: grade-school math
    alpaca: str = "yahma/alpaca-cleaned"             # general instruction following
    prefs: str = "trl-lib/ultrafeedback_binarized"   # (chosen, rejected) chat pairs
    sst2: str = "stanfordnlp/sst2"                   # sentiment: extra task for 14 / 15
    arc: tuple = ("allenai/ai2_arc", "ARC-Easy")     # eval only: knowledge retention

    # ---- sizes ----------------------------------------------------------------
    n_train: int = 2000          # SFT examples per run                       TODO(sizes)
    n_pref: int = 2000           # preference pairs (RLHF RM, RLAIF, DPO)
    n_rl_prompts: int = 1000     # prompts for RL (RLHF, RLAIF, GRPO, RLVR)
    max_steps: int = 500         # optimizer steps per run                    TODO(sizes)
    batch_size: int = 8
    grad_accum: int = 2
    max_length: int = 512        # tokens per SFT example (longer ones are truncated)
    # preference pairs: TRL's RewardTrainer *drops* pairs longer than this, and
    # UltraFeedback answers are long, so it gets its own, larger limit
    pref_max_length: int = 1024                                           # TODO(sizes)
    num_generations: int = 8     # samples per prompt for GRPO / RLVR / RLOO
    max_completion_length: int = 256
    fed_rounds: int = 5          # Federated (15): communication rounds
    fed_local_steps: int = 100   # Federated (15): local steps per client per round

    # ---- evaluation -----------------------------------------------------------
    n_eval_gsm8k: int = 200      # GSM8K test questions (exact-match accuracy)
    n_eval_arc: int = 200        # ARC-Easy questions (did general knowledge survive?)
    n_eval_reward: int = 100     # UltraFeedback test prompts scored by eval_reward_model_id
    eval_max_new_tokens: int = 256
    eval_batch_size: int = 16

    # ---- io -------------------------------------------------------------------
    output_dir: str = "outputs"          # checkpoints (git-ignored)
    results_dir: str = "results/llm"     # one JSON per technique, read by plot_radar.py
    seed: int = 0


DEFAULT = Config()

# Plumbing check only: tiny random-weight models from TRL's test suite.
SMOKE = replace(
    DEFAULT,
    model_id="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    judge_model_id="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    eval_reward_model_id="trl-internal-testing/tiny-Qwen2ForSequenceClassification-2.5",
    n_train=16, n_pref=16, n_rl_prompts=8, max_steps=2, batch_size=4, grad_accum=1,
    max_length=128, num_generations=4, max_completion_length=16, fed_rounds=2, fed_local_steps=1,
    n_eval_gsm8k=4, n_eval_arc=4, n_eval_reward=4, eval_max_new_tokens=16, eval_batch_size=4,
    output_dir="outputs/smoke", results_dir="results/llm_smoke",
)
