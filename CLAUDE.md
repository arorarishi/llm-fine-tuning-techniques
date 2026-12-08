# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

15 LLM fine-tuning techniques (LoRA, QLoRA, prefix/prompt/P-tuning, adapters, BitFit, instruction tuning, RLHF, RLAIF, DPO, GRPO, RLVR, multi-task, federated), in two parts:

- **`llm/`** (the main part, what README.md is about): each technique applied to a real small Hugging Face LLM (default `Qwen/Qwen2.5-0.5B`) with HF datasets, using transformers/peft/TRL. Full runs need a GPU and have **not been done yet**; only `--smoke` runs on CPU. Open items and placeholders live in `TODO.md`.
- **`ftt/`**: the same 15 written from scratch in plain PyTorch on a tiny toy GPT, with 59 tests. CPU only, `torch` is the only dependency. Detailed docs in `ftt/README.md`.

## Commands

```bash
# environment (Python 3.11; system python here is 3.8, too old)
uv venv --python 3.11 .venv && . .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install pytest -r requirements-llm.txt

# ftt/ tests (~3 min)
pytest
pytest tests/test_peft.py::TestLoRA
python -m ftt.t11_dpo                                  # one toy demo
python examples/run_all.py --json results/ftt.json     # all toy demos + raw numbers
python examples/plot_ftt_radar.py                      # toy spider charts -> docs/ftt_radar_*.png

# llm/
python -m llm.t01_lora --smoke     # CPU plumbing check: tiny test model, 2 steps, writes results/llm_smoke/
python -m llm.t01_lora             # real run (GPU), writes outputs/t01_lora/ and results/llm/t01_lora.json
python -m llm.eval --base          # base-model scores -> results/llm/base.json
python -m llm.plot_radar [--smoke] # spider charts -> docs/llm_radar*.png + docs/llm_results.md
python -m llm.make_dummy_results && python -m llm.plot_radar --dummy   # MADE-UP preview numbers, labelled DUMMY
```

After changing anything in `llm/`, smoke-test the affected scripts (`--smoke`), since CI only runs the `ftt/` tests. Set `HF_HUB_DISABLE_PROGRESS_BARS=1 TRL_EXPERIMENTAL_SILENCE=1 TQDM_DISABLE=1` to keep logs readable.

## Architecture: llm/

- `config.py`: one `Config` dataclass holds every model id, dataset id, size and eval setting; values tagged `TODO(...)` are placeholders. `SMOKE` swaps in `trl-internal-testing/tiny-Qwen2*` models and 2 steps.
- `common.py`: `parse_args` (shared flags), dataset loaders that emit TRL formats (SFT = conversational prompt/completion, so loss is on the completion only; RL = prompt + `answer`; preferences = chosen/rejected), `common_training_args` (shared by all TRL configs), `run_sft`, `Tracker` (time + peak memory), and `finish`, which saves the model, runs `eval.evaluate_all` and writes `results/llm/<name>.json`. That JSON schema (`eval`, `trainable_params`, `total_params`, `peak_mem_gb`, `train_seconds`) is what `plot_radar.py` reads.
- `eval.py`: GSM8K exact match, ARC-Easy letter logits, and the mean score from an eval reward model. These are the same for every technique, so the radar axes are comparable.
- Reuse between scripts: 10 RLAIF calls `t09_rlhf.train_reward_model`/`rl_stage`; 13 RLVR calls `t12_grpo.grpo`; 14 and 15 import `mixing_weights`/`fedavg` from the `ftt/` versions.
- TRL-version pitfalls already hit (TRL is pinned to 1.19.0 for this reason): `PPOTrainer` no longer exists (RLHF uses `RLOOTrainer`); `RewardTrainer` *drops* pairs longer than `max_length` (hence `pref_max_length`); gradient checkpointing breaks prefix tuning (disabled in t03).

## Architecture: ftt/

- `common/model.py`: `TinyLM` (2-layer, 64-dim GPT) with hooks so no technique monkey-patches it: `prefix_kv`, `inputs_embeds`, and `block.adapter_attn`/`adapter_mlp` identity slots.
- `common/data.py`: tasks `[TASK, x1..x5, SEP, y1..y5]` (copy/sort/reverse/inc), labels `-100` except answers.
- `common/train.py`: `train`/`evaluate` take a `forward(input_ids) -> logits` callable plus a param list. `pretrained_base(seed)` deep-copies an `lru_cache`d base pre-trained on copy + sort only (inside `fork_rng`).
- `common/rl.py`: sampling, `true_quality`, noisy Bradley–Terry labels, `RewardModel`, `ppo_train`, `policy_quality`.
- `tNN_*.py`: each has `demo()` returning a dict consumed by `examples/run_all.py` (`ROWS`), so change both together. Cross-file reuse: QLoRA and Federated use `t01.apply_lora`; P-Tuning extends `t08.SoftPromptModel`; RLAIF uses `t09.run_pipeline`; DPO uses `t09.human_labeler`; RLVR uses `t12.grpo_train`.
- Tests (`tests/`): `conftest.py` seeds `torch.manual_seed(0)` per test and caps threads at 4. Property tests + end-to-end threshold tests. If one fails, report it; don't loosen thresholds.

## Charts

`viz/radar.py` draws small-multiple spider charts (one technique per panel in blue over a gray dashed median, all axes 0–1 with outer = better) in light and dark PNGs. Keep one colored series per panel: overlapping many colored polygons isn't readable.
