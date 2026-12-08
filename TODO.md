# TODO

Everything below is a placeholder or a gap in the current version. Placeholders in
code are tagged `TODO(<tag>)`; `grep -rn "TODO(" llm/` lists them.

## 1. Run the LLM experiments (needs a GPU)

Nothing in `llm/` has been run at full size yet; it was only smoke-tested on CPU
with a 2M-parameter test model (`--smoke`). To fill in the results:

- [ ] Pick hardware and record it here: GPU model, VRAM, and how long the full set took. **(unknown)**
- [ ] `python -m llm.eval --base` (base-model reference numbers)
- [ ] Run all 15: `for t in t01_lora t02_qlora ... t15_federated; do python -m llm.$t; done` (full list in the README)
- [ ] `python -m llm.t14_multitask --sequential` (forgetting baseline for 14)
- [ ] `python -m llm.plot_radar` → commit `docs/llm_radar*.png`, `docs/llm_results.md`, `results/llm/*.json`
- [ ] Write the "what the results show" paragraph in README.md (like the toy one in `ftt/README.md`)
- [ ] Delete the **"Preview with dummy values"** section of README.md, `results/llm_dummy/`, `docs/llm_radar_dummy*.png` and `docs/llm_results_dummy.md` (they hold made-up numbers)

## 2. Placeholders to confirm (`llm/config.py`)

| Tag | Current value | Question |
|---|---|---|
| `TODO(model)` | `Qwen/Qwen2.5-0.5B` | Keep, or use SmolLM2-135M (faster, but no biases so BitFit can't run) / Qwen2.5-1.5B (stronger)? |
| `TODO(judge)` | `Qwen/Qwen2.5-1.5B-Instruct` | RLAIF judge. A bigger judge gives better labels but needs more memory. |
| `TODO(eval-rm)` | `OpenAssistant/reward-model-deberta-v3-large-v2` | Reward model used only for the "preference reward" axis. A newer one may be better. |
| `TODO(rl-init)` | `None` (= base model) | Start RL (09, 10, 12, 13) from the base or from an SFT checkpoint (InstructGPT style)? |
| `TODO(sizes)` | 2000 examples, 500 steps, 1024-token preference limit | Fit to your GPU budget. |
| datasets | GSM8K, Alpaca-cleaned, UltraFeedback, SST-2, ARC-Easy | Swap any of them in `Config`. |

- [ ] Learning rates in each `llm/tNN_*.py` are common defaults, not tuned for this model.

## 3. Known gaps

- [ ] **QLoRA (02) was not run at all**: this machine has no GPU. Needs CUDA + `pip install bitsandbytes`.
- [ ] **PPO**: TRL 1.19 removed `PPOTrainer`, so RLHF/RLAIF use RLOO for the RL stage. Optionally port `ftt/common/rl.py:ppo_train` to the LLM to show PPO itself.
- [ ] **RLAIF judge agreement** is measured against UltraFeedback's labels, which come from GPT-4 ratings, not humans.
- [ ] **Peak memory on CPU** is the process's peak RSS (includes Python, datasets, eval models); it's only comparable to GPU numbers from other GPU runs.
- [ ] **Adapter Tuning (04)** saves `adapters.pt` (a state dict), not a PEFT folder; reloading needs `add_adapters()` first.
- [ ] **CI** runs only the `ftt/` tests. Add an `llm/` smoke job? It downloads ~50 MB of test models and datasets.
- [ ] **Toy numbers drift with the PyTorch version**: `ftt/README.md` now shows results from torch 2.15. Pin torch for exact reproducibility?
