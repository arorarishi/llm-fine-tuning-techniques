# The mathematical versions: 15 techniques from scratch on a toy model

Part 1 of the repo ([back to the main README](../README.md), which applies the same 15 to a real LLM). Every technique written **from scratch in plain PyTorch**, one readable file each, with **validation tests** that check both the math and that the technique actually works.

The whole suite runs on a laptop CPU in about 2–3 minutes. No GPU, no downloads, no Hugging Face dependency.

| # | Technique | File | Paper |
|---|---|---|---|
| 01 | LoRA | [`ftt/t01_lora.py`](t01_lora.py) | Hu et al., 2021 |
| 02 | QLoRA | [`ftt/t02_qlora.py`](t02_qlora.py) | Dettmers et al., 2023 |
| 03 | Prefix Tuning | [`ftt/t03_prefix_tuning.py`](t03_prefix_tuning.py) | Li & Liang, 2021 |
| 04 | Adapter Tuning | [`ftt/t04_adapter_tuning.py`](t04_adapter_tuning.py) | Houlsby et al., 2019 |
| 05 | Instruction Tuning | [`ftt/t05_instruction_tuning.py`](t05_instruction_tuning.py) | Wei et al., 2021 (FLAN) |
| 06 | P-Tuning | [`ftt/t06_p_tuning.py`](t06_p_tuning.py) | Liu et al., 2021 |
| 07 | BitFit | [`ftt/t07_bitfit.py`](t07_bitfit.py) | Ben Zaken et al., 2021 |
| 08 | Soft Prompts (Prompt Tuning) | [`ftt/t08_prompt_tuning.py`](t08_prompt_tuning.py) | Lester et al., 2021 |
| 09 | RLHF | [`ftt/t09_rlhf.py`](t09_rlhf.py) | Ouyang et al., 2022 (InstructGPT) |
| 10 | RLAIF | [`ftt/t10_rlaif.py`](t10_rlaif.py) | Bai et al., 2022; Lee et al., 2023 |
| 11 | DPO | [`ftt/t11_dpo.py`](t11_dpo.py) | Rafailov et al., 2023 |
| 12 | GRPO | [`ftt/t12_grpo.py`](t12_grpo.py) | Shao et al., 2024 (DeepSeekMath) |
| 13 | RLVR | [`ftt/t13_rlvr.py`](t13_rlvr.py) | Lambert et al., 2024 (Tülu 3) |
| 14 | Multi-Task Tuning | [`ftt/t14_multitask.py`](t14_multitask.py) | Liu et al., 2019; Raffel et al., 2020 |
| 15 | Federated Tuning | [`ftt/t15_federated.py`](t15_federated.py) | McMahan et al., 2017; Zhang et al., 2023 (FedIT) |

## Quick start

```bash
pip install torch pytest            # CPU build is enough
pytest                              # 59 validation tests, ~2-3 min
python examples/run_all.py          # results table for all 15
python -m ftt.t11_dpo               # run any single technique
python examples/run_all.py --json results/ftt.json && python examples/plot_ftt_radar.py   # spider charts
```

## Results

From `python examples/run_all.py` (seed 0, CPU, torch 2.15). The base model is a 108K-parameter GPT pre-trained on *copy* and *sort*; every technique is asked to teach it something new.

| Technique | Trainable params | Metric | Before → After | Time |
|---|---|---|---|---|
| 01 LoRA | 9,216 (8.5%) | reverse accuracy | 23% → 100% | 4s |
| 02 QLoRA | 9,216 (8.5%), base in 4-bit | reverse accuracy | 23% → 100% | 4s |
| 03 Prefix Tuning | 41,856 (38.6%) | reverse accuracy | 24% → 65% | 3s |
| 04 Adapter Tuning | 8,512 (7.9%) | reverse accuracy | 23% → 100% | 3s |
| 05 Instruction Tuning | all | accuracy on 4 instructions | copy 100% / reverse 100% / sort 95% / inc 100% | 6s |
| 06 P-Tuning | 79,488 (73.4%) | reverse accuracy | 11% → 48% | 5s |
| 07 BitFit | 1,504 (1.4%) | reverse accuracy | 23% → 72% | 3s |
| 08 Soft Prompts | 512 (0.5%) | reverse accuracy | 10% → 50% | 4s |
| 09 RLHF | all + reward model | true response quality | 0.23 → 0.36 (RM held-out acc 73%) | 34s |
| 10 RLAIF | all + reward model | true response quality | 0.23 → 0.30 (judge agrees w/ humans 93%) | 36s |
| 11 DPO | all, no reward model | true response quality | 0.23 → 0.79 (held-out pref acc 87%) | 20s |
| 12 GRPO | all, no critic | true response quality | 0.23 → 0.77 | 7s |
| 13 RLVR | all (GRPO + verifier) | exact-match pass@1 | 57% → 98% | 7s |
| 14 Multi-Task | all | reverse / inc accuracy | joint 100% / 100% vs sequential 3% / 100% | 16s |
| 15 Federated | LoRA per client | reverse / inc accuracy | 23%/1% → 100%/58% | 14s |

Exact numbers vary slightly with the PyTorch version (an earlier run on an older torch gave Prefix Tuning 87%, GRPO 0.88); the tests check thresholds, not exact values. Times vary with machine load.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/ftt_radar_peft-dark.png">
  <img alt="Spider charts for the seven parameter-efficient methods" src="../docs/ftt_radar_peft.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/ftt_radar_alignment-dark.png">
  <img alt="Spider charts for the five alignment and RL methods" src="../docs/ftt_radar_alignment.png">
</picture>

Axes (0-1, outer = better): final accuracy or quality, *headroom closed* = (after - before) / (1 - before), parameter efficiency (1 - trainable share) or exact-match rate, and speed relative to the fastest method in the family. Instruction, Multi-Task and Federated measure different things (several tasks), so they are in the table only. RLVR starts from a briefly SFT-ed model (a binary reward needs some correct answers to learn from), so its panel is not a like-for-like race with the others.

What the numbers show:

- **LoRA, QLoRA and adapters** match full fine-tuning on this task while training under 9% of the weights. QLoRA does it with the frozen base stored in 4 bits.
- **Prompt-only methods** (soft prompts, P-Tuning) are the weakest here. That matches Lester et al.: prompt tuning only catches up with full fine-tuning at billions of parameters. On a tiny model it under-performs.
- **RLHF's proxy reward climbs much faster than true quality.** That is reward over-optimization, which is why the KL penalty exists.
- **DPO and GRPO beat PPO-based RLHF here**, because they don't depend on an imperfect learned reward model.
- **RLVR** stops learning once the model solves everything: when every answer in a group is correct, every advantage is zero and there's no learning signal left.
- **Multi-task vs sequential.** Training on *reverse* and then *inc* wipes out *reverse* (100% → 3%). Training on both together keeps both.

## The toy setup (and why)

Real fine-tuning needs GPUs and hours. These demos keep the **algorithm exactly as in the paper** but shrink the world:

- **Model:** [`common/model.py`](common/model.py), a 2-layer, 64-dim GPT with hooks for prefix key/values, input embeddings and adapter slots, so no technique needs monkey-patching.
- **Tasks:** [`common/data.py`](common/data.py), sequence tasks with exactly checkable answers: `[TASK, x1..x5, SEP] → answer`, where the task is copy, sort, reverse or inc (shift every symbol by one). Exact answers make "did it work?" a test assertion instead of a vibe.
- **Preferences and rewards:** [`common/rl.py`](common/rl.py). The ground-truth quality of a response is the fraction of correct positions. Each alignment method sees only a weaker signal:

| Method | Learning signal |
|---|---|
| RLHF | noisy pairwise human labels → reward model → PPO |
| RLAIF | pairwise labels from an AI judge → reward model → PPO |
| DPO | the same pairwise labels, used directly; no reward model, no RL loop |
| GRPO | scalar reward, advantage relative to a group of samples; no critic |
| RLVR | 1/0 from a program verifier, optimized with GRPO |

Parameter fractions look large for P-Tuning and Prefix Tuning only because the model is tiny: their prompt encoder / reparameterization MLP is fixed-size. On a 7B model the same modules are well under 0.1% of the weights.

## What the tests validate

Each technique has **property tests** (the math is right) plus an **end-to-end test** (it actually improves the model):

| Technique | Key checks |
|---|---|
| LoRA | output identical to the base model at init (B = 0) · only `lora_*` params train · update rank ≤ r · merged weights give the same output · learns the new task |
| QLoRA | NF4 round-trip error < 12% · exact NF4 levels survive · ~4.5 bits per weight · no trainable float base weights · learns the new task |
| Prefix | per-layer K/V shapes · base frozen and bit-identical after training · learns |
| Adapters | identity at init · only adapters train · learns with < 10% of params |
| Instruction | loss mask covers the prompt only · template matches training data · same input + different instruction → correct, different output |
| P-Tuning | prompts come from the encoder · logits aligned to real tokens · improves |
| BitFit | only `.bias` trains · every weight matrix bit-identical after training · < 2% of params |
| Soft Prompts | only `soft_prompt` trains · initialized from vocab embeddings · improves |
| RLHF | Bradley–Terry loss values · reward model beats chance on held-out pairs · true quality up · KL bounded |
| RLAIF | AI judge agrees with humans > 80% · true quality up |
| DPO | loss = log 2 when policy = reference · gradient raises chosen and lowers rejected · held-out preference accuracy > 75% · quality up |
| GRPO | advantages have zero mean and unit std per group · identical rewards → zero advantage · k3 KL ≥ 0 and = 0 at the reference · quality up |
| RLVR | verifier rejects wrong and malformed answers · pass@1 > 90% |
| Multi-Task | temperature-mixing math · sampler matches the target mix · joint training avoids the forgetting that sequential training shows |
| Federated | FedAvg is the exact weighted mean · clients send only LoRA weights · global model learns every client's task · update < 10% of model size |

## Project layout

```
ftt/
  common/      model.py (TinyLM) · data.py (tasks) · train.py (loops, cached base) · rl.py (sampling, RM, PPO)
  t01_lora.py … t15_federated.py      one technique per file, each with demo()
tests/          validation tests, grouped by family
examples/run_all.py                   prints the results table
```

## Going to real models

That is part 2 of this repo: see the [main README](../README.md) and [`llm/`](../llm/).
