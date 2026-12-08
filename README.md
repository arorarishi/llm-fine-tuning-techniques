# 15 LLM Fine-Tuning Techniques on a Real Small LLM

Every technique from the "15 fine-tuning techniques you must know" list, applied to a small open LLM from Hugging Face (default **Qwen2.5-0.5B**) with Hugging Face datasets, one readable script each, all scored by the same evaluation suite and compared with spider charts.

> Mathematical versions of all 15, written from scratch in plain PyTorch on a toy model with 59 validation tests, are in [`ftt/`](ftt/README.md).

## The techniques

| # | Technique | Script | What trains | Training data | Paper |
|---|---|---|---|---|---|
| 01 | LoRA | [`llm/t01_lora.py`](llm/t01_lora.py) | low-rank adapters on all linear layers | GSM8K | Hu et al., 2021 |
| 02 | QLoRA | [`llm/t02_qlora.py`](llm/t02_qlora.py) | LoRA on a 4-bit NF4 base (GPU only) | GSM8K | Dettmers et al., 2023 |
| 03 | Prefix Tuning | [`llm/t03_prefix_tuning.py`](llm/t03_prefix_tuning.py) | per-layer key/value prefixes | GSM8K | Li & Liang, 2021 |
| 04 | Adapter Tuning | [`llm/t04_adapter_tuning.py`](llm/t04_adapter_tuning.py) | bottleneck adapters after attention and MLP | GSM8K | Houlsby et al., 2019 |
| 05 | Instruction Tuning | [`llm/t05_instruction_tuning.py`](llm/t05_instruction_tuning.py) | all weights | Alpaca-cleaned | Wei et al., 2021 (FLAN) |
| 06 | P-Tuning | [`llm/t06_p_tuning.py`](llm/t06_p_tuning.py) | LSTM prompt encoder | GSM8K | Liu et al., 2021 |
| 07 | BitFit | [`llm/t07_bitfit.py`](llm/t07_bitfit.py) | bias terms only | GSM8K | Ben Zaken et al., 2021 |
| 08 | Soft Prompts | [`llm/t08_prompt_tuning.py`](llm/t08_prompt_tuning.py) | 20 virtual-token embeddings | GSM8K | Lester et al., 2021 |
| 09 | RLHF | [`llm/t09_rlhf.py`](llm/t09_rlhf.py) | reward model, then policy (RLOO + KL) | UltraFeedback pairs | Ouyang et al., 2022 |
| 10 | RLAIF | [`llm/t10_rlaif.py`](llm/t10_rlaif.py) | same as RLHF, labels from an LLM judge | UltraFeedback prompts | Bai et al., 2022; Lee et al., 2023 |
| 11 | DPO | [`llm/t11_dpo.py`](llm/t11_dpo.py) | all weights, no reward model | UltraFeedback pairs | Rafailov et al., 2023 |
| 12 | GRPO | [`llm/t12_grpo.py`](llm/t12_grpo.py) | all weights, group-relative advantage | GSM8K (shaped reward) | Shao et al., 2024 |
| 13 | RLVR | [`llm/t13_rlvr.py`](llm/t13_rlvr.py) | GRPO with a 1/0 answer verifier | GSM8K (exact match) | Lambert et al., 2024 |
| 14 | Multi-Task | [`llm/t14_multitask.py`](llm/t14_multitask.py) | LoRA on a temperature-sampled mix | GSM8K + Alpaca + SST-2 | Liu et al., 2019; Raffel et al., 2020 |
| 15 | Federated | [`llm/t15_federated.py`](llm/t15_federated.py) | LoRA per client, FedAvg on the server | 3 non-IID clients | McMahan et al., 2017; Zhang et al., 2023 |

## Quick start

```bash
pip install torch                          # CUDA build for real runs
pip install -r requirements-llm.txt        # transformers, peft, trl (pinned), datasets, matplotlib

python -m llm.t01_lora --smoke             # 30-second plumbing check on CPU (tiny test model)
python -m llm.eval --base                  # base-model reference scores
python -m llm.t01_lora                     # real run; same for any tNN_*.py
python -m llm.t14_multitask --sequential   # forgetting baseline for 14
python -m llm.plot_radar                   # spider charts from results/llm/*.json
```

Every script accepts `--smoke`, `--model <hub id>`, `--max_steps N` and `--no_eval`. All other choices live in [`llm/config.py`](llm/config.py).

## Models and datasets

| Role | Default | Where to change |
|---|---|---|
| Base LLM | [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B): small, and keeps bias terms (BitFit needs them) | `Config.model_id` |
| RLAIF judge | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `Config.judge_model_id` |
| Eval reward model | [`OpenAssistant/reward-model-deberta-v3-large-v2`](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-large-v2) | `Config.eval_reward_model_id` |
| Math (target task) | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | `Config.gsm8k` |
| Instructions | [`yahma/alpaca-cleaned`](https://huggingface.co/datasets/yahma/alpaca-cleaned) | `Config.alpaca` |
| Preferences | [`trl-lib/ultrafeedback_binarized`](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | `Config.prefs` |
| Sentiment (14, 15) | [`stanfordnlp/sst2`](https://huggingface.co/datasets/stanfordnlp/sst2) | `Config.sst2` |
| Knowledge check (eval) | [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) ARC-Easy | `Config.arc` |

These are defaults to confirm before the full runs; see [TODO.md](TODO.md).

## Results

> **Placeholder.** The scripts have been smoke-tested end to end on CPU, but the full runs haven't been done yet (see [TODO.md](TODO.md)). The chart below fills in as `results/llm/*.json` files appear: rerun `python -m llm.plot_radar`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/llm_radar-dark.png">
  <img alt="Spider charts, one per technique, comparing GSM8K accuracy, knowledge kept, preference reward, parameter, memory and speed efficiency" src="docs/llm_radar.png">
</picture>

The same numbers as a table: [`docs/llm_results.md`](docs/llm_results.md).

Each panel is one technique (blue) over the median of all runs (gray, dashed). Every axis runs 0 to 1, and the outer ring is better:

| Axis | Measures |
|---|---|
| GSM8K accuracy | exact-match on 200 GSM8K test questions: the target skill |
| Knowledge kept | ARC-Easy accuracy relative to the base model: did fine-tuning erase what it knew? |
| Preference reward | mean eval-reward-model score on 100 UltraFeedback prompts, scaled across runs |
| Param efficiency | 1 − trainable / total parameters |
| Memory efficiency | lowest peak memory of all runs ÷ this run's |
| Speed | fastest training time of all runs ÷ this run's |

## Layout

```
llm/        config.py (every model/dataset/size) · common.py (data, SFT runner, results) · eval.py
            t01_lora.py … t15_federated.py · plot_radar.py
viz/        radar.py: spider-chart small multiples, light + dark
ftt/        the from-scratch mathematical versions (toy model, tests in tests/)
docs/       generated charts and result tables
results/    raw JSON per run (results/llm/) and for the toy versions (results/ftt.json)
```

## Going further

[PEFT](https://github.com/huggingface/peft) covers LoRA, prefix, prompt and P-Tuning; [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) adds QLoRA's 4-bit kernels; [TRL](https://github.com/huggingface/trl) covers SFT, reward modeling, DPO, GRPO and RLOO; [Flower](https://flower.ai) covers real federated training.

---

Part of the **Gen AI Pocket Books** series by Rishi Arora · [Substack](https://substack.com/@rishiarora) · [LinkedIn](https://www.linkedin.com/in/rishiarora99)

MIT License
