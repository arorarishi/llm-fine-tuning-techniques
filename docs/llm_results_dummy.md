# LLM results: DUMMY DATA

> These numbers are made up (`llm/make_dummy_results.py`) to preview the final layout. They are not measurements.

| Technique | GSM8K acc | ARC-Easy acc | Reward (raw) | Trainable params | Peak memory | Train time |
|---|---|---|---|---|---|---|
| 01 LoRA | 38.0% | 59.0% | -0.800 | 8,798,208 (1.78%) | 6.00 GB | 900s |
| 02 QLoRA | 37.0% | 58.0% | -0.850 | 8,798,208 (1.78%) | 3.20 GB | 1300s |
| 03 Prefix Tuning | 32.0% | 60.0% | -0.950 | 3,700,000 (0.75%) | 5.00 GB | 700s |
| 04 Adapter Tuning | 36.0% | 59.0% | -0.850 | 3,200,000 (0.65%) | 5.60 GB | 850s |
| 05 Instruction Tuning | 31.0% | 57.0% | -0.300 | 494,032,768 (100.00%) | 11.00 GB | 1500s |
| 06 P-Tuning | 31.0% | 60.0% | -0.950 | 400,000 (0.08%) | 4.80 GB | 650s |
| 07 BitFit | 33.0% | 60.0% | -0.900 | 27,648 (0.01%) | 5.50 GB | 600s |
| 08 Soft Prompts | 30.0% | 60.0% | -0.980 | 17,920 (0.00%) | 4.60 GB | 550s |
| 09 RLHF | 30.0% | 59.0% | 0.200 | 494,032,768 (100.00%) | 14.00 GB | 3600s |
| 10 RLAIF | 30.0% | 59.0% | 0.000 | 494,032,768 (100.00%) | 16.00 GB | 4500s |
| 11 DPO | 31.0% | 59.0% | 0.400 | 494,032,768 (100.00%) | 12.00 GB | 2000s |
| 12 GRPO | 42.0% | 59.0% | -0.700 | 494,032,768 (100.00%) | 13.00 GB | 3000s |
| 13 RLVR | 45.0% | 60.0% | -0.750 | 494,032,768 (100.00%) | 13.00 GB | 3000s |
| 14 Multi-Task | 36.0% | 60.0% | -0.400 | 8,798,208 (1.78%) | 6.20 GB | 1000s |
| 15 Federated | 34.0% | 60.0% | -0.500 | 8,798,208 (1.78%) | 6.00 GB | 2700s |
| 14 Sequential (baseline) | 29.0% | 58.0% | -0.600 | 8,798,208 (1.78%) | 6.20 GB | 1000s |

Base model (Qwen/Qwen2.5-0.5B): GSM8K 30.0%, ARC-Easy 60.0%, reward -1.000
