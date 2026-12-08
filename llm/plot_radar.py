"""Spider charts comparing the 15 techniques on a real LLM.

Reads results/llm/*.json (written by each llm/tNN_*.py script) and draws one
panel per technique. Techniques without a results file show "no results yet",
so the chart is a placeholder until you run the scripts.

    python -m llm.eval --base                # optional: base-model reference numbers
    python -m llm.t01_lora                   # ... any techniques you want
    python -m llm.plot_radar                 # -> docs/llm_radar.png, docs/llm_radar-dark.png, docs/llm_results.md
    python -m llm.plot_radar --smoke         # charts from smoke runs (meaningless numbers) -> outputs/smoke_charts/
    python -m llm.plot_radar --dummy         # preview from MADE-UP numbers (llm/make_dummy_results.py)
                                             # -> docs/llm_radar_dummy*.png, docs/llm_results_dummy.md

Axes, each scaled 0-1 with the outer ring = better:
* GSM8K accuracy    - raw exact-match accuracy (target skill)
* Knowledge kept    - ARC-Easy accuracy / the base model's (capped at 1); raw accuracy if no base.json
* Preference reward - eval reward-model score, min-max scaled across all runs (incl. base)
* Param efficiency  - 1 - trainable / total parameters
* Memory efficiency - lowest peak memory of all runs / this run's peak
* Speed             - fastest training time of all runs / this run's time
"""
import argparse
import glob
import json
import os

from viz.radar import markdown_table, median, render_both

from .config import DEFAULT, SMOKE

ORDER = ["t01_lora", "t02_qlora", "t03_prefix_tuning", "t04_adapter_tuning", "t05_instruction_tuning",
         "t06_p_tuning", "t07_bitfit", "t08_prompt_tuning", "t09_rlhf", "t10_rlaif", "t11_dpo",
         "t12_grpo", "t13_rlvr", "t14_multitask", "t15_federated"]
TITLES = {"t01_lora": "01 LoRA", "t02_qlora": "02 QLoRA", "t03_prefix_tuning": "03 Prefix Tuning",
          "t04_adapter_tuning": "04 Adapter Tuning", "t05_instruction_tuning": "05 Instruction Tuning",
          "t06_p_tuning": "06 P-Tuning", "t07_bitfit": "07 BitFit", "t08_prompt_tuning": "08 Soft Prompts",
          "t09_rlhf": "09 RLHF", "t10_rlaif": "10 RLAIF", "t11_dpo": "11 DPO", "t12_grpo": "12 GRPO",
          "t13_rlvr": "13 RLVR", "t14_multitask": "14 Multi-Task", "t15_federated": "15 Federated",
          "t14_sequential": "14 Sequential (baseline)"}
AXES = ["GSM8K accuracy", "Knowledge kept", "Preference reward", "Param efficiency", "Memory efficiency", "Speed"]


def load(results_dir):
    recs = {}
    for path in glob.glob(os.path.join(results_dir, "*.json")):
        with open(path) as f:
            r = json.load(f)
        recs[r["technique"]] = r
    return recs


def scores(recs):
    """technique -> [6 axis values in 0..1] (None if the run had no eval), plus raw table cells."""
    base = recs.get("base", {}).get("eval")
    runs = {k: r for k, r in recs.items() if k != "base"}
    evald = {k: r for k, r in runs.items() if "eval" in r}
    rewards = [r["eval"]["reward"] for r in evald.values()] + ([base["reward"]] if base else [])
    lo, hi = (min(rewards), max(rewards)) if rewards else (0, 1)
    min_mem = min((r["peak_mem_gb"] for r in runs.values()), default=1)
    min_sec = min((r["train_seconds"] for r in runs.values()), default=1)

    values, raw = {}, {}
    for k, r in runs.items():
        e = r.get("eval")
        if e is None:
            values[k] = None
        else:
            kept = min(1.0, e["arc_easy_acc"] / base["arc_easy_acc"]) if base and base["arc_easy_acc"] else e["arc_easy_acc"]
            values[k] = [e["gsm8k_acc"], kept, (e["reward"] - lo) / (hi - lo) if hi > lo else 0.5,
                         1 - r["trainable_params"] / r["total_params"],
                         min_mem / r["peak_mem_gb"], min_sec / r["train_seconds"]]
        raw[k] = [f"{e['gsm8k_acc']:.1%}" if e else "n/a", f"{e['arc_easy_acc']:.1%}" if e else "n/a",
                  f"{e['reward']:.3f}" if e else "n/a",
                  f"{r['trainable_params']:,} ({100 * r['trainable_params'] / r['total_params']:.2f}%)",
                  f"{r['peak_mem_gb']:.2f} GB", f"{r['train_seconds']:.0f}s"]
    return values, raw, base


def main():
    p = argparse.ArgumentParser(description="Spider charts for the llm/ results")
    p.add_argument("--smoke", action="store_true", help="plot results/llm_smoke instead")
    p.add_argument("--dummy", action="store_true", help="plot the made-up preview numbers in results/llm_dummy")
    args = p.parse_args()
    results_dir = "results/llm_smoke" if args.smoke else "results/llm_dummy" if args.dummy else "results/llm"
    out_dir = "outputs/smoke_charts" if args.smoke else "docs"
    suffix = "_dummy" if args.dummy else ""
    os.makedirs(out_dir, exist_ok=True)

    recs = load(results_dir)
    values, raw, base = scores(recs)
    keys = ORDER + (["t14_sequential"] if "t14_sequential" in recs else [])
    panels = [(TITLES[k], values.get(k)) for k in keys]
    have = [v for _, v in panels if v is not None]
    # placeholder title until results exist: the configured model
    model = next((r["model_id"] for r in recs.values() if "model_id" in r),
                 (SMOKE if args.smoke else DEFAULT).model_id)
    tag = "DUMMY DATA (preview, not real results): " if args.dummy else ""
    render_both(f"{out_dir}/llm_radar{suffix}", panels=panels, axes=AXES, ncols=4,
                watermark="DUMMY DATA" if args.dummy else None,
                reference=median(have) if len(have) >= 2 else None, reference_label="median of all runs",
                title=f"{tag}15 fine-tuning techniques on {model}",
                subtitle=f"{len(have)}/{len(keys)} techniques have results. Each axis 0-1, outer ring = better. "
                         "Gray dashed = median of all runs.")

    raw_axes = ["GSM8K acc", "ARC-Easy acc", "Reward (raw)", "Trainable params", "Peak memory", "Train time"]
    table = markdown_table([(TITLES[k], values.get(k)) for k in keys], raw_axes,
                           raw=[raw.get(k, ["n/a"] * 6) for k in keys])
    if base:
        table += (f"\nBase model ({model}): GSM8K {base['gsm8k_acc']:.1%}, ARC-Easy {base['arc_easy_acc']:.1%}, "
                  f"reward {base['reward']:.3f}\n")
    header = ("# LLM results: DUMMY DATA\n\n> These numbers are made up (`llm/make_dummy_results.py`) to preview the "
              "final layout. They are not measurements.\n\n") if args.dummy else (
              "# LLM results\n\nGenerated by `python -m llm.plot_radar` from `results/llm/*.json`.\n\n")
    with open(f"{out_dir}/llm_results{suffix}.md", "w") as f:
        f.write(header + table)
    print(table)
    print(f"charts -> {out_dir}/llm_radar{suffix}.png, {out_dir}/llm_radar{suffix}-dark.png")


if __name__ == "__main__":
    main()
