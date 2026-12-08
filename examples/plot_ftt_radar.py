"""Spider charts for the from-scratch toy versions (ftt/).

    python examples/run_all.py --json results/ftt.json
    python examples/plot_ftt_radar.py            # -> docs/ftt_radar_peft*.png, docs/ftt_radar_alignment*.png

Two families with different metrics, so two figures. Every axis is 0-1, outer = better:

* Final score     - accuracy (PEFT) or true response quality (alignment) after training
* Headroom closed - (after - before) / (1 - before): how much of the possible gain was won
* Param efficiency (PEFT) - 1 - trainable / total parameters
* Exact match (alignment) - share of fully correct answers after training
* Speed           - fastest run time in the family / this run time
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from viz.radar import markdown_table, median, render_both  # noqa: E402

PEFT = ["lora", "qlora", "prefix", "adapter", "ptuning", "bitfit", "softprompt"]
ALIGN = ["rlhf", "rlaif", "dpo", "grpo", "rlvr"]


def headroom(before, after):
    return max(0.0, (after - before) / (1 - before)) if before < 1 else 1.0


def main(path="results/ftt.json", out_dir="docs"):
    recs = {r["key"]: r for r in json.load(open(path))}
    os.makedirs(out_dir, exist_ok=True)
    tables = []

    peft = [recs[k] for k in PEFT if k in recs]
    fastest = min(r["seconds"] for r in peft)
    axes = ["Final accuracy", "Headroom closed", "Param efficiency", "Speed"]
    panels = [(r["name"], [r["after"][1], headroom(r["before"][1], r["after"][1]),
                           1 - r["trainable"] / r["total_params"], fastest / r["seconds"]]) for r in peft]
    render_both(f"{out_dir}/ftt_radar_peft", panels=panels, axes=axes, reference=median([v for _, v in panels]),
                reference_label="median of these 7 methods", title="Parameter-efficient methods (toy model, task: reverse)",
                subtitle="Each axis 0-1, outer ring = better. Gray dashed = median of these 7 methods.")
    tables.append("PEFT\n" + markdown_table(panels, axes))

    align = [recs[k] for k in ALIGN if k in recs]
    fastest = min(r["seconds"] for r in align)
    axes = ["Final quality", "Headroom closed", "Exact match", "Speed"]
    panels = [(r["name"], [r["after"][0], headroom(r["before"][0], r["after"][0]), r["after"][1],
                           fastest / r["seconds"]]) for r in align]
    render_both(f"{out_dir}/ftt_radar_alignment", panels=panels, axes=axes, ncols=5,
                reference=median([v for _, v in panels]), reference_label="median of these 5 methods",
                title="Alignment / RL methods (toy model, task: reverse)",
                subtitle="Each axis 0-1, outer ring = better. Gray dashed = median of these 5 methods.")
    tables.append("Alignment\n" + markdown_table(panels, axes))
    print("\n".join(tables))


if __name__ == "__main__":
    main()
