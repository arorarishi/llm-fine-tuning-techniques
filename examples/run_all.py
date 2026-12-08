"""Run every technique's demo and print a Markdown results table.

    python examples/run_all.py            # all 15 (~3 min on a laptop CPU)
    python examples/run_all.py lora dpo   # only some
    python examples/run_all.py --json results/ftt.json   # also save raw numbers (for the spider charts)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from ftt import (t01_lora, t02_qlora, t03_prefix_tuning, t04_adapter_tuning,  # noqa: E402
                 t05_instruction_tuning, t06_p_tuning, t07_bitfit, t08_prompt_tuning, t09_rlhf,
                 t10_rlaif, t11_dpo, t12_grpo, t13_rlvr, t14_multitask, t15_federated)
from ftt.common import TASKS, count_params, pretrained_base  # noqa: E402

TOTAL = count_params(pretrained_base())


def pct(n):
    return f"{n:,} ({100 * n / TOTAL:.1f}%)"


def acc(r):
    return f"{r['before'][1]:.0%} → {r['after'][1]:.0%}"


def quality(r):
    return f"{r['before'][0]:.2f} → {r['after'][0]:.2f}"


ROWS = {
    "lora": ("01 LoRA", lambda r: (pct(r["trainable"]), "reverse accuracy", acc(r))),
    "qlora": ("02 QLoRA", lambda r: (pct(r["trainable"]) + ", base in 4-bit", "reverse accuracy", acc(r))),
    "prefix": ("03 Prefix Tuning", lambda r: (pct(r["trainable"]), "reverse accuracy", acc(r))),
    "adapter": ("04 Adapter Tuning", lambda r: (pct(r["trainable"]), "reverse accuracy", acc(r))),
    "instruction": ("05 Instruction Tuning", lambda r: ("all", "accuracy on 4 instructions",
                    " / ".join(f"{t} {r['after'][t][1]:.0%}" for t in TASKS))),
    "ptuning": ("06 P-Tuning", lambda r: (pct(r["trainable"]), "reverse accuracy", acc(r))),
    "bitfit": ("07 BitFit", lambda r: (pct(r["trainable"]), "reverse accuracy", acc(r))),
    "softprompt": ("08 Soft Prompts", lambda r: (pct(r["trainable"]), "reverse accuracy", acc(r))),
    "rlhf": ("09 RLHF", lambda r: ("all + reward model", "true response quality",
             f"{quality(r)} (RM held-out acc {r['rm_heldout_acc']:.0%})")),
    "rlaif": ("10 RLAIF", lambda r: ("all + reward model", "true response quality",
              f"{quality(r)} (judge agrees w/ humans {r['judge_agreement']:.0%})")),
    "dpo": ("11 DPO", lambda r: ("all, no reward model", "true response quality",
            f"{quality(r)} (held-out pref acc {r['heldout_pref_acc']:.0%})")),
    "grpo": ("12 GRPO", lambda r: ("all, no critic", "true response quality", quality(r))),
    "rlvr": ("13 RLVR", lambda r: ("all (GRPO + verifier)", "exact-match pass@1",
             f"{r['before'][1]:.0%} → {r['after'][1]:.0%}")),
    "multitask": ("14 Multi-Task", lambda r: ("all", "reverse / inc accuracy",
                  f"joint {r['multitask']['reverse'][1]:.0%} / {r['multitask']['inc'][1]:.0%} vs "
                  f"sequential {r['sequential']['reverse'][1]:.0%} / {r['sequential']['inc'][1]:.0%}")),
    "federated": ("15 Federated", lambda r: ("LoRA per client", "reverse / inc accuracy",
                  f"{r['before']['reverse'][1]:.0%}/{r['before']['inc'][1]:.0%} → "
                  f"{r['after']['reverse'][1]:.0%}/{r['after']['inc'][1]:.0%}")),
}
DEMOS = {"lora": t01_lora, "qlora": t02_qlora, "prefix": t03_prefix_tuning, "adapter": t04_adapter_tuning,
         "instruction": t05_instruction_tuning, "ptuning": t06_p_tuning, "bitfit": t07_bitfit,
         "softprompt": t08_prompt_tuning, "rlhf": t09_rlhf, "rlaif": t10_rlaif, "dpo": t11_dpo,
         "grpo": t12_grpo, "rlvr": t13_rlvr, "multitask": t14_multitask, "federated": t15_federated}

if __name__ == "__main__":
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    argv = sys.argv[1:]
    json_path = argv[argv.index("--json") + 1] if "--json" in argv else None
    keys = [a for a in argv if a in DEMOS] or list(DEMOS)
    print("| Technique | Trainable params | Metric | Before → After | Time |")
    print("|---|---|---|---|---|")
    records = []
    for k in keys:
        t0 = time.time()
        r = DEMOS[k].demo()
        seconds = time.time() - t0
        name, fmt = ROWS[k]
        trainable, metric, result = fmt(r)
        print(f"| {name} | {trainable} | {metric} | {result} | {seconds:.0f}s |", flush=True)
        # raw numbers only: tuples of floats (before/after) and the trainable-parameter count
        rec = {"key": k, "name": name, "seconds": round(seconds, 2), "total_params": TOTAL}
        for field in ("before", "after"):
            if isinstance(r.get(field), tuple):
                rec[field] = list(r[field])          # (loss, acc) for PEFT, (quality, exact) for RL
        if "trainable" in r:
            rec["trainable"] = r["trainable"]
        records.append(rec)
    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(records, f, indent=2)
