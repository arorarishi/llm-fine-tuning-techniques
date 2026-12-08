"""DUMMY results, so you can see what the final charts and table will look like.

These numbers are MADE UP: plausible-looking guesses, not measurements. Every
record carries "dummy": true and every chart drawn from them is labelled DUMMY.
Delete results/llm_dummy/ and the README's preview section once real runs exist.

    python -m llm.make_dummy_results && python -m llm.plot_radar --dummy
"""
import json
import os

OUT = "results/llm_dummy"
TOTAL = 494_032_768                     # Qwen2.5-0.5B parameter count
LORA = 8_798_208                        # r=16 on all linear layers (approximate)

# technique: (gsm8k_acc, arc_easy_acc, reward, trainable_params, peak_mem_gb, train_seconds)
DUMMY = {
    "base":                   (0.30, 0.60, -1.00, None, None, None),
    "t01_lora":               (0.38, 0.59, -0.80, LORA, 6.0, 900),
    "t02_qlora":              (0.37, 0.58, -0.85, LORA, 3.2, 1300),
    "t03_prefix_tuning":      (0.32, 0.60, -0.95, 3_700_000, 5.0, 700),
    "t04_adapter_tuning":     (0.36, 0.59, -0.85, 3_200_000, 5.6, 850),
    "t05_instruction_tuning": (0.31, 0.57, -0.30, TOTAL, 11.0, 1500),
    "t06_p_tuning":           (0.31, 0.60, -0.95, 400_000, 4.8, 650),
    "t07_bitfit":             (0.33, 0.60, -0.90, 27_648, 5.5, 600),
    "t08_prompt_tuning":      (0.30, 0.60, -0.98, 17_920, 4.6, 550),
    "t09_rlhf":               (0.30, 0.59, 0.20, TOTAL, 14.0, 3600),
    "t10_rlaif":              (0.30, 0.59, 0.00, TOTAL, 16.0, 4500),
    "t11_dpo":                (0.31, 0.59, 0.40, TOTAL, 12.0, 2000),
    "t12_grpo":               (0.42, 0.59, -0.70, TOTAL, 13.0, 3000),
    "t13_rlvr":               (0.45, 0.60, -0.75, TOTAL, 13.0, 3000),
    "t14_multitask":          (0.36, 0.60, -0.40, LORA, 6.2, 1000),
    "t15_federated":          (0.34, 0.60, -0.50, LORA, 6.0, 2700),
    "t14_sequential":         (0.29, 0.58, -0.60, LORA, 6.2, 1000),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, (gsm, arc, reward, trainable, mem, sec) in DUMMY.items():
        rec = {"technique": name, "dummy": True, "model_id": "Qwen/Qwen2.5-0.5B",
               "eval": {"gsm8k_acc": gsm, "arc_easy_acc": arc, "reward": reward}}
        if trainable is not None:
            rec.update(trainable_params=trainable, total_params=TOTAL, peak_mem_gb=mem, train_seconds=sec)
        with open(os.path.join(OUT, f"{name}.json"), "w") as f:
            json.dump(rec, f, indent=2)
    print(f"wrote {len(DUMMY)} DUMMY result files to {OUT}/")


if __name__ == "__main__":
    main()
