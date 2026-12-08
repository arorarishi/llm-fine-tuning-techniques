"""15 - Federated Tuning on a real LLM (FedAvg: McMahan et al., 2017; FedIT: Zhang et al., 2023)

Three simulated clients, each with private, non-IID data (math / instructions /
sentiment). Every round each client starts from the global LoRA adapter, trains
locally, and sends back only its LoRA weights; the server averages them weighted
by client data size. The base LLM never moves and raw data never leaves a client.
Math version: ftt/t15_federated.py (fedavg is imported from there).
For real deployments see Flower (flower.ai).

    python -m llm.t15_federated [--smoke]
"""
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from trl import SFTConfig, SFTTrainer

from ftt.t15_federated import fedavg

from .common import (Tracker, alpaca_sft, common_training_args, finish, gsm8k_sft, load_model,
                     load_tokenizer, parse_args, sst2_sft)

NAME, TITLE = "t15_federated", "15 Federated"


def main():
    cfg, args = parse_args(__doc__)
    tok = load_tokenizer(cfg.model_id)
    clients = {"client_math": gsm8k_sft(cfg), "client_general": alpaca_sft(cfg), "client_sentiment": sst2_sft(cfg)}
    model = get_peft_model(load_model(cfg.model_id), LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                                target_modules="all-linear", task_type="CAUSAL_LM"))

    def lora_weights():                                    # what a client uploads: adapter tensors only
        return {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}

    global_state = lora_weights()
    with Tracker() as tr:
        for rnd in range(cfg.fed_rounds):
            updates, sizes = [], []
            for name, data in clients.items():             # sequential simulation of parallel clients
                set_peft_model_state_dict(model, global_state)   # 1. download the global adapter
                SFTTrainer(model=model, processing_class=tok, train_dataset=data,   # 2. local training
                           args=SFTConfig(**common_training_args(cfg, f"{NAME}/{name}", learning_rate=2e-4,
                                                                 max_steps=cfg.fed_local_steps,
                                                                 max_length=cfg.max_length))).train()
                updates.append(lora_weights())             # 3. upload weights, never data
                sizes.append(len(data))
            global_state = fedavg(updates, sizes)          # 4. weighted average on the server
            print(f"round {rnd + 1}/{cfg.fed_rounds} done")
    set_peft_model_state_dict(model, global_state)
    finish(NAME, TITLE, cfg, args, model, tok, tr, rounds=cfg.fed_rounds, clients=list(clients),
           bytes_per_update=sum(v.numel() * v.element_size() for v in global_state.values()))


if __name__ == "__main__":
    main()
