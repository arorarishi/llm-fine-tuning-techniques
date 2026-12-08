"""15 - Federated Tuning (FedAvg: McMahan et al., 2017; FedIT: Zhang et al., 2023, arXiv:2305.05644)

Idea: the training data lives on many clients (hospitals, phones, banks) and
must not leave them. Each round:
1. the server sends the current global adapter weights to every client,
2. each client fine-tunes locally on its private data,
3. clients send back only their updated *weights*, never the data,
4. the server averages them, weighted by each client's number of examples.

Pairing this with LoRA (as FedIT does) keeps what is sent each round tiny:
only the adapter weights go over the network, not the whole model.
Data here is non-IID: each client has a different task mix.
"""
import torch

from .common import count_params, evaluate, lm_loss, make_batch, pretrained_base
from .t01_lora import apply_lora


def lora_state(model) -> dict:
    """What a client is allowed to send: LoRA weights only."""
    return {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}


def fedavg(states: list, weights: list) -> dict:
    total = float(sum(weights))
    # weighted mean per tensor: clients with more data pull the global model harder
    return {k: sum(s[k] * (w / total) for s, w in zip(states, weights)) for k in states[0]}


class Client:
    def __init__(self, name, tasks, n_examples, seed):
        self.name, self.tasks, self.n_examples = name, tasks, n_examples
        self.g = torch.Generator().manual_seed(seed)   # private data stream

    def local_train(self, model, global_state, steps=20, lr=1e-2):
        # start from the server's global adapter (strict=False: only LoRA keys are sent)
        model.load_state_dict(global_state, strict=False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr)
        for _ in range(steps):
            mix = [self.tasks[i % len(self.tasks)] for i in range(64)]
            x, y = make_batch(mix, generator=self.g)
            loss = lm_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return lora_state(model)                     # upload weights, never the data


def demo(seed=0, rounds=15, local_steps=20):
    clients = [Client("hospital_A", ["reverse"], 3000, seed + 1),
               Client("hospital_B", ["inc"], 1000, seed + 2),
               Client("hospital_C", ["reverse", "inc"], 2000, seed + 3)]
    torch.manual_seed(seed)
    global_model = apply_lora(pretrained_base(seed))
    worker = apply_lora(pretrained_base(seed))           # scratch model clients train on
    # (one shared worker is fine: clients run one after another and each reloads the global state)
    global_state = lora_state(global_model)
    before = {t: evaluate(global_model, t) for t in ("reverse", "inc")}
    for _ in range(rounds):
        updates = [c.local_train(worker, global_state, local_steps) for c in clients]   # steps 1-3
        global_state = fedavg(updates, [c.n_examples for c in clients])                 # step 4
    global_model.load_state_dict(global_state, strict=False)
    after = {t: evaluate(global_model, t) for t in ("reverse", "inc")}
    return {"model": global_model, "before": before, "after": after, "clients": clients,
            "bytes_per_update": sum(v.numel() * 4 for v in global_state.values()),
            "bytes_full_model": count_params(global_model) * 4}


if __name__ == "__main__":
    r = demo()
    print("before:", {k: round(v[1], 2) for k, v in r["before"].items()},
          "after:", {k: round(v[1], 2) for k, v in r["after"].items()},
          f"update size {r['bytes_per_update']} B vs full model {r['bytes_full_model']} B")
