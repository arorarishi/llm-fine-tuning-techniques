"""05 - Instruction Tuning (FLAN: Wei et al., 2021, arXiv:2109.01652; InstructGPT SFT stage)

Idea: supervised fine-tuning on (instruction, input, response) examples drawn
from many tasks, so the model learns to *do what the instruction says*. Two
details matter in practice:

1. A fixed prompt template, so the model always knows where the response starts.
2. Loss masking: only response tokens are trained (labels = -100 on the prompt).

Here the "instruction" is a task token (copy / sort / reverse / inc). The same
input must produce different outputs depending on the instruction.
"""
import torch

from .common import TASKS, count_params, evaluate, make_batch, pretrained_base, solve, train, set_seed
from .common.data import SEP

IGNORE = -100


def build_sft_example(instruction: int, inp: list[int], response: list[int]):
    """Template: [INSTRUCTION, input..., SEP, response...]; loss only on the response."""
    seq = [instruction, *inp, SEP, *response]
    input_ids, labels = seq[:-1], seq[1:]
    n_prompt = 1 + len(inp)              # positions whose *target* is still prompt / SEP
    # loss masking: the model is never trained to *predict the instruction*, only to answer it
    labels = [IGNORE] * n_prompt + labels[n_prompt:]
    return torch.tensor(input_ids), torch.tensor(labels)


@torch.no_grad()
def respond(model, instruction: str, inp: torch.Tensor) -> torch.Tensor:
    """Greedy decode the response for one input under a given instruction."""
    seq = torch.cat([torch.tensor([TASKS[instruction]]), inp, torch.tensor([SEP])]).unsqueeze(0)
    for _ in range(len(inp)):
        nxt = model(seq)[:, -1].argmax(-1, keepdim=True)   # greedy: take the most likely token
        seq = torch.cat([seq, nxt], 1)
    return seq[0, -len(inp):]


def demo(seed=0, steps=400):
    set_seed(seed)
    model = pretrained_base(seed)          # knows copy + sort only
    # every batch mixes all four instructions, so one model must learn to follow each
    mixture = ["copy", "sort", "reverse", "inc"] * 16
    before = {t: evaluate(model, t) for t in TASKS}
    losses = train(model, model.parameters(), mixture, steps=steps, lr=3e-3, seed=seed)   # full FT
    after = {t: evaluate(model, t) for t in TASKS}
    return {"model": model, "before": before, "after": after, "losses": losses,
            "trainable": count_params(model, True)}


if __name__ == "__main__":
    r = demo()
    for t in TASKS:
        print(f"{t:8s} acc {r['before'][t][1]:.2f} -> {r['after'][t][1]:.2f}")
    x = make_batch("copy", 1)[0][0, 1:6]
    for t in TASKS:
        print(t, x.tolist(), "->", respond(r["model"], t, x).tolist(), "expected", solve(t, x).tolist())
