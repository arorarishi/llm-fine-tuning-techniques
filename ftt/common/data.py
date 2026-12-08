"""Toy sequence tasks with exactly checkable answers.

Sequence layout:  [TASK, x1..xn, SEP, y1..yn]
Loss and accuracy are computed on the y tokens only.
"""
import torch

PAD, BOS, SEP, EOS = 0, 1, 2, 3
TASKS = {"copy": 4, "reverse": 5, "sort": 6, "inc": 7}
FIRST_SYM, N_SYM = 8, 24  # data tokens 8..31
SEQ_N = 5


def solve(task: str, x: torch.Tensor) -> torch.Tensor:
    if task == "copy":
        return x.clone()
    if task == "reverse":
        return x.flip(-1)
    if task == "sort":
        return x.sort(-1).values
    if task == "inc":  # shift every symbol by one, wrapping around
        return (x - FIRST_SYM + 1) % N_SYM + FIRST_SYM
    raise ValueError(task)


def make_batch(task, batch_size=64, n=SEQ_N, generator=None):
    """Returns (input_ids, labels). labels = -100 everywhere except answer tokens."""
    tasks = [task] * batch_size if isinstance(task, str) else list(task)
    x = torch.randint(FIRST_SYM, FIRST_SYM + N_SYM, (len(tasks), n), generator=generator)
    y = torch.stack([solve(t, xi) for t, xi in zip(tasks, x)])
    tid = torch.tensor([TASKS[t] for t in tasks]).unsqueeze(1)
    sep = torch.full((len(tasks), 1), SEP)
    seq = torch.cat([tid, x, sep, y], 1)              # B, 2n+2  e.g. [reverse, 9 8 12 .., SEP, .. 12 8 9]
    # next-token prediction: the target at position t is token t+1
    inp, lab = seq[:, :-1].clone(), seq[:, 1:].clone()
    lab[:, : n + 1] = -100                             # only predict y
    return inp, lab
