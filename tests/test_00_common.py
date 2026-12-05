"""Sanity checks for the shared model, data and base checkpoint."""
import torch

from ftt.common import TASKS, TinyLM, Config, evaluate, make_batch, pretrained_base, solve
from ftt.common.data import FIRST_SYM


def test_solvers():
    x = torch.tensor([FIRST_SYM + 3, FIRST_SYM, FIRST_SYM + 23])
    assert solve("reverse", x).tolist() == x.flip(0).tolist()
    assert solve("sort", x).tolist() == sorted(x.tolist())
    assert solve("inc", x).tolist() == [FIRST_SYM + 4, FIRST_SYM + 1, FIRST_SYM]  # wraps


def test_batch_masks_prompt():
    x, y = make_batch("copy", 4)
    assert x.shape == y.shape == (4, 11)
    assert (y[:, :6] == -100).all() and (y[:, 6:] != -100).all()


def test_model_is_causal():
    m = TinyLM(Config()).eval()
    x, _ = make_batch("copy", 2)
    x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % 32
    assert torch.allclose(m(x)[:, :-1], m(x2)[:, :-1], atol=1e-6)


def test_base_knows_pretraining_tasks_only():
    m = pretrained_base()
    assert evaluate(m, "copy")[1] > 0.95 and evaluate(m, "sort")[1] > 0.9
    assert evaluate(m, "reverse")[1] < 0.4 and evaluate(m, "inc")[1] < 0.1


def test_pretrained_base_returns_independent_copies():
    a, b = pretrained_base(), pretrained_base()
    with torch.no_grad():
        a.head.weight.add_(1.0)
    assert not torch.equal(a.head.weight, b.head.weight)


def test_base_can_be_built_inside_no_grad():
    with torch.no_grad():
        m = pretrained_base(seed=7)
    assert all(p.requires_grad for p in m.parameters())
