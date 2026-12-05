"""Validation tests for 05 Instruction Tuning, 14 Multi-Task Tuning, 15 Federated Tuning."""
import pytest
import torch

from ftt import t05_instruction_tuning as it, t14_multitask as mt, t15_federated as fed
from ftt.common import TASKS, make_batch, solve
from ftt.common.data import SEP


# ---------- 05 Instruction Tuning ----------
@pytest.fixture(scope="module")
def result():
    return it.demo()


class TestInstructionTuning:
    def test_loss_mask_covers_prompt_only(self):
        ids, labels = it.build_sft_example(TASKS["reverse"], [10, 11, 12], [12, 11, 10])
        assert ids.tolist() == [TASKS["reverse"], 10, 11, 12, SEP, 12, 11]
        assert labels.tolist() == [-100, -100, -100, -100, 12, 11, 10]

    def test_template_matches_training_batches(self):
        x, y = make_batch("inc", 1, generator=torch.Generator().manual_seed(3))
        inp = x[0, 1:6].tolist()
        ids, labels = it.build_sft_example(TASKS["inc"], inp, solve("inc", x[0, 1:6]).tolist())
        assert torch.equal(ids, x[0]) and torch.equal(labels, y[0])

    def test_follows_every_instruction(self, result):
        for t in TASKS:
            assert result["after"][t][1] > 0.9, t

    def test_same_input_different_instruction_different_output(self, result):
        x = torch.tensor([20, 9, 31, 14, 8])
        outs = {t: it.respond(result["model"], t, x) for t in TASKS}
        for t in TASKS:
            assert torch.equal(outs[t], solve(t, x)), t


# ---------- 14 Multi-Task ----------
class TestMultiTask:
    def test_temperature_mixing(self):
        sizes = {"a": 9000, "b": 1000}
        assert mt.mixing_weights(sizes, 1.0)["a"] == pytest.approx(0.9)
        flat = mt.mixing_weights(sizes, 1e6)
        assert flat["a"] == pytest.approx(0.5, abs=1e-3)
        assert mt.mixing_weights(sizes, 3.0)["b"] > 0.1

    def test_sampler_follows_weights(self):
        s = mt.sample_mixture({"reverse": 3000, "inc": 1000}, 20000, 1.0, torch.Generator().manual_seed(0))
        assert s.count("reverse") / len(s) == pytest.approx(0.75, abs=0.02)

    def test_joint_training_avoids_forgetting(self):
        r = mt.demo()
        assert r["sequential_after_first"][1] > 0.95
        assert r["sequential"]["reverse"][1] < 0.5, "sequential tuning should forget task A"
        assert min(acc for _, acc in r["multitask"].values()) > 0.95


# ---------- 15 Federated ----------
class TestFederated:
    def test_fedavg_is_weighted_mean(self):
        s1, s2 = {"w": torch.tensor([0.0, 4.0])}, {"w": torch.tensor([4.0, 0.0])}
        avg = fed.fedavg([s1, s2], [3, 1])
        assert torch.allclose(avg["w"], torch.tensor([1.0, 3.0]))

    def test_clients_send_only_adapter_weights(self):
        from ftt.t01_lora import apply_lora
        from ftt.common import pretrained_base
        model = apply_lora(pretrained_base())
        client = fed.Client("c", ["reverse"], 10, seed=0)
        update = client.local_train(model, fed.lora_state(model), steps=2)
        assert update and all("lora_" in k for k in update)
        assert all(isinstance(v, torch.Tensor) and v.dtype == torch.float32 for v in update.values())

    def test_global_model_learns_all_client_tasks(self):
        r = fed.demo()
        assert r["after"]["reverse"][1] > 0.9
        assert r["after"]["inc"][1] > r["before"]["inc"][1] + 0.4
        assert r["bytes_per_update"] < 0.1 * r["bytes_full_model"]
