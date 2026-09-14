import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from couch.learn.anchors import Approved
from couch.learn.trainer import Trainer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_first_graphed_anchor_replay_preserves_rng():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    trainer = SimpleNamespace(device=device, graph=True, graphs={}, open_starts=4, mempool=None)
    inputs = dict(x=torch.zeros(8, device=device))

    def stochastic(d):
        return dict(y=d["x"] + torch.rand_like(d["x"]))

    def evaluate():
        with torch.no_grad(), torch.random.fork_rng(devices=[device]):
            torch.manual_seed(0)
            expected = stochastic(inputs)["y"].cpu()
            torch.manual_seed(0)
            actual = Trainer.graphed(trainer, "anchor_rng", stochastic, [], inputs)["y"].cpu()
        return actual, expected

    fresh, expected = evaluate()
    warmed, _ = evaluate()
    assert torch.equal(fresh, expected)
    assert torch.equal(fresh, warmed)


@pytest.fixture
def anchor_trainer():
    student, assessor = nn.Linear(1, 2, bias=False), nn.Linear(1, 1)
    student.sizes, student.unimix = (2,), 0.01
    nn.init.zeros_(student.weight)

    class Replay:
        m = dict(
            logits=np.zeros((100, 2), np.float16),
            pause_mask=np.zeros((100, 1), bool),
            goal_instance_id=np.ones(100, np.int64),
        )
        goal_inputs = staticmethod(lambda _: np.zeros(945, np.float16))

        def __len__(self):
            return 100

    trainer = SimpleNamespace(
        student=student,
        assessor=assessor,
        device=torch.device("cpu"),
        providers=dict(anchors=lambda: []),
        replay=Replay(),
        cfg=dict(anchors=dict(holdout=512, sample=256, max_kl_rise=0.02)),
        rng=np.random.default_rng(0),
        anchor_refs={},
        anchor_fails=0,
        anchor_inputs=lambda ticks: ticks,
        policy_at=lambda ticks: [(student.weight.detach().flatten().clone(), torch.tensor(0.0)) for _ in ticks],
        metrics={},
        counters=dict(anchor_checks=0),
        batch=None,
        step=0,
        sidecar=lambda: dict(trainer.metrics, step=trainer.step),
        state_dict=lambda: dict(
            student=student.state_dict(),
            assessor=assessor.state_dict(),
            metrics=copy.deepcopy(trainer.metrics),
            step=trainer.step,
        ),
        load_state_dict=lambda state: (
            student.load_state_dict(state["student"]),
            assessor.load_state_dict(state["assessor"]),
            setattr(trainer, "metrics", copy.deepcopy(state["metrics"])),
            setattr(trainer, "step", state["step"]),
        ),
        approved=Approved(),
    )
    trainer.approved.state = copy.deepcopy(trainer.state_dict())
    return trainer


def test_anchor_gate_rejects_nonfinite_logits(anchor_trainer):
    trainer = anchor_trainer
    initial = copy.deepcopy(trainer.student.state_dict())
    trainer.providers["anchors"] = lambda: [(1, 72, 1)]
    trainer.approved.accept(trainer, 0)
    with torch.no_grad():
        trainer.student.weight.fill_(float("nan"))
    assert not Trainer.anchor_check(trainer)
    assert trainer.approved.blocked and trainer.approved.restores == 1
    assert torch.equal(trainer.student.weight, initial["weight"])


def test_bootstrap_approval_publishes_immutable_snapshot(anchor_trainer):
    trainer = anchor_trainer
    assert trainer.approved.publish() is None
    assert Trainer.anchor_check(trainer)
    blob, sidecar = trainer.approved.publish()
    accepted, accepted_sidecar = blob.clone(), copy.deepcopy(sidecar)
    assert sidecar["anchor_measured"] is False and sidecar["anchor_n"] == 0
    assert all(sidecar[k] is None for k in ("anchor_kl", "anchor_baseline_kl", "anchor_rise"))
    assert trainer.approved.kl is None and trainer.approved.checks == 1
    with torch.no_grad():
        trainer.student.weight.add_(1)
        trainer.assessor.weight.add_(1)
    trainer.step = 20
    trainer.metrics["new_metric"] = 1
    sidecar["anchor_n"] = 9
    old_blob, old_sidecar = trainer.approved.publish()
    assert torch.equal(old_blob, accepted) and old_sidecar == accepted_sidecar
    assert Trainer.anchor_check(trainer)
    new_blob, new_sidecar = trainer.approved.publish()
    assert not torch.equal(new_blob, accepted) and torch.equal(blob, accepted)
    assert new_sidecar["step"] == 20 and new_sidecar["new_metric"] == 1
    assert new_sidecar["anchor_measured"] is False and new_sidecar["anchor_n"] == 0
    assert trainer.approved.checks == trainer.counters["anchor_checks"] == 2


@pytest.mark.parametrize("tick", [63, 73, 99])
def test_bootstrap_stops_when_any_anchor_record_appears(anchor_trainer, tick):
    trainer = anchor_trainer
    assert Trainer.anchor_check(trainer)
    trainer.providers["anchors"] = lambda: [(1, tick, 1)]
    assert not Trainer.anchor_check(trainer)
    assert trainer.metrics["anchor_started"] is True
    assert trainer.metrics["anchor_measured"] is False and trainer.metrics["anchor_n"] == 0
    trainer.providers["anchors"] = lambda: []
    assert not Trainer.anchor_check(trainer)
    assert trainer.approved.publish() is None and trainer.approved.checks == 1


def test_failed_first_measured_anchor_check_cannot_resume_bootstrap(anchor_trainer):
    trainer = anchor_trainer
    assert Trainer.anchor_check(trainer)
    state = copy.deepcopy(trainer.approved.state)
    trainer.providers["anchors"] = lambda: [(1, 72, 1)]
    with torch.no_grad():
        trainer.student.weight[:, 0] = torch.tensor([20.0, -20.0])
        trainer.assessor.weight.add_(1)
    trainer.step = 20
    assert not Trainer.anchor_check(trainer)
    assert trainer.approved.restores == 1 and trainer.step == state["step"]
    assert torch.equal(trainer.student.weight, state["student"]["weight"])
    assert torch.equal(trainer.assessor.weight, state["assessor"]["weight"])
    assert trainer.metrics["anchor_started"] is True and trainer.metrics["anchor_measured"] is True
    trainer.providers["anchors"] = lambda: []
    assert not Trainer.anchor_check(trainer)
    assert trainer.metrics["anchor_started"] is True
    assert trainer.approved.publish() is None and trainer.approved.checks == 2
