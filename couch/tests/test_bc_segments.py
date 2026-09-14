from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.configs import load
from couch.learn.trainer import Trainer
from couch.student.model import entropy, logprob


def bc_gradients(
    instance,
    phi,
    completion=(),
    invalid=(),
    masked=(),
    deaths=(),
    override=None,
    pause=None,
    motor=None,
    motor_held=(),
    sources=None,
):
    n, cfg = len(instance), load("sm64")
    cfg["learn"].update(T=n - 1, burnin=0)
    tr = Trainer.__new__(Trainer)
    tr.cfg, tr.lc, tr.device = cfg, cfg["learn"], torch.device("cpu")
    tr.gamma, tr.lam, tr.counters = cfg["rewards"]["gamma_L"], tr.lc["lambda"], {"carried_rewards": 0}
    logits = torch.zeros(n, 2, requires_grad=True)

    def actor(x):
        return [x[..., :n] @ logits]

    def value(x):
        return torch.zeros(*x.shape[:-1], 255)

    tr.student = SimpleNamespace(
        actor=actor,
        policy=lambda u, p, g, f: (actor(u), value(u), value(u)),
        logprob=lambda pi, a, mask: logprob(pi, a, pause_mask=mask),
        entropy=lambda pi, mask: entropy(pi, pause_mask=mask),
    )
    tr.v1_ema = tr.v2_ema = value
    lab = {k: np.zeros((1, n), bool) for k in ("completion", "life_lost", "reset", "r_root", "mask")}
    lab["completion"][0, list(completion)] = 1
    lab["life_lost"][0, list(deaths)] = 1
    lab["mask"][0, list(invalid) + list(masked)] = 1
    lab["phi"] = np.array([phi], np.float32)
    inst = np.array([instance])
    d = {k: torch.as_tensor(v) for k, v in tr.rows({"goal_instance_id": inst}, lab).items()}
    d.update({k: torch.as_tensor(v) for k, v in lab.items()})
    d.update(
        goal_instance_id=torch.as_tensor(inst),
        scripted_source=torch.full((1, n), 2, dtype=torch.uint8),
        a=torch.zeros(1, n, 1, dtype=torch.long),
        flags=torch.zeros(1, n, 1),
        p=torch.zeros(1, n, 1),
        gctx=torch.zeros(1, n, 1),
        S=torch.ones(()),
        hz=torch.eye(n)[None],
        s_prime=torch.zeros(1, n, 1),
        next_logits=torch.zeros(1, n, 1),
        plan_valid=torch.zeros(1, n, dtype=torch.bool),
        nmask=torch.zeros(1, n, 1, dtype=torch.bool),
        dijkstra_next=torch.zeros(1, n, dtype=torch.long),
        dijkstra_dist=torch.zeros(1, n),
        dist=torch.zeros(1, n),
        mu_logprob=torch.zeros(1, n, 1),
        pause_mask=torch.zeros(1, n, 1, dtype=torch.bool),
        override_mask=torch.ones(1, n, 1, dtype=torch.bool),
        critic_weight=torch.ones(1, n),
        local_valid=torch.ones(1, n, dtype=torch.bool),
    )
    d["local_valid"][0, list(invalid)] = False
    if sources is not None:
        d["scripted_source"][0] = torch.tensor(sources)
    if motor is not None:
        tr.lc["bc"]["motor_feedback"] = True
        d["motor_positive"] = torch.zeros(1, n, dtype=torch.bool)
        d["motor_positive"][0, list(motor)] = True
        d["motor_holdout"] = torch.zeros(1, n, dtype=torch.bool)
        d["motor_holdout"][0, list(motor_held)] = True
    if override is not None:
        d["override_mask"][0, :, 0] = torch.tensor(override)
    if pause is not None:
        d["pause_mask"][0, :, 0] = torch.tensor(pause)
    Trainer.ac(tr, d)["bc"].backward()
    return torch.nonzero(logits.grad.abs().sum(-1), as_tuple=True)[0].tolist()


@pytest.mark.parametrize(
    "instance, phi, completion, expected",
    [
        ([1, 1, 2, 2, 2], [0.1, 0.1, 0.8, 0.8, 0.8], (), []),
        ([1, 1, 2, 2, 2], [0.1] * 5, (3,), [2, 3]),
        ([1, 1, 2, 2, 2], [0.9, 0.9, 0.1, 0.2, 0.5], (), [2, 3]),
        ([1, 1, 2, 2, 1, 1], [0.1, 0.1, 0.1, 0.1, 0.9, 0.9], (), []),
        ([1] * 5, [0.1] * 5, (1,), [0, 1]),
        ([1] * 5, [0.1, 0.1, 0.2, 0.4, 0.4], (), [0, 1, 2, 3]),
        ([1] * 5, [0.1] * 5, (), []),
        ([1] * 5, [0.1] * 5, (4,), []),
    ],
)
def test_bc_evidence_stays_in_its_segment(instance, phi, completion, expected):
    assert bc_gradients(instance, phi, completion) == expected


def test_bc_ignores_her_suffix_and_keeps_its_completion():
    assert bc_gradients([-1] * 5, [0.1, 0.1, 0.1, 0.9, 0.9], (3,), invalid=(2, 3, 4)) == []
    assert bc_gradients([-1] * 5, [0.1] * 5, (1,), invalid=(2, 3, 4)) == [0, 1]


def test_bc_terminal_masked_run_and_authority():
    assert bc_gradients([1] * 6, [0.1] * 6, (2,), masked=(1, 2)) == [0]
    assert bc_gradients([1] * 5, [0.1, 0.1, 0.9, 0.9, 0.9], deaths=(1,)) == []
    assert bc_gradients([1] * 5, [0.1, 0.1, 0.2, 0.4, 0.4], override=[1, 0, 1, 1, 1], pause=[0, 0, 1, 0, 0]) == [0, 3]


def test_bc_fully_masked_terminal_segment_cannot_qualify_successor():
    assert bc_gradients([1] * 6, [0.1] * 6, (2,), masked=(0, 1, 2)) == []
    assert bc_gradients([1] * 6, [0.1, 0.9, 0.9, 0.1, 0.1, 0.1], masked=(0, 1, 2), deaths=(2,)) == []
    assert bc_gradients([1] * 6, [0.1, 0.9, 0.9, 0.1, 0.2, 0.5], masked=(0, 1, 2), deaths=(2,)) == [3, 4]


def test_motor_feedback_credits_only_reviewed_actions_without_area_rise():
    assert bc_gradients([1] * 8, [0.1] * 8, motor=(2, 3, 4)) == [2, 3, 4]
    assert bc_gradients([1] * 8, [0.1] * 8, motor=(2, 3, 4), masked=(3,)) == [2, 4]
    assert bc_gradients([1] * 8, [0.1] * 8, motor=(2, 3, 4), motor_held=(2, 3, 4)) == []
    assert bc_gradients([-1] * 8, [0.1] * 8, motor=(2, 3, 4)) == []


def test_motor_holdout_excludes_area_qualified_bc():
    assert bc_gradients([1] * 5, [0.1, 0.1, 0.2, 0.4, 0.4], motor=(), motor_held=(1, 2)) == [0, 3]


def test_bc_never_imitates_injected_neutral_ticks():
    sources = [2, 4, 2, 4, 2]
    assert bc_gradients([1] * 5, [0.1, 0.1, 0.2, 0.4, 0.4], sources=sources) == [0, 2]
    assert bc_gradients([1] * 5, [0.1] * 5, (3,), sources=sources) == [0, 2]
    assert bc_gradients([1] * 5, [0.1] * 5, motor=(0, 1, 2, 3), sources=sources) == [0, 2]
