from types import SimpleNamespace

import numpy as np
import torch

from couch.learn import trainer as module
from couch.learn.trainer import Trainer


def test_sample_preserves_skill_source_after_pin(monkeypatch):
    def replay(value):
        return SimpleNamespace(
            sample_windows=lambda *args, **kwargs: dict(goal_instance_id=np.ones((1, 3), np.int64)),
            goal_inputs=lambda ids: np.full((*ids.shape, 1), value, np.float32),
        )

    def providers():
        return dict(
            labels=lambda *args: {},
            attempts=lambda: None,
            labeled=lambda: None,
            hud=lambda: None,
            skill=lambda: (dict(goal_instance_id=np.ones((1, 3), np.int64)), {}),
        )

    t = Trainer.__new__(Trainer)
    t.lc = dict(B=1, T=1, T_extra=1, burnin=1, bc={}, skill_batch=dict(burnin=1))
    t.cfg = dict(perception=dict(idm=dict(stream_B=1)), student=dict(planner=dict(loops_train_max=1)))
    t.replay, t.providers = replay(1), providers()
    t.rehearsal = [dict(replay=replay(2), providers=providers())]
    t.rehearsal_counts, t.rehearsal_period, t.n_sampled = [0], 3, 0
    t.rng, t.sw, t.version = np.random.default_rng(0), {}, None
    t.stream, t.device = None, torch.device("cpu")
    t.rows = lambda win, lab: dict(seg_id=np.zeros((1, 2), np.int64))
    monkeypatch.setattr(module, "idm_pairs", lambda *args: None)
    original = t.replay, t.providers
    for expected in (False, False, True, False):
        batch = t.sample()
        assert batch["kb"]["historical"] is expected
        assert bool((batch["kb"]["g"] == (2 if expected else 1)).all())
        assert (t.replay, t.providers) == original


def test_historical_skill_uses_unit_scale_despite_current_schema_collision():
    torch.manual_seed(4)
    actor, goal = torch.nn.Linear(5, 2), torch.nn.Linear(1, 1, bias=False)
    t = SimpleNamespace(
        student=SimpleNamespace(
            goal=goal,
            actor=actor,
            logprob=lambda logits, actions, pause: logits.log_softmax(-1).gather(-1, actions),
            n_loop=1,
        ),
        lc=dict(skill_batch=dict(burnin=1)),
        skill_scale={7: 2.0},
        burnin=lambda parts: dict(hz=parts[0][0]["hz"], s_prime=parts[0][0]["s_prime"]),
        plan=lambda *args: (torch.ones(1, 2, 1), None, None),
    )
    d = dict(
        hz=torch.ones(1, 3, 1),
        s_prime=torch.ones(1, 3, 1),
        flags=torch.ones(1, 3, 1),
        a=torch.zeros(1, 3, 1, dtype=torch.long),
        pause_mask=torch.zeros(1, 3, 1, dtype=torch.bool),
        cons_valid=torch.tensor([[True, False]]),
        schema_id=torch.full((1, 2), 7),
    )
    k = dict(d=d, lab={}, g=torch.ones(1, 2, 1))
    weights = tuple(actor.parameters()) + tuple(goal.parameters())
    historical = Trainer.skill(t, dict(k, historical=True))["cons"]
    historical_grad = torch.autograd.grad(historical, weights)
    current = Trainer.skill(t, dict(k, historical=False))["cons"]
    current_grad = torch.autograd.grad(current, weights)
    assert historical > 0 and any(bool(g.abs().sum()) for g in historical_grad)
    torch.testing.assert_close(current, historical * 2)
    for a, b in zip(current_grad, historical_grad, strict=True):
        torch.testing.assert_close(a, b * 2)
    t.skill_scale = {}
    baseline = Trainer.skill(t, k)["cons"]
    torch.testing.assert_close(historical, baseline)
