from types import SimpleNamespace

import numpy as np
import pytest

from couch.configs import load
from couch.learn import motor
from couch.memory.replay import LEDGER_KIND, SCRIPTED_SOURCE, TABLES


@pytest.fixture
def recording():
    cfg = load("sm64")
    cfg["learn"].update(B=4, T=16, T_extra=1, burnin=16, holdout_recent_min=0.05)
    m = dict(
        t=np.arange(300),
        goal_instance_id=np.ones(300, np.int64),
        pre_pca=np.zeros(300, bool),
        ambiguous=np.zeros(300, bool),
        lag=np.zeros(300, bool),
        nocontrol=np.zeros(300, bool),
        a=np.tile([7, 0], (300, 1)),
        a_exposure=np.tile([7, 0], (300, 1)),
        scripted_source=np.full(300, SCRIPTED_SOURCE.index("macro")),
        override_mask=np.ones((300, 2), bool),
    )

    class Replay:
        def __len__(self):
            return 300

    replay = Replay()
    replay.m, replay.goals = m, np.ones(2, dtype=[("valid", "u1")])
    replay.hz, replay.hz_valid = np.zeros((32, 2)), np.ones(32, bool)
    clips = np.zeros(5, dtype=TABLES["clip_labels"])
    clips["t_start"], clips["t_end"] = np.arange(100, 150, 10), np.arange(106, 156, 10)
    clips["instance"], clips["kind"], clips["within"], clips["weight"], clips["query_t"] = 1, 2, 1, 1, 200
    return replay, clips, np.zeros(0, dtype=TABLES["ledger"]), cfg


def test_explicit_review_segments_and_episode_holdout(recording):
    replay, clips, ledger, cfg = recording
    train = motor.episodes(replay, clips, ledger, cfg)
    held = motor.episodes(replay, clips, ledger, cfg, True)
    assert train == [(100, 106, 1), (110, 116, 1), (120, 126, 1), (130, 136, 1)]
    assert held == [(140, 146, 1)]
    win = {k: v[None] for k, v in replay.m.items()}
    marked = motor.labels(win, train, 90)
    assert np.flatnonzero(marked[0]).tolist() == [t - 90 for lo, hi, _ in train for t in range(lo, hi)]
    win["goal_instance_id"] = -np.ones_like(win["goal_instance_id"])
    assert not motor.labels(win, train, 90).any()


@pytest.mark.parametrize(
    "problem",
    [
        "live",
        "unknown",
        "same",
        "damage",
        "boundary",
        "reset",
        "death",
        "pre_pca",
        "ambiguous",
        "exposure",
        "servo",
        "authority",
        "future",
    ],
)
def test_motor_feedback_rejects_uncausal_or_unreviewed_credit(recording, problem):
    replay, clips, ledger, cfg = recording
    clips = clips[:1]
    if problem == "live":
        clips["kind"] = 1
    elif problem == "unknown":
        clips["within"] = -2
    elif problem == "same":
        clips["within"] = 0
    elif problem == "damage":
        clips["damage"] = 1
    elif problem == "boundary":
        replay.m["goal_instance_id"][103] = 2
    elif problem in ("reset", "death"):
        ledger = np.zeros(1, dtype=TABLES["ledger"])
        ledger["kind"], ledger["t"] = LEDGER_KIND.index("life_lost" if problem == "death" else problem), 103
    elif problem == "pre_pca":
        replay.m["pre_pca"][104] = True
    elif problem in ("lag", "nocontrol"):
        replay.m[problem][103] = True
    elif problem == "ambiguous":
        replay.m["ambiguous"][106] = True
    elif problem == "exposure":
        replay.m["a_exposure"][106] = [9, 1]
    elif problem == "servo":
        replay.m["scripted_source"][103] = SCRIPTED_SOURCE.index("servo")
    elif problem == "authority":
        replay.m["override_mask"][103] = False
    elif problem == "future":
        clips["query_t"] = 105
    assert motor.episodes(replay, clips, ledger, cfg) == []


def test_feedback_sampler_retains_uniform_windows_and_respects_recency(recording):
    replay, clips, ledger, cfg = recording
    episodes = motor.episodes(replay, clips, ledger, cfg)
    win = motor.windows(replay, [0, 16, 32, 48], 33)
    before = win["t"].copy()
    motor.mix(win, replay, episodes, cfg, np.random.default_rng(1))
    assert np.array_equal(win["t"][2:], before[2:])
    assert motor.labels(win, episodes, 16)[:2].any(-1).all()
    assert (win["t"][:, -1] < 270).all()
    assert (win["start"] % 16 == 0).all()


def test_motor_holdout_measurement_uses_executed_factors_and_pause_mask(recording):
    import torch

    from couch.learn.trainer import Trainer
    from couch.student.model import logprob

    replay, _, _, cfg = recording
    cfg["learn"]["bc"]["motor_feedback"] = True
    replay.m["pause_mask"] = np.tile([False, True], (300, 1))
    replay.m["a"][:, 0] = 0
    logits = torch.tensor([8.0, -8.0, -8.0, 8.0, -8.0])
    trainer = SimpleNamespace(
        lc=cfg["learn"],
        replay=replay,
        metrics={},
        providers={"motor_holdout": lambda: [100, 101]},
        student=SimpleNamespace(sizes=[2, 3], neutral=[1, 0], logprob=lambda x, a, p: logprob(x, a, pause_mask=p)),
        anchor_inputs=lambda ticks: ticks,
        policy_at=lambda ticks: [(logits, 0) for _ in ticks],
    )
    Trainer.motor_eval(trainer)
    assert trainer.metrics["motor_holdout_factors"] == 2
    assert trainer.metrics["motor_holdout_accuracy"] == 1
    assert trainer.metrics["motor_holdout_nll"] < 0.01


def test_student_review_requires_recorded_unoverridden_practice(recording):
    replay, clips, ledger, cfg = recording
    replay.m["scripted_source"][:] = SCRIPTED_SOURCE.index("none")
    replay.m["override_mask"][:] = False
    assert motor.episodes(replay, clips, ledger, cfg) == []
    replay.m["motor_trial"] = np.zeros(300, np.uint8)
    replay.m["motor_trial"][100:106] = 1
    replay.m["motor_trial"][140:146] = 1
    assert motor.episodes(replay, clips, ledger, cfg) == [(100, 106, 1)]
    assert motor.episodes(replay, clips, ledger, cfg, True) == [(140, 146, 1)]
    replay.m["override_mask"][103, 0] = True
    assert motor.episodes(replay, clips, ledger, cfg) == []


def test_student_holdout_includes_unoverridden_unpaused_factors(recording):
    import torch

    from couch.learn.trainer import Trainer
    from couch.student.model import logprob

    replay, _, _, cfg = recording
    cfg["learn"]["bc"]["motor_feedback"] = True
    replay.m["pause_mask"] = np.tile([False, True], (300, 1))
    replay.m["a"][:, 0] = 0
    replay.m["override_mask"][:] = False
    replay.m["scripted_source"][:] = SCRIPTED_SOURCE.index("none")
    logits = torch.tensor([8.0, -8.0, -8.0, 8.0, -8.0])
    trainer = SimpleNamespace(
        lc=cfg["learn"],
        replay=replay,
        metrics={},
        providers={"motor_holdout": lambda: [100, 101]},
        student=SimpleNamespace(sizes=[2, 3], neutral=[1, 0], logprob=lambda x, a, p: logprob(x, a, pause_mask=p)),
        anchor_inputs=lambda ticks: ticks,
        policy_at=lambda ticks: [(logits, 0) for _ in ticks],
    )
    Trainer.motor_eval(trainer)
    assert trainer.metrics["motor_holdout_factors"] == 2
    assert trainer.metrics["motor_holdout_accuracy"] == 1
    assert trainer.metrics["motor_holdout_nll"] < 0.01
