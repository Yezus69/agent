import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.configs import load
from couch.learn import overfit, qh, rewards
from couch.memory.replay import Table
from couch.runtime import learner
from couch.student.heads import twohot
from couch.tests.test_rewards import N, attempts_of, chain_map, fill, ledger_of


def test_qh_calibration_fits_deciles_only_on_training_attempts():
    cfg = load("sm64")["manager"]["lambda_prior"]["calibration"]
    q = np.tile(np.arange(10), 20)
    held = np.arange(200) >= 150
    event = q >= 5
    measured = qh.calibration(q, event, held, 3, cfg)
    assert measured["qh_calibrated"] and measured["qh_holdout_attempts"] == 50
    assert measured["qh_logloss_improvement"] > 0.99
    assert not qh.calibration(q, event, held, 2, cfg)["qh_calibrated"]
    event[held] = ~event[held]
    assert not qh.calibration(q, event, held, 3, cfg)["qh_calibrated"]
    assert qh.calibration(np.zeros(200), event, held, 3, cfg)["qh_logloss_improvement"] == 0
    assert not qh.calibration([], [], [], 3, cfg)["qh_calibrated"]


def test_qh_holdout_attempts_never_train_but_remain_successor_candidates(tmp_path):
    replay, snap, ledger = fill(tmp_path / "replay"), chain_map(), ledger_of(tmp_path / "replay")
    at, cfg, rng = attempts_of(tmp_path / "replay"), load("sm64"), np.random.default_rng(0)
    rows = at.rows[:3].copy()
    rows[1]["instance"], rows[0]["successor"] = 5, 5
    batch = rewards.attempt_batch(rows, replay, ledger, snap, cfg, rng, N)
    assert batch is not None and np.array_equal(batch["cands"][0], rows[1]["cands"])
    rows[0]["instance"] = 10
    assert rewards.attempt_batch(rows, replay, ledger, snap, cfg, rng, N) is None


def test_qh_calibration_censors_incomplete_future_window(tmp_path):
    cfg = load("sm64")
    rows = Table.open(tmp_path, "attempts", "w")
    for instance, t in ((5, 100), (10, 30000)):
        rows.append(instance=instance, t_start=t, t_end=t + 50)
    replay = SimpleNamespace(m=dict(pre_pca=np.zeros(31000)), __len__=lambda: 31000)

    class Replay:
        m = replay.m

        def __len__(self):
            return 31000

    trainer = SimpleNamespace(
        cfg=cfg,
        lc=cfg["learn"],
        replay=Replay(),
        lambda_prior=0.5,
        providers=dict(qh_calibration=lambda: (rows.rows, SimpleNamespace(events=lambda kind: []), object())),
    )
    result = qh.measure(trainer)
    assert result["qh_holdout_attempts"] == 1 and result["qh_root_events"] == 0
    assert not result["qh_calibrated"] and trainer.lambda_prior == 1


def test_qh_measure_rebuilds_boundaries_and_publishes_only_measured_prior(tmp_path, monkeypatch):
    cfg, calls = load("sm64"), []
    cfg["runtime"]["tick_hz"] = 1
    rows = Table.open(tmp_path, "attempts", "w")
    for instance in range(1, 51):
        goal = np.zeros(945, np.float16)
        goal[0] = instance % 2
        rows.append(instance=instance, t_start=instance * 2000, t_end=instance * 2000 + 50, encoder_inputs=goal)

    class Replay:
        m, hz = dict(pre_pca=np.zeros(105000)), np.ones((1, 5120), np.float32)

        def __len__(self):
            return 105000

    def window(replay, t, bi):
        d = dict(t=np.arange(t - bi + 1, t + 1), a=np.zeros((bi, 1)), hz0=np.zeros_like(replay.hz[0]))
        calls.append(d)
        return d

    def mgr(hz, desc, lt, flags, goal):
        logits = twohot(goal[..., 0]).clamp_min(1e-10).log()
        return logits, logits, None, None

    ledger = SimpleNamespace(
        events=lambda kind: [dict(t=t * 2000 + 100) for t in range(1, 51, 2)],
        tokens_batch=lambda t: (np.zeros((len(t), 8, 520)), np.zeros((len(t), 8))),
    )
    snap = SimpleNamespace(desc=lambda nodes, _: np.zeros((len(nodes), 256)))
    trainer = SimpleNamespace(
        cfg=cfg,
        lc=cfg["learn"],
        replay=Replay(),
        lambda_prior=1,
        device=torch.device("cpu"),
        providers=dict(qh_calibration=lambda: (rows.rows, ledger, snap)),
        student=SimpleNamespace(mgr=mgr, ledger=lambda li, lm: torch.zeros(len(li), 256), goal=lambda x: x),
        burnin=lambda parts, graph=True: dict(hz=torch.zeros(len(parts[0][0]["t"]), 64, 5120)),
    )
    monkeypatch.setattr(rewards, "window", window)
    result = qh.measure(trainer)
    assert result["qh_calibrated"] and trainer.lambda_prior == 0.5 and result["qh_holdout_attempts"] == 10
    assert len(calls) == 50 and all(not d["hz0"].any() and len(d["t"]) == 64 for d in calls)


def test_overfit_cap_uses_sustained_ratios_and_recovers_with_hysteresis():
    cfg = load("sm64")["learn"]["overfit"]
    state = overfit.advance({}, 1.6, 0, cfg, 1 / 6)
    state = overfit.advance(state, 1.6, 299, cfg, 1 / 6)
    assert state["overfit_rate_factor"] == 1
    state = overfit.advance(state, 1.6, 300, cfg, 1 / 6)
    assert state["overfit_rate_factor"] == 0.5
    for t in (600, 900, 1200):
        state = overfit.advance(state, 1.6, t, cfg, 1 / 6)
    assert state["overfit_rate_factor"] == 1 / 6
    state = overfit.advance(state, 1.1, 1201, cfg, 1 / 6)
    state = overfit.advance(state, 1.1, 1800, cfg, 1 / 6)
    assert state["overfit_rate_factor"] == 1 / 6
    state = overfit.advance(state, 1.1, 1801, cfg, 1 / 6)
    assert state["overfit_rate_factor"] == pytest.approx(1.25 / 6)
    for ratio in (None, float("nan"), 1.3):
        state = overfit.advance(state, ratio, 1900, cfg, 1 / 6)
        assert state["overfit_high_since"] is None and state["overfit_low_since"] is None


def test_overfit_compares_recent_training_and_holdout_in_one_slice(monkeypatch):
    cfg, calls = load("sm64"), []

    class Replay:
        def __len__(self):
            return 40000

        def sample_windows(self, B, T, burnin, rng, **kwargs):
            calls.append(kwargs)
            value = 2.0 if kwargs["holdout"] else 1.0
            return dict(F=torch.full((B, T + burnin, 1, 128), value), c=torch.zeros(B, T + burnin, 192))

    def posterior(trainer, win):
        return win["F"][:, trainer.lc["burnin"] :, 0], win

    trainer = SimpleNamespace(
        lc=cfg["learn"],
        cfg=cfg,
        metrics={},
        device=torch.device("cpu"),
        replay=Replay(),
        rng=np.random.default_rng(0),
        sw=dict(recent_s=1800, holdout_s=120, tick_hz=10),
        student=SimpleNamespace(
            aux=lambda x: x, decoder=lambda x: (torch.zeros_like(x)[:, None], torch.zeros(len(x), 192))
        ),
    )
    monkeypatch.setattr(overfit, "posterior", posterior)
    metrics = overfit.measure(trainer)
    assert metrics["overfit_ratio"] == 4 and metrics["pred_train"] == 128
    assert all(c["recent_frac"] == 1 and c["recent_s"] == 1680 and c["holdout_s"] == 120 for c in calls)
    assert [c["holdout"] for c in calls] == [False, True]


def test_overfit_real_sampler_keeps_targets_in_disjoint_parts_of_recent_slice():
    from couch.memory.replay import Replay

    replay = Replay.__new__(Replay)
    replay.mode, replay.n = "w", 40000
    replay.m = dict(t=np.arange(replay.n), pre_pca=np.zeros(replay.n, np.uint8))
    replay.hz = np.zeros((replay.n // 16, 5120), np.float16)
    replay.hz_valid = np.ones(replay.n // 16, np.uint8)
    for held in (False, True):
        win = replay.sample_windows(
            512, 65, 64, np.random.default_rng(3), recent_s=1680, holdout_s=120, recent_frac=1, holdout=held
        )
        targets = win["t"][:, 64:]
        lower, upper = (38800, 40000) if held else (22000, 38800)
        assert targets.min() >= lower and targets.max() < upper


def test_runtime_publishes_rollback_once_during_freeze_and_applies_rate_cap(tmp_path, monkeypatch):
    cfg, stop, blobs = load("sm64"), tmp_path / "STOP", []
    trainer = SimpleNamespace(
        cfg=cfg,
        lc=cfg["learn"],
        step=7,
        replay=[],
        idm_steps=0,
        idm_armed=False,
        idm_count=np.zeros(1),
        f_star=-1,
        counters=dict(full_updates=7, idm_only_updates=0),
        metrics=dict(overfit_rate_factor=1 / 6),
        approved=SimpleNamespace(sidecar=dict(step=5), blocked=False, restores=0),
        update=lambda: {},
        publish_blob=lambda: pytest.fail("ordinary publish during freeze"),
    )

    def update(trainer, now, tick):
        stop.touch()
        return "approved rollback blob", dict(step=5)

    checkpoints = SimpleNamespace(update=update, publish_allowed=lambda now: False)
    monkeypatch.setattr(learner, "ready", lambda replay, cfg: True)
    monkeypatch.setattr(learner, "write_blob", lambda blob, side, root: blobs.append((blob, side)))
    monkeypatch.setattr(learner.time, "time", lambda: 2000)
    assert learner.run(trainer, tmp_path / "pub", stop_file=stop, t0=1, checkpoints=checkpoints) == 7
    assert blobs == [("approved rollback blob", dict(step=5))]
    assert json.loads((tmp_path / "learner_stats.json").read_text())["rate_cap"] == 0.5
