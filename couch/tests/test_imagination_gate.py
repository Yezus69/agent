from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.learn import gate
from couch.learn.trainer import Trainer
from couch.student.heads import twohot
from couch.student.model import PERCEPTION
from couch.tests.synthetic import providers


def controlled(blind=False, bad_goal=False, bad_reward=False, noise=0.0):
    B, T, bi = 64, 16, 2
    lc = dict(T=T, T_extra=1, burnin=bi, H_max=12)
    lc["imagination"] = dict(
        holdout_windows=B, copy_ratio=0.7, min_H=4, action_sensitivity_max=0.8, event_logloss_margin=0.10
    )
    sign = np.where(np.arange(B) % 2, -1.0, 1.0)[:, None, None]
    frames = sign * np.arange(bi + T + 1)[None, :, None]
    win = {k: frames.copy().astype(np.float32) for k in PERCEPTION}
    win["F"] = frames[..., None].astype(np.float32)
    win.update(
        a=np.broadcast_to(sign, (B, bi + T + 1, 1)).copy().astype(np.int64),
        ambiguous=np.zeros((B, bi + T + 1), bool),
        goal_instance_id=np.ones((B, bi + T + 1), np.int64),
        hz0=np.zeros((B, 2), np.float32),
        start=np.arange(B),
    )
    calls, versions, chunks = [], [], []
    cfg = dict(learn=lc, rewards=dict(gamma_L=0.997, completion=1.0, root_in_local=5.0, death=0.5))

    def labels(w, version):
        versions.append(version)
        x = w["F"][:, bi:, 0, 0]
        return dict(
            completion=x == 6,
            life_lost=np.zeros(x.shape, bool),
            reset=np.zeros(x.shape, bool),
            phi=x,
            phi_next=x + np.sign(x),
            r_root=np.zeros(x.shape),
            mask=np.zeros(x.shape, bool),
        )

    def sample_windows(n, t, burnin, rng, **kwargs):
        calls.append((n, t, burnin, kwargs))
        return win

    def core(x, a, h):
        chunks.append(a.shape[0])
        state = x["F"].flatten(2)
        latent = torch.zeros_like(state)
        return torch.cat([state, latent], -1), None, None, None, state[:, -1] + a[:, -1]

    def r_l(ag):
        h = ag[:, 0]
        value = 0.997 * (h + h.sign()) * (h != 6) - h
        return torch.zeros(len(h), 255) if bad_reward else twohot(value).clamp_min(1e-10).log()

    rssm = SimpleNamespace(
        action_emb=lambda a: a.float(),
        gru=lambda h, z, a: h + (h.sign() if blind else a) + z,
        prior=lambda h: h,
        sample=lambda h, generator: torch.randn(h.shape, generator=generator) * noise,
    )
    student = SimpleNamespace(
        d_h=1,
        wm_core=core,
        rssm=rssm,
        aux=lambda x: x,
        decoder=lambda x: (x[:, :1, None], None),
        goal=lambda x: x,
        d_goal=lambda x: torch.zeros_like(x[:, :1]) if bad_goal else ((x[:, :1] - 6).abs() < 0.1).float() * 40 - 20,
        r_l=r_l,
    )
    trainer = SimpleNamespace(
        student=student,
        lc=lc,
        cfg=cfg,
        device=torch.device("cpu"),
        step=500,
        sw={},
        version=object(),
        providers=dict(labels=labels),
        replay=SimpleNamespace(sample_windows=sample_windows, goal_inputs=lambda ids: np.zeros((*ids.shape, 1))),
    )
    return trainer, win, calls, versions, chunks


def test_controlled_dynamics_opens_gate_without_training_or_completion_reward_leak():
    trainer, win, calls, versions, chunks = controlled()
    before = torch.random.get_rng_state().clone()
    metrics = gate.measure(trainer)
    assert metrics["H_eff"] == 12 and metrics["w_im"] == 1
    assert metrics["action_sensitivity"] == 0
    assert metrics["goal_logloss_margin"] > 0.99 and metrics["reward_logloss_margin"] > 0.1
    assert metrics["imagination_samples"] == [64] * 4 + [32] * 8
    assert calls == [(64, 17, 2, {"holdout": True})] and versions == [trainer.version]
    assert max(chunks) == 8 and torch.equal(torch.random.get_rng_state(), before)
    lab = trainer.providers["labels"](win, trainer.version)
    _, _, r = gate.targets(win, lab, trainer.cfg)
    assert r[0, 3] == -6


def test_accurate_action_blind_dynamics_fails_paired_action_test():
    trainer, *_ = controlled(blind=True, noise=0.001)
    metrics = gate.measure(trainer)
    assert metrics["H_eff"] == 12
    assert metrics["imagination_open_mse"][3] < 0.001
    assert metrics["action_sensitivity"] == 1 and metrics["w_im"] == 0
    assert metrics["imagination_open_mse"] == metrics["imagination_shuffled_mse"]


@pytest.mark.parametrize("failure", ["bad_goal", "bad_reward"])
def test_feature_accuracy_and_action_use_cannot_hide_bad_event_predictions(failure):
    trainer, *_ = controlled(**{failure: True})
    metrics = gate.measure(trainer)
    assert metrics["H_eff"] == 12 and metrics["action_sensitivity"] == 0
    assert metrics["w_im"] == 0
    assert metrics["goal_logloss_margin" if failure == "bad_goal" else "reward_logloss_margin"] < 0


@pytest.mark.parametrize("boundary", ["ambiguous", "goal_instance_id", "life_lost", "reset", "completion"])
def test_gate_never_scores_through_ambiguous_or_segment_boundaries(boundary):
    trainer, win, *_ = controlled()
    lab = trainer.providers["labels"](win, trainer.version)
    if boundary == "ambiguous":
        win[boundary][:, 5] = 1
        end = 2
    elif boundary == "goal_instance_id":
        win[boundary][:, 5:] = 2
        end = 2
    else:
        lab[boundary][:, 3] = 1
        end = 3
    valid, _, _ = gate.targets(win, lab, trainer.cfg)
    assert valid[:, :end].all() and not valid[:, end:].any()


def test_no_completion_evidence_cannot_open_event_gate():
    trainer, win, *_ = controlled()
    win["F"] = -abs(win["F"])
    win["a"][:] = -1
    metrics = gate.measure(trainer)
    assert metrics["goal_base_logloss"] == 0
    assert metrics["goal_logloss_margin"] is None and metrics["w_im"] == 0


def test_duplicate_temporal_windows_cannot_supply_shuffle_evidence():
    trainer, win, *_ = controlled()
    win["start"][:] = 0
    metrics = gate.measure(trainer)
    assert metrics["action_sensitivity"] is None and metrics["w_im"] == 0


@pytest.mark.parametrize("origin", ["mask", "completion", "life_lost", "reset"])
def test_masked_or_terminal_origin_cannot_authorize_imagination(origin):
    trainer, win, *_ = controlled()
    lab = trainer.providers["labels"](win, trainer.version)
    lab[origin][:, 0] = 1
    trainer.providers["labels"] = lambda w, version: lab
    metrics = gate.measure(trainer)
    assert metrics["H_eff"] == 0 and metrics["w_im"] == 0
    assert metrics["imagination_event_samples"] == 0 and metrics["imagination_samples"] == [0] * 12


@pytest.mark.parametrize("endpoint", [False, True])
def test_gate_reward_targets_match_real_training_with_synthetic_provider(endpoint):
    trainer, win, *_ = controlled()
    trainer.cfg["runtime"] = dict(tick_hz=10)
    trainer.lc.update(mixture_recent_min=30, holdout_recent_min=2)
    trainer.gamma, trainer.counters = 0.997, dict(carried_rewards=0)
    win.update(lag=np.zeros_like(win["ambiguous"]), nocontrol=np.zeros_like(win["ambiguous"]))
    win["planner_ids"] = np.zeros((*win["ambiguous"].shape, 32), np.int64)
    rng = np.random.default_rng(0)
    lab = providers(trainer.replay, trainer.cfg, 1, rng)["labels"](win, trainer.version)
    if endpoint:
        lab["phi_next"] = rng.random(lab["phi"].shape, dtype=np.float32)
    expected = Trainer.rows(trainer, win, lab)["r_rl"][:, 1 : trainer.lc["H_max"] + 1]
    actual = gate.targets(win, lab, trainer.cfg)[2]
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_measure_samples_enough_future_for_horizon_and_shifted_potential():
    trainer, win, calls, *_ = controlled()
    trainer.lc["T"] = 6
    sample, labels = trainer.replay.sample_windows, trainer.providers["labels"]

    def shorter(n, t, bi, rng, **kwargs):
        full = sample(n, t, bi, rng, **kwargs)
        return {k: v[:, : bi + t] if v.ndim > 1 and v.shape[1] == 19 else v for k, v in full.items()}

    def shifted(w, version):
        lab = labels(w, version)
        del lab["phi_next"]
        return lab

    trainer.replay.sample_windows, trainer.providers["labels"] = shorter, shifted
    metrics = gate.measure(trainer)
    assert calls == [(64, 14, 2, {"holdout": True})]
    assert metrics["H_eff"] == 12 and metrics["w_im"] == 1
