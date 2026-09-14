import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from couch.configs import load
from couch.learn import recovery
from couch.learn.anchors import host_copy
from couch.learn.trainer import Trainer
from couch.memory.replay import Replay
from couch.student.heads import ActorHead, Critic


class SmallStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = ActorHead([("stick", "grid", 3), ("button", "tap_hold", 1)], 6, 8, 2)
        self.v1, self.v2 = Critic(6, 8, 2, 7), Critic(6, 8, 2, 7)
        self.goal, self.features, self.mgr = nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)
        self.sizes, self.unimix = self.actor.sizes, 0.01
        self.neutral = [1, 0]

    def groups(self):
        return {
            "WM": list(self.features.parameters()),
            "ACTOR": [*self.actor.parameters(), *self.goal.parameters()],
            "CRITIC": [*self.v1.parameters(), *self.v2.parameters()],
            "MGR": list(self.mgr.parameters()),
        }


def equal_state(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_state(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            equal_state(a, b)
    else:
        assert left == right


@pytest.fixture
def trainer(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(18)
    cfg = load()
    cfg["learn"]["plasticity"]["recovery_updates"] = 4
    tr = Trainer(SmallStudent(), nn.Linear(2, 2), [], cfg, "cpu", {}, graph=False)
    for opt in tr.opt.values():
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] = 0.003
            for parameter in group["params"]:
                parameter.grad = torch.full_like(parameter, 0.01)
        opt.step()
        opt.zero_grad(set_to_none=True)
    tr.step = 10000
    tr.approved.accept(tr, 0.0)
    x = torch.randn(512, 6)
    pause = torch.zeros(512, 2, dtype=torch.bool)
    pause[:128, 1] = True
    monkeypatch.setattr(recovery, "sample_inputs", lambda trainer, n, rng: (x[:n], pause[:n]))
    monkeypatch.setattr(
        recovery,
        "anchor_inputs",
        lambda trainer: (x[-64:], pause[-64:], torch.zeros(64, sum(tr.student.sizes))),
    )
    yield tr, x, pause
    tr.pool.shutdown(wait=True)
    torch.set_num_threads(threads)


def test_recovery_needs_trigger_and_heldout_evidence(trainer, monkeypatch):
    tr, _, _ = trainer
    before = host_copy(tr.student.state_dict())
    blob, sidecar = tr.publish_blob()
    assert recovery.monitor(tr) is None
    monkeypatch.setattr(recovery, "anchor_inputs", lambda trainer: None)
    assert not recovery.start(tr, {}, True)
    assert tr.recovery is None and not tr.approved.blocked
    equal_state(tr.student.state_dict(), before)
    current, metadata = tr.publish_blob()
    assert torch.equal(current, blob) and metadata == sidecar


def test_entirely_dormant_layers_reset_heads_and_regain_input_gradients(trainer):
    tr, x, _ = trainer
    with torch.no_grad():
        for layer in (tr.student.actor.trunk[0], tr.student.actor.trunk[3]):
            layer.weight.zero_()
            layer.bias.zero_()
    masks, _ = recovery.plasticity.observe(tr.student, x, tr.lc["plasticity"]["dormant_thresh"])
    assert masks["actor.0"].all() and masks["actor.3"].all()
    tr.approved.accept(tr, 0.0)
    assert recovery.start(tr, masks, False)
    assert tr.metrics["plasticity_reset"] == "head"
    target = (x[:, 0] > 0).long()
    nn.functional.cross_entropy(tr.student.actor(x)[0], target).backward()
    gradient = tr.student.actor.trunk[0].weight.grad
    assert torch.isfinite(gradient).all() and (gradient.abs().sum(-1) > 0).all()


def test_monitor_baseline_is_fixed_at_ten_thousand_and_survives_checkpoint(trainer, monkeypatch):
    tr, _, _ = trainer
    before = host_copy(tr.student.state_dict())
    ranks = iter((10.0, 20.0, 8.0, 7.9))

    def observed(student, x, threshold):
        return {}, dict(
            plasticity_rank=next(ranks),
            plasticity_dormant=0.0,
            plasticity_layers={"actor.0": 0.0},
            plasticity_samples=len(x),
        )

    monkeypatch.setattr(recovery.plasticity, "observe", observed)
    tr.step = 9500
    assert recovery.monitor(tr) is None and tr.plasticity_baseline is None
    assert tr.metrics["plasticity_rank_fraction"] is None
    equal_state(tr.student.state_dict(), before)
    tr.step = 10000
    assert recovery.monitor(tr) is None
    baseline = copy.deepcopy(tr.plasticity_baseline)
    assert baseline == dict(step=10000, rank=20.0, dormant=0.0)
    tr.step = 10500
    assert recovery.monitor(tr) is None and tr.metrics["plasticity_rank_fraction"] == 0.4
    tr.step = 11000
    assert recovery.monitor(tr) == ({}, True)
    assert tr.metrics["plasticity_rank_fraction"] < 0.4 and tr.plasticity_baseline == baseline
    equal_state(tr.student.state_dict(), before)
    saved = host_copy(tr.state_dict())
    tr.plasticity_baseline = None
    tr.load_state_dict(saved)
    assert tr.plasticity_baseline == baseline
    saved.pop("plasticity_baseline")
    tr.load_state_dict(saved)
    assert tr.plasticity_baseline is None
    saved.pop("S")
    with pytest.raises(KeyError, match="S"):
        tr.load_state_dict(saved)


def test_recovery_preserves_published_policy_and_non_target_state(trainer):
    tr, _, _ = trainer
    before = host_copy(tr.state_dict())
    blob, sidecar = tr.publish_blob()
    assert recovery.start(tr, {}, True)
    tr.batch = {"prefetched": True}
    for _ in range(3):
        Trainer.update(tr)
        assert tr.recovery is not None
        current, metadata = tr.publish_blob()
        assert torch.equal(current, blob) and metadata == sidecar
        equal_state(tr.state_dict()["student"], before["student"])
        equal_state(tr.state_dict()["opt"], before["opt"])
        for name in ("features", "goal", "mgr"):
            expected = {k.removeprefix(name + "."): v for k, v in before["student"].items() if k.startswith(name + ".")}
            equal_state(getattr(tr.student, name).state_dict(), expected)
        for name in ("WM", "MGR", "ASSESSOR"):
            equal_state(tr.opt[name].state_dict(), before["opt"][name])
        equal_state(tr.assessor.state_dict(), before["assessor"])
        equal_state(tr.mgr_ema.state_dict(), before["mgr_ema"])
        assert tr.step == before["step"]
    Trainer.update(tr)
    assert tr.recovery is None and not tr.approved.blocked


@pytest.mark.parametrize("failure", ["anchor_drift", "nonfinite_critic"])
def test_failed_repair_restores_parameters_optimizer_moments_and_emas(trainer, monkeypatch, failure):
    tr, x, pause = trainer
    tr.lc["plasticity"]["recovery_updates"] = 1
    for opt in tr.opt.values():
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] = 0.0
    tr.approved.accept(tr, 0.0)
    with torch.no_grad():
        logits = torch.cat(tr.student.actor(x[-64:]), -1)
    monkeypatch.setattr(recovery, "anchor_inputs", lambda trainer: (x[-64:], pause[-64:], logits))
    before = host_copy(tr.state_dict())
    blob, sidecar = tr.publish_blob()
    checks = tr.approved.checks
    tr.anchor_fails = 100
    assert recovery.start(tr, {}, True)
    if failure == "nonfinite_critic":
        with torch.no_grad():
            tr.student.v1[0].weight.fill_(float("nan"))
    tr.batch = {"stale": True}
    Trainer.update(tr)
    assert tr.recovery is None and tr.batch is None
    assert not tr.approved.blocked and tr.approved.checks == checks
    for name in ("student", "assessor", "opt", "v1_ema", "v2_ema", "mgr_ema", "psi_version"):
        equal_state(tr.state_dict()[name], before[name])
    current, metadata = tr.publish_blob()
    assert torch.equal(current, blob) and metadata == sidecar


def test_two_thousand_recovery_updates_distill_then_publish_after_strict_retention(trainer):
    tr, _, _ = trainer
    tr.lc["plasticity"]["recovery_updates"] = 2000
    blob, sidecar = tr.publish_blob()
    goal = host_copy(tr.student.goal.state_dict())
    checks = tr.approved.checks
    assert recovery.start(tr, {}, True)
    baseline = tr.recovery["baseline"]
    first = Trainer.update(tr)["plasticity_loss"]
    for _ in range(1998):
        Trainer.update(tr)
    assert tr.recovery["step"] == 1999 and tr.approved.checks == checks
    current, metadata = tr.publish_blob()
    assert torch.equal(current, blob) and metadata == sidecar
    last = Trainer.update(tr)["plasticity_loss"]
    assert last < first * 0.01
    assert tr.recovery is None and tr.metrics["plasticity_status"] == "accepted"
    assert tr.metrics["plasticity_anchor_kl"] <= 1.02 * baseline + 1e-7
    assert tr.approved.checks == checks + 1 and not tr.approved.blocked
    equal_state(tr.student.goal.state_dict(), goal)
    current, metadata = tr.publish_blob()
    assert not torch.equal(current, blob)
    assert metadata["plasticity_recovery_step"] == 2000 and metadata["plasticity_accepted"]


@pytest.mark.parametrize("corrupted", ["parameter", "optimizer_moment"])
def test_final_optimizer_step_cannot_publish_nonfinite_critic_state(trainer, monkeypatch, corrupted):
    tr, _, _ = trainer
    tr.lc["plasticity"]["recovery_updates"] = 1
    before = host_copy(tr.state_dict())
    step = tr.opt["CRITIC"].step

    def corrupt():
        step()
        parameter = next(tr.student.v1.parameters())
        with torch.no_grad():
            tensor = parameter if corrupted == "parameter" else tr.opt["CRITIC"].state[parameter]["exp_avg"]
            tensor.fill_(float("inf"))

    monkeypatch.setattr(tr.opt["CRITIC"], "step", corrupt)
    assert recovery.start(tr, {}, True)
    result = Trainer.update(tr)
    assert np.isfinite(result["plasticity_loss"])
    assert tr.recovery is None and tr.metrics["plasticity_status"] == "restored"
    assert not tr.approved.blocked
    for key in ("student", "opt", "v1_ema", "v2_ema"):
        equal_state(tr.state_dict()[key], before[key])


def test_loading_checkpoint_cancels_an_in_progress_repair(trainer):
    tr, _, _ = trainer
    checkpoint = host_copy(tr.state_dict())
    blob = tr.publish_blob()[0].clone()
    assert recovery.start(tr, {}, True)
    Trainer.update(tr)
    saved = copy.deepcopy(tr.state_dict())
    for name in ("student", "opt", "v1_ema", "v2_ema"):
        equal_state(saved[name], checkpoint[name])
    tr.load_state_dict(saved)
    assert tr.recovery is None
    for name in ("student", "opt", "v1_ema", "v2_ema"):
        equal_state(tr.state_dict()[name], checkpoint[name])
    assert torch.equal(tr.publish_blob()[0], blob)


def test_resumed_optimizer_steps_cannot_mutate_the_restored_checkpoint(trainer):
    tr, _, _ = trainer
    saved = host_copy(tr.state_dict())
    before = host_copy(saved["opt"])
    tr.load_state_dict(saved)
    optimizer = tr.opt["ACTOR"]
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            parameter.grad = torch.full_like(parameter, 0.25)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    equal_state(saved["opt"], before)


def test_cold_start_idm_cannot_mutate_frozen_recovery_representation(trainer):
    tr, _, _ = trainer
    assert recovery.start(tr, {}, True)
    before = host_copy(tr.student.state_dict())
    assert tr.idm_only_step() is None
    equal_state(tr.student.state_dict(), before)


def replay_inputs(monkeypatch):
    replay = Replay.__new__(Replay)
    replay.mode, replay.n = "w", 4096
    ticks = np.arange(replay.n)
    replay.m = {k: np.zeros(replay.n, np.uint8) for k in ("pre_pca", "nocontrol", "lag")}
    replay.m.update(t=ticks, pause_mask=(ticks % 7 == 0)[:, None], logits=ticks[:, None].astype(np.float32))
    replay.m["pre_pca"][:128] = 1
    replay.m["nocontrol"][512:640] = 1
    replay.m["lag"][1024:1152] = 1
    replay.hz, replay.hz_valid = np.zeros((256, 2), np.float32), np.ones(256, bool)

    def inputs(trainer, win, bi):
        assert not win["pre_pca"].any()
        return torch.as_tensor(win["t"][:, bi:, None]).float()

    monkeypatch.setattr(recovery, "inputs", inputs)
    return SimpleNamespace(
        replay=replay,
        lc=dict(T=64, burnin=64),
        sw=dict(recent_s=1800, holdout_s=120, tick_hz=10),
        cfg=dict(anchors=dict(sample=256)),
        device=torch.device("cpu"),
        step=10000,
        providers={},
    )


def test_recovery_replay_samples_exclude_anchor_holdout_recency_and_masked_ticks(monkeypatch):
    tr = replay_inputs(monkeypatch)
    x, pause = recovery.sample_inputs(tr, 512, np.random.default_rng(42))
    ticks = x[:, 0].long().numpy()
    assert len(ticks) == 512
    assert (ticks % 9 != 0).all() and (ticks < len(tr.replay) - 1200).all()
    assert not tr.replay.m["nocontrol"][ticks].any() and not tr.replay.m["lag"][ticks].any()
    assert torch.equal(pause, torch.as_tensor(tr.replay.m["pause_mask"][ticks]))


def test_retention_anchor_windows_align_with_recorded_logits_and_stay_frozen(monkeypatch):
    tr = replay_inputs(monkeypatch)
    tr.providers["anchors"] = lambda: [(1, tick, 1) for tick in (63, 72, 144, 180, 216, 225, 300, 4068, 4095)]
    x, pause, ref = recovery.anchor_inputs(tr)
    ticks = x[:, 0].long().numpy()
    assert set(ticks) == {216, 225, 4068}
    assert torch.equal(x, ref)
    assert torch.equal(pause, torch.as_tensor(tr.replay.m["pause_mask"][ticks]))
    frozen = [value.clone() for value in (x, pause, ref)]
    tr.replay.m["t"][:] = -1
    tr.replay.m["logits"][:] = -1
    tr.replay.m["pause_mask"][:] ^= True
    for actual, expected in zip((x, pause, ref), frozen, strict=True):
        assert torch.equal(actual, expected)
