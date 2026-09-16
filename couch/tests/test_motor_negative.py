import os

import numpy as np
import pytest
import torch

from couch.learn import motor
from couch.memory.replay import LEDGER_KIND, SCRIPTED_SOURCE, TABLES
from couch.tests.test_motor_feedback import recording as recording
from couch.tests.test_trainer import GROUPS, gsum, zero_grads
from couch.tests.test_trainer import trainer as trainer


def test_negative_episode_split_keeps_original_review_ordinals(recording):
    replay, clips, ledger, cfg = recording
    clips["within"] = [1, -1, 0, -2, -1]
    assert motor.episodes(replay, clips, ledger, cfg) == [(100, 106, 1)]
    assert motor.episodes(replay, clips, ledger, cfg, within=-1) == [(110, 116, 1)]
    assert motor.episodes(replay, clips, ledger, cfg, True, -1) == [(140, 146, 1)]
    replay.m["scripted_source"][:] = SCRIPTED_SOURCE.index("none")
    replay.m["override_mask"][:] = 0
    replay.m["motor_trial"] = np.ones(300, np.uint8)
    assert motor.episodes(replay, clips, ledger, cfg, within=-1) == [(110, 116, 1)]
    replay.m["motor_trial"][112] = 0
    assert motor.episodes(replay, clips, ledger, cfg, within=-1) == []


@pytest.mark.parametrize(
    "problem",
    [
        "same",
        "unknown",
        "positive",
        "damage",
        "death",
        "damage_unknown",
        "goal",
        "reset",
        "life_lost",
        "lag",
        "nocontrol",
        "pre_pca",
        "ambiguous",
        "exposure",
        "injected",
        "servo",
        "authority",
        "future",
    ],
)
def test_negative_episode_preserves_exact_review_and_exposure_guards(recording, problem):
    replay, clips, ledger, cfg = recording
    clips = clips[:1]
    clips["within"] = -1
    if problem in ("same", "unknown", "positive"):
        clips["within"] = {"same": 0, "unknown": -2, "positive": 1}[problem]
    elif problem in ("damage", "death", "damage_unknown"):
        clips["damage"] = {"damage": 1, "death": 2, "damage_unknown": -1}[problem]
    elif problem == "goal":
        replay.m["goal_instance_id"][106] = 2
    elif problem in ("reset", "life_lost"):
        ledger = np.zeros(1, TABLES["ledger"])
        ledger["kind"], ledger["t"] = LEDGER_KIND.index(problem), 103
    elif problem in ("lag", "nocontrol", "pre_pca", "ambiguous"):
        replay.m[problem][106] = 1
    elif problem == "exposure":
        replay.m["a_exposure"][106] = [8, 0]
    elif problem in ("injected", "servo"):
        replay.m["scripted_source"][103] = SCRIPTED_SOURCE.index(problem)
    elif problem == "authority":
        replay.m["override_mask"][103] = 0
    elif problem == "future":
        clips["query_t"] = 105
    assert motor.episodes(replay, clips, ledger, cfg, within=-1) == []


def test_negative_sampler_uses_training_episode_only(recording):
    replay, clips, ledger, cfg = recording
    clips["within"] = [0, -1, -2, 0, -1]
    negative = motor.episodes(replay, clips, ledger, cfg, within=-1)
    held = motor.episodes(replay, clips, ledger, cfg, True, -1)
    win = motor.windows(replay, [0, 16, 32, 48], 33)
    before = win["t"].copy()
    motor.mix(win, replay, negative, cfg, np.random.default_rng(1))
    assert np.array_equal(before[2:], win["t"][2:])
    assert motor.labels(win, negative, 16)[:2].any(-1).all()
    assert not motor.labels(win, held, 16)[:2].any()
    assert (win["t"][:, -1] < 270).all()


def loss_inputs(tr, source, rejected=False, held=False, paused=False, invalid=False):
    st, T = tr.student, tr.lc["T"]
    shape, actions = (1, T + 1), (1, T + 1, len(st.sizes))
    keep = torch.arange(T)[None]
    d = dict(
        hz=torch.randn(*shape, 5120, requires_grad=True),
        s_prime=torch.randn(*shape, 512, requires_grad=True),
        p=torch.randn(*shape, 512, requires_grad=True),
        flags=torch.zeros(*shape, 32),
        a=torch.tensor(st.neutral).expand(actions).clone(),
        override_mask=torch.full(actions, source != "none", dtype=torch.bool),
        scripted_source=torch.full(shape, SCRIPTED_SOURCE.index(source), dtype=torch.uint8),
        pause_mask=torch.full(actions, paused, dtype=torch.bool),
        mu_logprob=torch.zeros(actions),
        next_logits=torch.zeros(*shape, 32),
        nmask=torch.ones(*shape, 32, dtype=torch.bool),
        plan_valid=torch.ones(shape, dtype=torch.bool),
        dijkstra_next=torch.zeros(shape, dtype=torch.long),
        dijkstra_dist=torch.zeros(shape),
        dist=torch.zeros(shape),
        goal_instance_id=torch.ones(shape, dtype=torch.long),
        seg_id=torch.zeros(shape, dtype=torch.long),
        completion=torch.ones(shape, dtype=torch.bool),
        local_valid=torch.full(shape, not invalid, dtype=torch.bool),
        critic_weight=torch.ones(shape),
        phi=torch.linspace(0, 1, T + 1)[None],
        motor_positive=torch.zeros(shape, dtype=torch.bool),
        motor_negative=torch.full(shape, not rejected, dtype=torch.bool),
        motor_holdout=torch.full(shape, held, dtype=torch.bool),
        keep=keep,
        nxt=keep + 1,
        r=torch.zeros(1, T),
        disc=torch.full((1, T), tr.cfg["rewards"]["gamma_L"]),
        cont=torch.ones(1, T),
        valid=torch.ones(1, T, dtype=torch.bool),
        seg_end=keep == T - 1,
        S=torch.tensor(1.0),
    )
    if rejected:
        d["completion"].zero_()
        d["phi"].zero_()
    d = {k: v.to(tr.device) for k, v in d.items()}
    goal = torch.randn(*shape, 945, device=tr.device)
    d["gctx"] = st.goal(goal)
    with torch.no_grad():
        x = torch.cat([d["hz"], d["s_prime"], d["p"], d["gctx"], d["flags"]], -1)
        logits = st.actor(x)
        d["a"] = torch.stack([v.argmax(-1) for v in logits], -1)
        if source == "none":
            d["mu_logprob"] = st.logprob(logits, d["a"], d["pause_mask"]).detach().clone()
    return d, goal


@pytest.mark.parametrize("source", ["none", "macro", "mixed"])
def test_actual_negative_loss_reduces_executed_likelihood_with_actor_ownership(
    trainer, monkeypatch, source, record_property
):
    st = trainer.student
    monkeypatch.setitem(trainer.lc["bc"], "motor_feedback", True)
    monkeypatch.setitem(trainer.lc["bc"], "motor_negative_weight", 0.25)
    monkeypatch.setitem(trainer.lc["bc"], "held_gain", False)
    torch.manual_seed(22)
    d, goal = loss_inputs(trainer, source)
    before_mu = d["mu_logprob"].clone()
    saved = {k: v.detach().clone() for k, v in st.state_dict().items() if k.startswith(("actor.", "goal."))}
    st.zero_grad(set_to_none=True)
    trainer.assessor.zero_grad(set_to_none=True)
    out = trainer.ac(d)
    assert out["bc_ticks"] == 0 and out["motor_negative_ticks"] == trainer.lc["T"]
    assert out["bc"] < 0 and 0 < out["motor_negative_rho"] <= 1
    if source == "none":
        torch.testing.assert_close(out["motor_negative_rho"], torch.ones(()))
        assert out["motor_negative_student_ticks"] == trainer.lc["T"]
    else:
        assert out["motor_negative_scripted_ticks"] == trainer.lc["T"]
    try:
        out["bc"].backward()
        assert gsum(trainer.groups["ACTOR"]) > 0 and gsum(st.goal.parameters()) > 0
        assert all(zero_grads(trainer.groups[k]) for k in GROUPS if k != "ACTOR")
        assert all(d[k].grad is None for k in ("hz", "s_prime", "p"))
        torch.testing.assert_close(d["mu_logprob"], before_mu, rtol=0, atol=0)
        with torch.no_grad():
            x = torch.cat([d["hz"], d["s_prime"], d["p"], st.goal(goal), d["flags"]], -1)
            before = st.logprob(st.actor(x), d["a"], d["pause_mask"])[:, : trainer.lc["T"]].sum(-1).mean()
        torch.optim.SGD(trainer.groups["ACTOR"], lr=0.02).step()
        with torch.no_grad():
            x = torch.cat([d["hz"], d["s_prime"], d["p"], st.goal(goal), d["flags"]], -1)
            after = st.logprob(st.actor(x), d["a"], d["pause_mask"])[:, : trainer.lc["T"]].sum(-1).mean()
        assert after < before
        record_property("source", source)
        record_property("before_joint_logp", float(before))
        record_property("after_joint_logp", float(after))
        record_property("importance_weight", float(out["motor_negative_rho"]))
        record_property("actor_gradient_l1", gsum(trainer.groups["ACTOR"]))
        record_property("goal_gradient_l1", gsum(st.goal.parameters()))
    finally:
        st.load_state_dict(saved, strict=False)
        st.zero_grad(set_to_none=True)


@pytest.mark.parametrize("case", ["rejected", "held", "paused", "invalid", "injected", "servo"])
def test_actual_negative_loss_has_no_credit_for_excluded_samples(trainer, monkeypatch, case):
    monkeypatch.setitem(trainer.lc["bc"], "motor_feedback", True)
    monkeypatch.setitem(trainer.lc["bc"], "motor_negative_weight", 0.25)
    monkeypatch.setitem(trainer.lc["bc"], "held_gain", False)
    source = case if case in ("injected", "servo") else "none"
    d, _ = loss_inputs(trainer, source, **({case: True} if case in ("rejected", "held", "paused", "invalid") else {}))
    trainer.student.zero_grad(set_to_none=True)
    out = trainer.ac(d)
    assert out["motor_negative_ticks"] == 0
    if source == "servo":
        d["completion"].zero_()
        d["phi"].zero_()
        out = trainer.ac(d)
    out["bc"].backward()
    assert zero_grads(trainer.groups["ACTOR"])


def test_clipped_importance_weight_does_not_rewrite_behavior_probabilities(trainer, monkeypatch):
    monkeypatch.setitem(trainer.lc["bc"], "motor_feedback", True)
    monkeypatch.setitem(trainer.lc["bc"], "motor_negative_weight", 0.25)
    monkeypatch.setitem(trainer.lc["bc"], "held_gain", False)
    d, _ = loss_inputs(trainer, "none")
    d["a"][..., 0] = (d["a"][..., 0] + 1) % trainer.student.sizes[0]
    with torch.no_grad():
        x = torch.cat([d["hz"], d["s_prime"], d["p"], d["gctx"], d["flags"]], -1)
        d["mu_logprob"] = trainer.student.logprob(trainer.student.actor(x), d["a"], d["pause_mask"])
    d["mu_logprob"][..., 0] += np.log(2)
    assert (d["mu_logprob"] <= 0).all()
    mu = d["mu_logprob"].clone()
    out = trainer.ac(d)
    torch.testing.assert_close(out["motor_negative_rho"], torch.tensor(0.5), atol=1e-6, rtol=0)
    torch.testing.assert_close(d["mu_logprob"], mu, rtol=0, atol=0)


def test_live_provider_carries_negative_masks_sampler_and_denominators(recording, tmp_path, monkeypatch):
    from couch.memory.replay import Table
    from couch.runtime import learner

    replay, clips, _, cfg = recording
    cfg["learn"]["bc"].update(motor_feedback=True, motor_negative_weight=0.25)
    clips["within"] = [1, -1, 0, -2, -1]
    Table.open(tmp_path / "replay", "ledger", "w")
    table = Table.open(tmp_path / "replay", "clip_labels", "w")
    for row in clips:
        table.append(**{k: row[k] for k in clips.dtype.names})
    monkeypatch.setattr(learner, "labels", lambda *args, **kwargs: {})
    providers = learner.providers(tmp_path, cfg, replay, np.random.default_rng(1))
    win = {k: v[None] for k, v in replay.m.items()}
    labels = providers["labels"](win, None, burnin=90, train=False)
    assert np.flatnonzero(labels["motor_positive"][0]).tolist() == list(range(10, 16))
    assert np.flatnonzero(labels["motor_negative"][0]).tolist() == list(range(20, 26))
    assert np.flatnonzero(labels["motor_holdout"][0]).tolist() == list(range(50, 56))
    counts = providers["motor_counts"]()
    assert counts["motor_negative_train_ticks"] == counts["motor_negative_holdout_ticks"] == 6
    assert counts["motor_negative_train_episodes"] == counts["motor_negative_holdout_episodes"] == 1
    seen = []
    monkeypatch.setattr(motor, "mix", lambda win, replay, episodes, cfg, draw: seen.extend(episodes))
    providers["motor_mix"]({}, np.random.default_rng(2))
    assert seen == [(100, 106, 1), (110, 116, 1)]


@pytest.mark.skipif(os.environ.get("CUDA_VISIBLE_DEVICES") != "2", reason="requires explicit isolated PCI2")
def test_motor_negative_actual_ac_graph_matches_eager(trainer):
    from couch.assessor.psi_kappa import Assessor
    from couch.learn.trainer import Trainer
    from couch.student.model import Student
    from couch.tests.test_trainer import C, P, R, cfg_small, m0

    assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
    print(dict(visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(0)))
    dev, cfg = torch.device("cuda:0"), cfg_small()
    torch.cuda.set_device(dev)
    cfg["learn"]["bc"].update(motor_feedback=True, motor_negative_weight=0.25, held_gain=False)
    torch.manual_seed(33)
    st = Student(P, R, C, m0.FACTORS, cfg["student"]).to(dev)
    tr = Trainer(st, Assessor(d=32, blocks=1, heads=4).to(dev), trainer.replay, cfg, dev, None, graph=True)
    d, goal = loss_inputs(tr, "none")
    for key in ("hz", "s_prime", "p"):
        d[key].retain_grad()
    with torch.autocast("cuda", torch.bfloat16):
        eager = tr.ac(d)
    eager["bc"].backward()
    expected = {name: p.grad.clone() for name, p in st.named_parameters() if p.grad is not None}
    st.zero_grad(set_to_none=True)
    d["gctx"] = st.goal(goal)
    with torch.autocast("cuda", torch.bfloat16):
        actual = tr.graphed("ac", tr.ac, tr.params, d)
    actual["bc"].backward()
    assert actual["motor_negative_student_ticks"] == cfg["learn"]["T"]
    torch.testing.assert_close(actual["bc"], eager["bc"], rtol=0.03, atol=1e-5)
    for name, p in st.named_parameters():
        if name in expected:
            torch.testing.assert_close(p.grad, expected[name], rtol=0.03, atol=1e-5)
    assert gsum(tr.groups["ACTOR"]) > 0 and gsum(st.goal.parameters()) > 0
    assert all(zero_grads(tr.groups[k]) for k in GROUPS if k != "ACTOR")
    assert all(d[k].grad is None or not d[k].grad.any() for k in ("hz", "s_prime", "p"))
