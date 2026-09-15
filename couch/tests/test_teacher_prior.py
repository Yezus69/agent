import numpy as np
import pytest
import torch

from couch.learn import motor
from couch.memory.replay import LEDGER_KIND, SCRIPTED_SOURCE, TABLES
from couch.tests.test_motor_feedback import recording as recording
from couch.tests.test_motor_negative import loss_inputs
from couch.tests.test_trainer import GROUPS, gsum, zero_grads
from couch.tests.test_trainer import trainer as trainer


def test_prior_uses_reviewed_teacher_only_and_original_holdout(recording):
    replay, clips, ledger, cfg = recording
    clips["within"] = [0, -2, 1, -1, 0]
    assert motor.priors(replay, clips, ledger, cfg) == [(100, 106, 1), (110, 116, 1)]
    assert motor.priors(replay, clips, ledger, cfg, True) == [(140, 146, 1)]
    assert motor.episodes(replay, clips, ledger, cfg) == [(120, 126, 1)]
    assert motor.episodes(replay, clips, ledger, cfg, within=-1) == [(130, 136, 1)]
    assert motor.priors(replay, None, ledger, cfg) == []
    replay.m["scripted_source"][110:116] = SCRIPTED_SOURCE.index("none")
    replay.m["override_mask"][110:116] = 0
    replay.m["motor_trial"] = np.ones(300, np.uint8)
    assert motor.priors(replay, clips, ledger, cfg) == [(100, 106, 1)]


@pytest.mark.parametrize(
    "problem",
    [
        "negative",
        "damage",
        "death",
        "damage_unknown",
        "reset",
        "life_lost",
        "lag",
        "nocontrol",
        "pre_pca",
        "ambiguous",
        "exposure",
        "injected",
        "servo",
        "mixed",
        "authority",
        "goal",
        "future",
        "unreviewed",
        "duplicate_negative",
        "held_overlap",
    ],
)
def test_prior_preserves_vetoes(recording, problem):
    replay, clips, ledger, cfg = recording
    clips["within"] = 0
    if problem == "held_overlap":
        clips[4]["t_start"], clips[4]["t_end"] = 102, 108
        clips[1:4]["within"] = 1
    else:
        clips = clips[:1]
    if problem in ("negative", "unreviewed"):
        clips["within"] = -1 if problem == "negative" else 0
        if problem == "unreviewed":
            clips["kind"] = 1
    elif problem in ("damage", "death", "damage_unknown"):
        clips["damage"] = {"damage": 1, "death": 2, "damage_unknown": -1}[problem]
    elif problem in ("reset", "life_lost"):
        ledger = np.zeros(1, TABLES["ledger"])
        ledger["kind"], ledger["t"] = LEDGER_KIND.index(problem), 106
    elif problem in ("lag", "nocontrol", "pre_pca", "ambiguous"):
        replay.m[problem][106] = 1
    elif problem == "exposure":
        replay.m["a_exposure"][106] = [8, 0]
    elif problem in ("injected", "servo", "mixed"):
        replay.m["scripted_source"][103] = SCRIPTED_SOURCE.index(problem)
    elif problem == "authority":
        replay.m["override_mask"][103] = 0
    elif problem == "goal":
        replay.m["goal_instance_id"][106] = 0
    elif problem == "future":
        clips["query_t"] = 105
    elif problem == "duplicate_negative":
        clips = np.concatenate([clips, clips.copy()])
        clips[1]["within"] = -1
    assert motor.priors(replay, clips, ledger, cfg) == []


def test_prior_provider_has_separate_masks_counts_and_sampler(recording, tmp_path, monkeypatch):
    from couch.memory.replay import Table
    from couch.runtime import learner

    replay, clips, _, cfg = recording
    cfg["learn"]["bc"].update(motor_feedback=True, motor_negative_weight=0.25, motor_prior_weight=0.1)
    clips["within"] = [0, -2, 1, -1, 0]
    Table.open(tmp_path / "replay", "ledger", "w")
    table = Table.open(tmp_path / "replay", "clip_labels", "w")
    for row in clips:
        table.append(**{k: row[k] for k in clips.dtype.names})
    monkeypatch.setattr(learner, "labels", lambda *args: {})
    providers = learner.providers(tmp_path, cfg, replay, np.random.default_rng(1))
    win = {k: v[None] for k, v in replay.m.items()}
    labels = providers["labels"](win, None, burnin=90, train=False)
    assert np.flatnonzero(labels["motor_prior"][0]).tolist() == list(range(10, 16)) + list(range(20, 26))
    assert np.flatnonzero(labels["motor_positive"][0]).tolist() == list(range(30, 36))
    assert np.flatnonzero(labels["motor_negative"][0]).tolist() == list(range(40, 46))
    assert np.flatnonzero(labels["motor_holdout"][0]).tolist() == list(range(50, 56))
    counts = providers["motor_counts"]()
    assert counts["motor_prior_train_ticks"] == 12 and counts["motor_prior_holdout_ticks"] == 6
    seen = []
    monkeypatch.setattr(motor, "mix", lambda win, replay, episodes, cfg, draw: seen.extend(episodes))
    providers["motor_mix"]({}, np.random.default_rng(2))
    assert seen == [(120, 126, 1), (130, 136, 1), (100, 106, 1), (110, 116, 1)]
    cfg["learn"]["bc"]["motor_prior_weight"] = 0
    assert "motor_prior" not in providers["labels"](win, None, burnin=90, train=False)
    assert providers["motor_counts"]()["motor_prior_train_ticks"] == 0


def prior_inputs(trainer, monkeypatch, source="macro"):
    monkeypatch.setitem(trainer.lc["bc"], "motor_feedback", True)
    monkeypatch.setitem(trainer.lc["bc"], "motor_negative_weight", 0.25)
    monkeypatch.setitem(trainer.lc["bc"], "motor_prior_weight", 0.1)
    monkeypatch.setitem(trainer.lc["bc"], "held_gain", False)
    d, goal = loss_inputs(trainer, source, rejected=True)
    d["motor_prior"] = torch.ones_like(d["motor_positive"])
    return d, goal


def test_prior_actual_loss_sign_scale_and_gradient_ownership(trainer, monkeypatch, record_property):
    torch.manual_seed(23)
    st = trainer.student
    d, goal = prior_inputs(trainer, monkeypatch)
    mu = d["mu_logprob"].clone()
    saved = {k: v.detach().clone() for k, v in st.state_dict().items() if k.startswith(("actor.", "goal."))}
    st.zero_grad(set_to_none=True)
    trainer.assessor.zero_grad(set_to_none=True)
    try:
        out = trainer.ac(d)
        assert out["bc_ticks"] == 0 and out["motor_bc_ticks"] == 0
        assert out["motor_prior_ticks"] == trainer.lc["T"] and out["bc"] > 0
        strong = dict(d, motor_positive=torch.ones_like(d["motor_positive"]))
        strong_out = trainer.ac(strong)
        torch.testing.assert_close(out["bc"], strong_out["bc"] * 0.1)
        assert strong_out["motor_prior_ticks"] == 0
        out["bc"].backward()
        assert gsum(trainer.groups["ACTOR"]) > 0 and gsum(st.goal.parameters()) > 0
        assert all(zero_grads(trainer.groups[k]) for k in GROUPS if k != "ACTOR")
        assert all(d[k].grad is None for k in ("hz", "s_prime", "p"))
        torch.testing.assert_close(mu, d["mu_logprob"], rtol=0, atol=0)
        with torch.no_grad():
            x = torch.cat([d["hz"], d["s_prime"], d["p"], st.goal(goal), d["flags"]], -1)
            before = st.logprob(st.actor(x), d["a"], d["pause_mask"])[:, : trainer.lc["T"]].sum(-1).mean()
        torch.optim.SGD(trainer.groups["ACTOR"], lr=0.02).step()
        with torch.no_grad():
            x = torch.cat([d["hz"], d["s_prime"], d["p"], st.goal(goal), d["flags"]], -1)
            after = st.logprob(st.actor(x), d["a"], d["pause_mask"])[:, : trainer.lc["T"]].sum(-1).mean()
        assert after > before
        record_property("before_joint_logp", float(before))
        record_property("after_joint_logp", float(after))
    finally:
        st.load_state_dict(saved, strict=False)
        st.zero_grad(set_to_none=True)


def test_prior_does_not_promote_geometric_rise_but_preserves_completion(trainer, monkeypatch):
    d, _ = prior_inputs(trainer, monkeypatch)
    d["phi"] = torch.linspace(0, 1, trainer.lc["T"] + 1, device=trainer.device)[None]
    out = trainer.ac(d)
    assert out["bc_ticks"] == 0 and out["motor_prior_ticks"] == trainer.lc["T"]
    d["completion"].fill_(True)
    out = trainer.ac(d)
    assert out["bc_ticks"] == trainer.lc["T"] and out["motor_prior_ticks"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "held",
        "invalid",
        "collapsed",
        "negative",
        "none",
        "mixed",
        "injected",
        "servo",
        "paused",
        "authority",
        "disabled",
    ],
)
def test_prior_actual_loss_cannot_bypass_exclusion(trainer, monkeypatch, case):
    source = case if case in ("none", "mixed", "injected", "servo") else "macro"
    d, _ = prior_inputs(trainer, monkeypatch, source)
    if case == "held":
        d["motor_holdout"].fill_(True)
    elif case == "invalid":
        d["local_valid"].zero_()
    elif case == "collapsed":
        d["valid"].zero_()
    elif case == "negative":
        d["motor_negative"].fill_(True)
    elif case == "paused":
        d["pause_mask"].fill_(True)
    elif case == "authority":
        d["override_mask"].zero_()
    elif case == "disabled":
        monkeypatch.setitem(trainer.lc["bc"], "motor_prior_weight", 0)
    trainer.student.zero_grad(set_to_none=True)
    out = trainer.ac(d)
    assert out["motor_prior_ticks"] == 0
    if case == "negative":
        assert out["motor_negative_ticks"] == trainer.lc["T"] and out["bc"] < 0
    else:
        out["bc"].backward()
        assert zero_grads(trainer.groups["ACTOR"])
