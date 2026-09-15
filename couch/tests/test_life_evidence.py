import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.configs import load
from couch.learn import motor, rewards
from couch.learn.life_evidence import SourceEvidence, flags
from couch.learn.trainer import Trainer, bce
from couch.memory.ledger import Ledger
from couch.memory.replay import GOAL, LEDGER_KIND, SCRIPTED_SOURCE, TABLES
from couch.runtime import learner
from couch.teacher.guards import OUTCOME


def prepared(tmp_path, monkeypatch, enabled=True):
    cfg = load("sm64")
    cfg["learn"]["independent_life_evidence"] = enabled
    source = SourceEvidence(tmp_path, cfg)
    rows = {name: np.zeros(0, np.dtype(TABLES[name])) for name in ("ledger", "hud_labels", "attempts")}
    rows["ledger"] = np.zeros(2, np.dtype(TABLES["ledger"]))
    rows["ledger"]["kind"] = [LEDGER_KIND.index("life_lost"), LEDGER_KIND.index("reset")]
    rows["ledger"]["t"] = [500, 600]
    rows["attempts"] = np.zeros(2, np.dtype(TABLES["attempts"]))
    rows["attempts"]["instance"] = [1, 2]
    rows["attempts"]["successor"] = [2, -1]
    rows["attempts"]["outcome"] = [OUTCOME.index("superseded"), OUTCOME.index("death")]
    rows["attempts"]["t_start"], rows["attempts"]["t_end"] = [400, 450], [450, 500]
    rows["attempts"]["ledger_flags_end"][:, 3] = 10
    labels = np.zeros(4, np.dtype(TABLES["hud_labels"]))
    labels["t"], labels["schema_t"], labels["query_t"] = [480, 500, 520, 560], 200, [510, 510, 540, 580]
    labels["vals"][:, 0], labels["mask"][:, 0], labels["hud_changed"] = [4, 3, 3, 3], 1, [0, 0, 2, 2]
    answer = dict(elements=[dict(name="lives", type="counter", lives=True)])
    log = dict(kind="HUD_SCHEMA", tag=dict(t=200), ok=True, aborted=False, verdict="", result=json.dumps(answer))
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "teacher.log").write_text(json.dumps(log) + "\n")
    monkeypatch.setattr(source, "rows", lambda name: rows[name].copy())
    return source, cfg, rows, labels


@pytest.mark.parametrize(
    "problem", ["head_only", "missing", "contradictory", "epoch", "masked", "provisional", "reset"]
)
def test_only_independent_persistent_same_schema_decrement_is_admitted(tmp_path, monkeypatch, problem):
    source, _, rows, labels = prepared(tmp_path, monkeypatch)
    if problem == "head_only":
        labels = labels[:1]
    elif problem == "missing":
        labels = labels[:-1]
    elif problem == "contradictory":
        labels[-1]["vals"][0] = 4
    elif problem == "epoch":
        labels[-1]["schema_t"] = 201
    elif problem == "masked":
        labels[-1]["mask"][0] = 0
    elif problem == "provisional":
        rows["ledger"]["provisional"][0] = 1
        labels = labels[:0]
    elif problem == "reset":
        rows["ledger"]["t"][1] = 520
    rows["hud_labels"] = labels
    before = {key: value.tobytes() for key, value in rows.items()}
    view = source.refresh()
    assert view["unknown"].tolist() == [500]
    assert view["ledger"]["kind"].tolist() == [LEDGER_KIND.index("reset")]
    assert view["attempts"]["instance"].tolist() == [1]
    assert all(value.tobytes() == before[key] for key, value in rows.items())
    assert not any(value.flags.writeable for value in (view["ledger"], view["unknown"], view["attempts"]))


def test_later_corroboration_refreshes_old_event_and_source_isolation(tmp_path, monkeypatch):
    source, _, rows, labels = prepared(tmp_path / "a", monkeypatch)
    other, _, _, _ = prepared(tmp_path / "b", monkeypatch)
    old = source.refresh()
    rows["hud_labels"] = labels
    new = source.refresh()
    assert old["unknown"].tolist() == [500]
    assert new["unknown"].tolist() == [] and new["deaths"].tolist() == [500]
    assert other.refresh()["unknown"].tolist() == [500]
    assert source.refresh() is new
    assert new["meta"]["records"][0]["proof"]["followup_rows"] == [2, 3]


def test_default_path_preserves_legacy_events_and_attempt_flags(tmp_path, monkeypatch):
    source, _, rows, _ = prepared(tmp_path, monkeypatch, False)
    rows["ledger"]["provisional"][0] = 1
    monkeypatch.setattr(source, "read_schemas", lambda: pytest.fail("Default path parsed independent proof"))
    monkeypatch.setattr(source, "proof", lambda *args: pytest.fail("Default path checked independent proof"))
    view = source.refresh()
    assert view["ledger"].tobytes() == rows["ledger"].tobytes()
    assert view["attempts"].tobytes() == rows["attempts"].tobytes()
    assert not view["enabled"] and not len(view["unknown"])


def test_closed_source_keeps_one_projection_without_reparsing(tmp_path, monkeypatch):
    source, _, rows, labels = prepared(tmp_path, monkeypatch)
    source.closed = True
    old = source.refresh()
    rows["hud_labels"] = labels
    monkeypatch.setattr(source, "read_schemas", lambda: pytest.fail("Closed source reparsed"))
    assert source.refresh() is old


def test_unknown_death_has_no_reward_terminal_token_or_survival_gradient(tmp_path, monkeypatch):
    source, cfg, rows, _ = prepared(tmp_path, monkeypatch)
    rows["ledger"]["t"][1] = 502
    view = source.refresh()
    ledger = Ledger(SimpleNamespace(rows=view["ledger"]), 10)
    ledger.sync()
    ticks = np.array([[500, 501, 502]])
    win = dict(
        t=ticks,
        F=np.zeros((1, 3, 1, 128)),
        planner_ids=np.full((1, 3, 32), -1),
        node_id=np.full((1, 3), -1),
        view_idx=np.full((1, 3), -1),
        lag=np.zeros((1, 3)),
        nocontrol=np.zeros((1, 3)),
        goal_instance_id=np.ones((1, 3), np.int64),
        ledger_flags=np.ones((1, 3, 16)),
    )
    lab = rewards.labels(win, None, cfg, 0, ledger, life_unknown=view["unknown"])
    assert not lab["life_lost"].any() and not lab["ledger_mask"].any()
    assert lab["life_valid"].tolist() == [[False, True, True]]
    assert lab["reset"].tolist() == [[False, False, True]]
    _, kind = rewards.segments(win["goal_instance_id"][0], lab["completion"][0], lab["life_lost"][0], lab["reset"][0])
    assert kind.tolist() == [0, 0, 3]
    cost = rewards.compose(lab["completion"], lab["phi"], lab["r_root"], lab["life_lost"])
    assert not cost.any()
    logits = torch.zeros(1, 3, requires_grad=True)
    bce(logits, torch.tensor([[1.0, 1.0, 0.0]]), torch.as_tensor(lab["life_valid"])).backward()
    assert logits.grad[0, 0] == 0 and logits.grad[0, 1] < 0 and logits.grad[0, 2] > 0
    clean = flags(win["ledger_flags"], ticks, view["deaths"], 10)
    assert not clean[..., 3].any() and np.array_equal(clean[..., 4:], win["ledger_flags"][..., 4:])
    assert rewards.attempt_batch(view["attempts"], None, ledger, object(), cfg, None, 600) is None


def test_provider_batch_pins_evidence_and_preserves_original_goal_inputs(tmp_path, monkeypatch):
    source, cfg, rows, labels = prepared(tmp_path, monkeypatch)
    cfg["learn"]["bc"]["motor_feedback"] = False
    cfg["student"]["grounder"]["explicit_visibility_labels"] = False
    monkeypatch.setattr(learner, "tables", lambda root: lambda name: rows.get(name))
    replay = SimpleNamespace(goals=np.zeros(2, GOAL))
    replay.goals[1]["encoder_inputs"][0] = 7
    providers = learner.providers(tmp_path, cfg, replay, np.random.default_rng(1), evidence=source)
    win = dict(
        t=np.array([[500]]),
        F=np.zeros((1, 1, 1, 128)),
        planner_ids=np.full((1, 1, 32), -1),
        node_id=np.full((1, 1), -1),
        view_idx=np.full((1, 1), -1),
        lag=np.zeros((1, 1)),
        nocontrol=np.zeros((1, 1)),
        goal_instance_id=np.ones((1, 1), np.int64),
        ledger_flags=np.ones((1, 1, 16)),
    )
    providers["begin"]()
    rows["hud_labels"] = labels
    old = providers["labels"](win, None, 0)
    providers["end"]()
    new = providers["labels"](win, None, 0)
    assert not old["life_lost"].any() and new["life_lost"].all()
    assert not old["life_valid"].any() and new["life_valid"].all()
    assert replay.goals[1]["encoder_inputs"][0] == 7 and win["goal_instance_id"][0, 0] == 1
    rows["hud_labels"] = labels[:0]
    with pytest.raises(KeyError):
        providers["labels"]({}, None, 0)
    rows["hud_labels"] = labels
    assert providers["labels"](win, None, 0)["life_lost"].all()


def test_sampling_failure_releases_source_snapshot():
    calls = []
    replay = SimpleNamespace(sample_windows=lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("sampling")))
    trainer = SimpleNamespace(
        lc=dict(B=1, T=1, T_extra=1, burnin=1),
        cfg={},
        providers=dict(begin=lambda: calls.append("begin"), end=lambda: calls.append("end")),
        n_sampled=0,
        replay=replay,
        rng=None,
        sw={},
    )
    with pytest.raises(ValueError, match="sampling"):
        Trainer.sample(trainer)
    assert calls == ["begin", "end"]


@pytest.mark.parametrize("problem", [None, "wrong_pair", "hash", "reset", "epoch", "slot"])
def test_exact_frozen_comparison_accepts_old_reference_only_with_its_own_proof(tmp_path, monkeypatch, problem):
    import hashlib

    source, _, rows, labels = prepared(tmp_path, monkeypatch)
    labels["t"][0] = 200
    extra = np.repeat(labels[:1], 2)
    extra["query_t"] = [540, 580]
    rows["hud_labels"] = np.concatenate([labels, extra])

    class Replay:
        def __len__(self):
            return 1000

        def jpeg(self, tick):
            return str(tick).encode()

    source.replay = Replay()
    with (tmp_path / "teacher.log").open("a") as stream:
        for after, query in ((500, 510), (520, 540), (560, 580)):
            proof = dict(
                before_t=200,
                after_t=after,
                query_t=query,
                schema_t=200,
                before_sha256=hashlib.sha256(b"200").hexdigest(),
                after_sha256=hashlib.sha256(str(after).encode()).hexdigest(),
                slot=1 if problem == "slot" else 0,
            )
            if problem == "hash" and after == 500:
                proof["before_sha256"] = "0" * 64
            record = dict(
                kind="HUD_READ" if after == 500 else "HUD_FOLLOWUP",
                ok=True,
                aborted=False,
                verdict="",
                hud_source=proof,
                result=json.dumps(dict(changed=True, before=4, after=3)),
            )
            stream.write(json.dumps(record) + "\n")
        if problem == "epoch":
            answer = dict(elements=[dict(name="new lives", type="counter", lives=True)])
            stream.write(
                json.dumps(dict(kind="HUD_SCHEMA", ok=True, tag=dict(t=300), result=json.dumps(answer))) + "\n"
            )
    if problem == "wrong_pair":
        rows["hud_labels"]["query_t"][0] = 509
    elif problem == "reset":
        rows["ledger"]["t"][1] = 300
    view = source.refresh()
    assert view["deaths"].tolist() == ([500] if problem is None else [])


def test_motor_view_removes_only_unproven_veto_without_changing_holdout(tmp_path, monkeypatch):
    source, cfg, rows, _ = prepared(tmp_path, monkeypatch)
    rows["ledger"] = rows["ledger"][:1]
    view = source.refresh()
    n = 600

    class Replay:
        def __len__(self):
            return n

    replay = Replay()
    replay.goals = np.ones(2, dtype=[("valid", "u1")])
    replay.m = dict(
        goal_instance_id=np.ones(n),
        pre_pca=np.zeros(n),
        lag=np.zeros(n),
        nocontrol=np.zeros(n),
        ambiguous=np.zeros(n),
        a=np.ones((n, 1)),
        a_exposure=np.ones((n, 1)),
        scripted_source=np.full(n, SCRIPTED_SOURCE.index("macro")),
        override_mask=np.ones((n, 1)),
    )
    clips = np.zeros(5, np.dtype(TABLES["clip_labels"]))
    clips["t_start"], clips["t_end"] = [499, 510, 520, 530, 540], [505, 516, 526, 536, 546]
    clips["instance"], clips["kind"], clips["within"], clips["weight"], clips["query_t"] = 1, 2, 1, 1, 590
    original = clips.tobytes()
    assert (499, 505, 1) not in motor.episodes(replay, clips, rows["ledger"], cfg)
    assert (499, 505, 1) in motor.episodes(replay, clips, view["ledger"], cfg)
    assert motor.episodes(replay, clips, view["ledger"], cfg, True) == [(540, 546, 1)]
    assert clips.tobytes() == original


def logged_decrement(tmp_path, monkeypatch):
    import hashlib

    source, cfg, rows, labels = prepared(tmp_path, monkeypatch)
    extra = np.repeat(labels[:1], 2)
    extra["query_t"] = [540, 580]
    rows["hud_labels"] = np.concatenate([labels, extra])

    class Frames:
        def __len__(self):
            return 1000

        def jpeg(self, tick):
            return str(tick).encode()

    source.replay = Frames()
    records = []
    for after, query in ((500, 510), (520, 540), (560, 580)):
        proof = dict(
            slot=0,
            before_t=480,
            after_t=after,
            query_t=query,
            schema_t=200,
            before_sha256=hashlib.sha256(b"480").hexdigest(),
            after_sha256=hashlib.sha256(str(after).encode()).hexdigest(),
        )
        records.append(
            dict(
                kind="HUD_READ" if after == 500 else "HUD_FOLLOWUP",
                ok=True,
                aborted=False,
                verdict="",
                hud_source=proof,
                result=json.dumps(dict(changed=True, before=4, after=3)),
            )
        )
    with (tmp_path / "teacher.log").open("a") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return source, rows, records


@pytest.mark.parametrize("reference_value", [3, 4])
def test_later_reference_retains_own_valid_pair_unless_same_frame_conflicts(tmp_path, monkeypatch, reference_value):
    import hashlib

    source, rows, records = logged_decrement(tmp_path, monkeypatch)
    assert source.refresh()["deaths"].tolist() == [500]
    before = rows["hud_labels"].tobytes()
    later = np.zeros(2, rows["hud_labels"].dtype)
    later["schema_t"], later["mask"][:, 0], later["query_t"] = 200, 1, 595
    later["t"], later["vals"][:, 0] = [500, 590], reference_value
    rows["hud_labels"] = np.concatenate([rows["hud_labels"], later])
    record = dict(
        records[0],
        hud_source=dict(
            slot=0,
            before_t=500,
            after_t=590,
            query_t=595,
            schema_t=200,
            before_sha256=hashlib.sha256(b"500").hexdigest(),
            after_sha256=hashlib.sha256(b"590").hexdigest(),
        ),
        result=json.dumps(dict(changed=False, before=reference_value, after=reference_value)),
    )
    with (tmp_path / "teacher.log").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    view = source.refresh()
    assert view["deaths"].tolist() == ([500] if reference_value == 3 else [])
    assert rows["hud_labels"][:-2].tobytes() == before
    if reference_value == 3:
        proof = view["meta"]["records"][0]["proof"]
        assert proof["after_row"] == 1 and proof["comparison"]["query_t"] == 510


def test_exact_comparison_slots_do_not_overwrite_same_tick_query(tmp_path, monkeypatch):
    source, rows, records = logged_decrement(tmp_path, monkeypatch)
    with (tmp_path / "teacher.log").open("a") as stream:
        for record in records:
            other = dict(
                record,
                hud_source=dict(record["hud_source"], slot=1),
                result=json.dumps(dict(changed=True, before=8, after=9)),
            )
            stream.write(json.dumps(other) + "\n")
    view = source.refresh()
    assert view["deaths"].tolist() == [500]
    assert len(source.comparisons) == 6
    assert view["meta"]["records"][0]["proof"]["comparison"]["slot"] == 0


def test_reset_at_before_frame_invalidates_independent_decrement(tmp_path, monkeypatch):
    source, rows, _ = logged_decrement(tmp_path, monkeypatch)
    assert source.refresh()["deaths"].tolist() == [500]
    rows["ledger"]["t"][1] = 480
    before = {name: values.tobytes() for name, values in rows.items()}
    view = source.refresh()
    assert view["deaths"].tolist() == []
    assert view["unknown"].tolist() == [500]
    assert view["meta"]["records"][0]["proof"] is None
    assert all(values.tobytes() == before[name] for name, values in rows.items())
