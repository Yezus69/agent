from types import SimpleNamespace

import numpy as np
import pytest

from couch.adapter.base import STICK
from couch.adapter.sm64 import SPEC
from couch.memory.replay import SCRIPTED_SOURCE, TABLES
from couch.runtime.actor import Actor
from couch.runtime.probe import neutral
from couch.teacher import motor, prompts
from couch.teacher.guards import decode_macro, guarded_macro


def source():
    actions = np.tile(neutral(SPEC), (30, 1))
    actions[5:15, 0] = STICK["forward"]
    m = {k: np.zeros(30, np.uint8) for k in ("scripted_source", "ambiguous", "lag", "nocontrol", "pre_pca")}
    m.update(a=actions, a_exposure=np.concatenate([actions[:1], actions[:-1]]), goal_instance_id=np.ones(30, int))
    m["scripted_source"][5:15] = SCRIPTED_SOURCE.index("macro")
    attempts = np.zeros(1, np.dtype(TABLES["attempts"]))
    attempts[0]["instance"], attempts[0]["text"] = 1, b"reach the opening"
    tables = dict(attempts=attempts, ledger=np.zeros(0, np.dtype(TABLES["ledger"])))
    return SimpleNamespace(replay=SimpleNamespace(m=m), rows=lambda name: tables[name])


def test_motor_episode_uses_observation_to_exposed_action_alignment():
    src = source()
    sample = motor.episode(src, 20, 10, -1)
    assert (sample["start"], sample["end"], sample["instance"]) == (5, 15, 1)
    src.replay.m["a_exposure"][15, 0] = STICK["back"]
    assert motor.episode(src, 20, 10, -1) is None


@pytest.mark.parametrize("key", ["ambiguous", "lag", "nocontrol", "pre_pca", "goal_instance_id"])
def test_motor_episode_rejects_invalid_intervals(key):
    src = source()
    src.replay.m[key][10] = 2
    assert motor.episode(src, 20, 10, -1) is None


def test_motor_episode_requires_ended_macro_and_deduplicates():
    src = source()
    assert motor.episode(src, 14, 10, -1) is None
    assert motor.episode(src, 20, 10, 15) is None


def test_motor_full_action_releases_other_factors_and_supports_simultaneous_button():
    macro = [
        dict(control="stick_l", value="forward", ms=800, **{"with": [dict(control="A", value="tap")]}),
        dict(control="stick_l", value="left", ms=800),
    ]
    actions, mask = decode_macro(macro, SPEC, 10, isolated=True)
    base = neutral(SPEC)
    assert len(actions) == 16 and mask.all()
    assert np.all(actions[:8, 0] == STICK["forward"]) and np.all(actions[8:, 0] == STICK["left"])
    assert actions[0, 1] == 1 and np.all(actions[1:, 1:] == base[1:])
    assert guarded_macro(macro, True, True) == macro
    actor = Actor.__new__(Actor)
    actor.motor, actor.macro, actor.macro_i = True, actions, 0
    assert actor.macro_active()


def test_motor_rejects_duplicate_factor():
    with pytest.raises(ValueError, match="same factor"):
        decode_macro([dict(control="A", value="hold", ms=500, **{"with": [dict(control="A", value="tap")]})], SPEC, 10)


@pytest.mark.parametrize(
    "answers,within",
    [
        (("B", "A"), 1),
        (("A", "B"), -1),
        (("equal", "equal"), 0),
        (("B", "B"), -2),
        (("unknown", "equal"), -2),
        (("unknown", "unknown"), -2),
    ],
)
def test_review_requires_opposite_order_agreement(monkeypatch, answers, within):
    monkeypatch.setattr(motor, "image_part", lambda *args: {})
    pending = iter(answers)
    client = SimpleNamespace(image_model="gemma")
    client.chat = lambda *args: SimpleNamespace(
        ok=True,
        seconds=1,
        obj=dict(
            preferred=next(pending),
            damage="none",
            evidence="relative position",
            image_a_facts="left of opening",
            image_b_facts="at opening",
        ),
    )
    sample = dict(start=5, end=15, instance=1, goal="reach the opening")
    result = motor.review(client, SimpleNamespace(jpeg=lambda t: bytes([t])), sample)
    assert result["within"] == within and result["damage"] == 0


def test_motor_prompt_removes_contradictory_steering_ban(monkeypatch):
    monkeypatch.setitem(prompts.BUILD, "LIVE", lambda ctx: [])
    messages = prompts.messages("LIVE", dict(current_only=True, motor=True))
    assert "Do not give steering advice" not in messages[0]["content"]
    assert "one short control experiment" in messages[0]["content"]


@pytest.mark.parametrize(
    "damages,expected",
    [(("none", "none"), 0), (("none", "damage"), 1), (("death", "none"), 2), (("none", "unknown"), -1)],
)
def test_review_requires_both_damage_reports_for_safe_credit(monkeypatch, damages, expected):
    monkeypatch.setattr(motor, "image_part", lambda *args: {})
    pending = iter(zip(("B", "A"), damages, strict=True))
    client = SimpleNamespace(image_model="gemma")

    def chat(*args):
        preferred, damage = next(pending)
        return SimpleNamespace(
            ok=True, seconds=1, obj=dict(preferred=preferred, damage=damage, evidence="visible relation")
        )

    client.chat = chat
    result = motor.review(
        client, SimpleNamespace(jpeg=lambda t: bytes([t])), dict(start=5, end=15, instance=1, goal="reach opening")
    )
    assert result["within"] == 1 and result["damage"] == expected
    assert (result["within"] == 1 and result["damage"] == 0) == (damages == ("none", "none"))


def test_review_swaps_images_without_exposing_action_intent(monkeypatch):
    monkeypatch.setattr(motor, "image_part", lambda jpeg, *args: dict(type="test_image", jpeg=jpeg))
    calls = []
    client = SimpleNamespace(image_model="gemma")

    def chat(messages, *args):
        calls.append(messages)
        return SimpleNamespace(ok=True, seconds=1, obj=dict(preferred="equal", damage="none", evidence="unchanged"))

    client.chat = chat
    motor.review(
        client,
        SimpleNamespace(jpeg=lambda t: bytes([t])),
        dict(start=5, end=15, instance=1, goal="reach opening", actions="1s: stick_l=forward"),
    )
    pairs = [[item["jpeg"] for item in messages[1]["content"] if item["type"] == "test_image"] for messages in calls]
    assert pairs == [[bytes([5]), bytes([15])], [bytes([15]), bytes([5])]]
    assert "stick_l" not in str(calls) and "chronological order is intentionally unspecified" in str(calls)


def test_review_rejects_failed_reverse_request(monkeypatch):
    monkeypatch.setattr(motor, "image_part", lambda *args: {})
    calls = iter(
        [
            SimpleNamespace(ok=True, seconds=1, obj=dict(preferred="B", damage="none")),
            SimpleNamespace(ok=False, seconds=1, obj=None),
        ]
    )
    client = SimpleNamespace(image_model="gemma", chat=lambda *args: next(calls))
    result = motor.review(
        client, SimpleNamespace(jpeg=lambda t: bytes([t])), dict(start=5, end=15, instance=1, goal="reach opening")
    )
    assert result["within"] == -2 and result["damage"] == -1


@pytest.mark.parametrize("length", [1, 2])
def test_short_controller_episode_retains_exposure_and_boundary_guards(length):
    src = source()
    m = src.replay.m
    m["scripted_source"][:] = 0
    m["scripted_source"][5 : 5 + length] = SCRIPTED_SOURCE.index("macro")
    m["a"][:] = neutral(SPEC)
    kinds = [kind for _, kind, size in SPEC.factors for _ in range(1 if kind == "grid" else size)]
    control = next(i for i, kind in enumerate(kinds) if kind != "grid")
    m["a"][5, control] = 1
    m["a_exposure"][:] = np.concatenate([m["a"][:1], m["a"][:-1]])
    assert motor.episode(src, 20, 10, -1)["end"] == 5 + length
    m["a_exposure"][6, control] = 0
    assert motor.episode(src, 20, 10, -1) is None
    m["a_exposure"][6, control] = 1
    m["lag"][5] = 1
    assert motor.episode(src, 20, 10, -1) is None
    m["lag"][5] = 0
    m["goal_instance_id"][5 + length] = 2
    assert motor.episode(src, 20, 10, -1) is None
    m["goal_instance_id"][5 + length] = 1
    rows = src.rows
    ledger = np.zeros(1, np.dtype(TABLES["ledger"]))
    from couch.memory.replay import LEDGER_KIND

    ledger["kind"], ledger["t"] = LEDGER_KIND.index("reset"), 5 + length
    src.rows = lambda name: ledger if name == "ledger" else rows(name)
    assert motor.episode(src, 20, 10, -1) is None


def mixed_motor_source():
    src = source()
    m = src.replay.m
    m["motor_trial"] = np.zeros(30, np.uint8)
    m["override_mask"] = np.zeros((30, 15), np.uint8)
    m["motor_trial"][20:25] = 1
    m["scripted_source"][25] = SCRIPTED_SOURCE.index("injected")
    return src


def test_balanced_review_retains_teacher_across_newer_student_and_tracks_separate_cursors():
    src, cursors = mixed_motor_source(), dict(macro=-1, student=-1)
    teacher = motor.episode(src, 29, 10, cursors, "macro")
    assert (teacher["start"], teacher["end"], teacher["motor_source"]) == (5, 15, "macro")
    cursors["macro"] = teacher["end"]
    student = motor.episode(src, 29, 10, cursors, "student")
    assert (student["start"], student["end"], student["motor_source"]) == (20, 25, "student")
    cursors["student"] = student["end"]
    assert motor.episode(src, 29, 10, cursors, "macro") is None
    assert motor.episode(src, 29, 10, cursors, "student") is None


def test_balanced_review_falls_back_to_available_source_and_historical_default_stays_latest():
    src = mixed_motor_source()
    sample = motor.episode(src, 29, 10, dict(macro=15, student=-1), "macro")
    assert (sample["start"], sample["end"], sample["motor_source"]) == (20, 25, "student")
    assert (motor.episode(src, 29, 10, -1)["start"], motor.episode(src, 29, 10, -1)["end"]) == (20, 25)


def test_balanced_review_skips_invalid_latest_of_same_source():
    src = mixed_motor_source()
    src.replay.m["motor_trial"][:] = 0
    src.replay.m["scripted_source"][20:25] = SCRIPTED_SOURCE.index("macro")
    src.replay.m["ambiguous"][22] = 1
    assert motor.episode(src, 29, 10, -1) is None
    sample = motor.episode(src, 29, 10, dict(macro=-1, student=-1), "macro")
    assert (sample["start"], sample["end"]) == (5, 15)


def test_balanced_review_enforces_sixty_second_age_bound():
    src = mixed_motor_source()
    for key, val in list(src.replay.m.items()):
        src.replay.m[key] = np.concatenate([val, np.zeros((700, *val.shape[1:]), val.dtype)])
    assert motor.episode(src, 605, 10, dict(macro=-1, student=-1), "macro")["start"] == 5
    assert motor.episode(src, 606, 10, dict(macro=-1, student=25), "macro") is None
