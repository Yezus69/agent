import copy

import numpy as np
import pytest
import torch

from couch.agent import body, goals, motor
from couch.tests.test_body import frame, make, plan, step as body_tick


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


def inputs(sign=1.):
    context, alternatives = np.zeros(64), np.zeros((2, 256))
    context[0] = sign * 8
    alternatives[:, 0] = [16, -16]
    return context, alternatives


def row(index):
    sign = 1. if index % 4 < 2 else -1.
    context, alternatives = inputs(sign)
    pick = index % 2
    return {"id": index, "context": context, "goals": alternatives, "pick": pick,
            "prop": .5, "outcome": sign * (1. if pick == 0 else -1.)}


def reply(agent, suffix=""):
    raw = plan(("inspect opening" + suffix, 3, "opening" + suffix),
               ("inspect ledge" + suffix, 3, "ledge" + suffix),
               things=(("opening" + suffix, 80, 90), ("ledge" + suffix, 180, 90)))
    parsed = body.parse(raw, agent.hw)
    ids = agent.words.ids([s["do"] for s in parsed["plan"]])
    for step, cid in zip(parsed["plan"], ids):
        step["c"] = cid
        step["tc"] = agent.words.ids([step["target"]])[0]
    return parsed | {"did": 1}


def control_agent(tmp_path, n=1, learn=True):
    actor, _ = make(tmp_path, n=n, learn=learn)
    actor.goal_control = goals.Control(actor, "learn", 173)
    actor.t = 20
    actor.tok3 = torch.zeros(n, 3, 15, 20, 64)
    actor.frames = frame(20, n)
    return actor


def grade(progress="forward", evidence="The same opening is now visibly crossed."):
    return {"worked": "yes", "progress": progress, "evidence": evidence, "objective_event": False,
            "at_s": 0., "did": "crossed the opening"}


def test_goal_choice_requires_state_goal_interaction_and_detects_context_free_bug(monkeypatch):
    selector = goals.Selector(19)
    for index in range(512):
        selector.add(row(index))
        selector.update()
    selector.learn = False

    def check():
        assert [selector.choose(*inputs(sign))["pick"] for sign in (1., -1.)] == [0, 1]

    check()
    features = selector.features

    def without_interaction(context, alternatives):
        result = features(context, alternatives)
        result[:, 65:] = 0
        return result

    monkeypatch.setattr(selector, "features", without_interaction)
    with pytest.raises(AssertionError):
        check()


def test_matched_shuffle_is_reconstructable_and_resume_keeps_pending_rows_and_rng():
    original = goals.Selector(37)
    for index in range(37):
        original.add(row(index))
        original.update()
    resumed = goals.Selector(999)
    resumed.restore(original.state())
    assert resumed.pending == original.pending and len(resumed.pending) == 5
    for index in range(37, 81):
        assert original.choose(*inputs()) == resumed.choose(*inputs())
        for selector in (original, resumed):
            selector.add(row(index))
            selector.update()
    original.update(force=True)
    resumed.update(force=True)
    same(original.state(), resumed.state())
    a, b = np.eye(97) * 2, np.zeros((97, 2))
    for batch in original.batches:
        rows = [original.rows[index] for index in batch["ids"]]
        x = np.stack([original.features(r["context"], r["goals"])[r["pick"]] for r in rows])
        y = np.array([r["outcome"] for r in rows])
        a += x.T @ x
        b += x.T @ np.stack([y, y[batch["shuffle"]]], axis=1)
    np.testing.assert_allclose(original.a, a)
    np.testing.assert_allclose(original.b, b)
    assert original.seen == len(original.rows) == 81
    assert not np.allclose(original.b[:, 0], original.b[:, 1])


def test_frozen_selector_cannot_admit_update_or_mutate_persistent_state():
    selector = goals.Selector(43, learn=False)
    before = selector.state()
    for mode in ("learn", "prior", "shuffled"):
        for _ in range(5):
            assert selector.choose(*inputs(), mode)["prop"] == 1.
    assert selector.add(row(0)) is False
    assert selector.update(force=True) is False
    same(before, selector.state())


def test_rows_are_copied_and_duplicate_unknown_or_nonfinite_outcomes_do_not_train():
    selector = goals.Selector(7)
    source = row(0)
    assert selector.add(source)
    assert not selector.add(source)
    expected = copy.deepcopy(selector.rows[0])
    source["context"][:] = 999
    source["goals"][:] = 999
    source["outcome"] = -1
    same(expected, selector.rows[0])
    for changes in ({"outcome": None}, {"outcome": np.nan}, {"prop": 0.},
                    {"prop": np.nan}, {"context": np.full(64, np.nan)}):
        with pytest.raises((ValueError, TypeError)):
            selector.add(row(1) | changes)
    assert len(selector.rows) == 1 and selector.seen == 0


def test_two_body_answers_keep_their_own_context_and_deliver_selected_alternative(tmp_path, monkeypatch):
    actor = control_agent(tmp_path, n=2)
    try:
        actor.tok3[0] = 11
        actor.tok3[1] = 29
        monkeypatch.setattr(actor.goal_control.selector, "choose",
                            lambda context, embeddings, mode: {"pick": 1, "prop": .5, "scores": [0., 1.], "seen": 0, "mode": mode})
        answers = [reply(actor, str(i)) for i in range(2)]
        for i in range(2):
            actor.use(i, 20, 15, answers[i])
        for i in range(2):
            actor.begin(i, 20)
        for i, expected in enumerate((11, 29)):
            step = actor.step[i]
            record = actor.goal_control.attempts[step["id"]]
            assert step["do"] == answers[i]["plan"][1]["do"]
            assert step["target"] == answers[i]["plan"][1]["target"]
            assert step["hint"] is None
            assert record["body"] == i and record["pick"] == 1
            assert record["first_possible_effective_tick"] == 21
            np.testing.assert_array_equal(record["context"], np.full(64, expected))
    finally:
        actor.stop()


@pytest.mark.parametrize("selected,pad", [(0, 1), (1, 7)])
def test_selected_goal_reaches_existing_pointer_planner_and_actual_pad(tmp_path, monkeypatch, selected, pad):
    actor = control_agent(tmp_path, learn=False)
    try:
        answer = reply(actor)
        target_ids = [s["tc"] for s in answer["plan"]]
        actor.pw, actor.pt.thr, actor.eps = 1., 0., (0., 0.)
        monkeypatch.setattr(actor.goal_control.selector, "choose",
                            lambda context, embeddings, mode: {"pick": selected, "prop": 1., "scores": [0., 0.], "seen": 0, "mode": mode})
        monkeypatch.setattr(actor.pt, "infer", lambda tokens, ids: (
            torch.tensor([[80., 90.] if cid == target_ids[0] else [180., 90.] for cid in ids]), torch.ones(len(ids))))

        def planned(planner, dyn, idx, tok3, previous, foot3, targets):
            for j, i in enumerate(idx):
                pads = torch.zeros(20, actor.nf, dtype=torch.long)
                pads[:, 0] = 1 if targets[j, 0] < 100 else 7
                planner.best[i] = pads

        monkeypatch.setattr(motor.Planner, "__call__", planned)
        actor.use(0, 20, 15, answer)
        actor.begin(0, 20)
        body_tick(actor)
        sent = body_tick(actor).cpu().numpy()
        assert actor.step[0]["tc"] == target_ids[selected]
        assert actor.son[0] and actor.sg[0, 0] == (80 if selected == 0 else 180)
        assert sent[0, 0] == pad
        assert actor.consequence is None
        assert not actor.goal_control.selector.rows
    finally:
        actor.stop()


def test_commands_attach_attempt_images_and_deliver_separate_progress_grade(tmp_path, monkeypatch):
    actor = control_agent(tmp_path)
    try:
        actor.use(0, 20, 15, reply(actor))
        actor.begin(0, 20)
        attempt = actor.step[0]
        actor.frames = frame(30, 1)
        actor.goal_control.frame(30)
        actor.frames = frame(40, 1)
        actor.end(0, 40, "time")
        own_images = actor.goal_control.images([attempt])
        navigation = [frame(tick, 1)[0].numpy() for tick in (45, 50, 55, 60)]
        captured = {}
        ask = actor.th.s2.ask

        def capture(text, frames, **kwargs):
            captured.update(text=text, frames=copy.deepcopy(frames), schema=copy.deepcopy(kwargs["schema"]))
            return ask(text, frames, **kwargs)

        monkeypatch.setattr(actor.th.s2, "ask", capture)
        assert actor.th.ask(0, 60, navigation, grade=[attempt])
        assert len(captured["frames"]) == 7
        for actual, expected in zip(captured["frames"][-3:], own_images):
            np.testing.assert_array_equal(actual, expected)
        assert [int(image[0, 0, 0]) for image in captured["frames"]] == [45, 50, 55, 60, 20, 30, 40]
        raw = plan(grades=[(1, "yes", 0, "completed the chosen subgoal")])
        raw["grades"][0].update(progress="unchanged", evidence="No objective advancement is visible.", objective_event=False)
        actor.th.s2.calls[-1]["f"].set_result(raw)
        _, parsed = actor.th.fut[0][3].result(timeout=5)
        assert parsed["grades"][1]["worked"] == "yes"
        assert parsed["grades"][1]["progress"] == "unchanged"
        actor.answer(0, 61, 60, parsed | {"offered": [attempt], "did": 2})
        assert actor.goal_control.selector.rows[0]["outcome"] == 0.
    finally:
        actor.stop()


@pytest.mark.parametrize("reason", ["faded", "reset", "died"])
def test_death_and_restart_boundaries_censor_even_a_positive_grade(tmp_path, reason):
    actor = control_agent(tmp_path)
    try:
        actor.use(0, 20, 15, reply(actor))
        actor.begin(0, 20)
        step = actor.step[0]
        actor.frames = frame(30, 1)
        actor.end(0, 30, reason)
        step["grade"] = grade()
        actor.settle(step)
        assert not actor.goal_control.selector.rows
        assert actor.goal_control.attempts[step["id"]]["outcome"] is None
        assert actor.goal_control.offered([step]) == []
        assert actor.ndata == 0 and actor.steps == 0
    finally:
        actor.stop()


@pytest.mark.parametrize("progress,evidence,expected", [("forward", "same opening visibly crossed", 1.),
                                                         ("unchanged", "same scene before and after", 0.),
                                                         ("unknown", "not visible", None), ("forward", "", None)])
def test_exact_attempt_frames_and_goal_grade_do_not_train_old_controller(tmp_path, monkeypatch, progress, evidence, expected):
    actor = control_agent(tmp_path)
    try:
        old_heads = copy.deepcopy(actor.live.state_dict())
        old_pointer = copy.deepcopy(actor.pt.net.state_dict())
        old_skills = copy.deepcopy(actor.th.skills.rows)
        actor.use(0, 20, 15, reply(actor))
        actor.begin(0, 20)
        step = actor.step[0]
        for tick in (30, 40):
            actor.frames = frame(tick, 1)
            actor.goal_control.frame(tick)
        actor.frames = frame(45, 1)
        actor.end(0, 45, "time")
        actor.frames[:] = 199
        images = actor.goal_control.images(actor.goal_control.offered([step]))
        assert [int(image[0, 0, 0]) for image in images] == [20, 40, 45]
        step["grade"] = grade(progress, evidence)
        monkeypatch.setattr(actor.th.skills, "event", lambda *args: pytest.fail("goal grade changed old skill counts"))
        actor.settle(step)
        actor.settle(step)
        admitted = actor.goal_control.selector.rows
        assert len(admitted) == int(expected is not None)
        if expected is not None:
            assert admitted[0]["outcome"] == expected
        assert actor.ndata == actor.steps == 0
        same(old_heads, actor.live.state_dict())
        same(old_pointer, actor.pt.net.state_dict())
        same(old_skills, actor.th.skills.rows)
    finally:
        actor.stop()
