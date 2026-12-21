import threading

import numpy as np
import pytest

from couch.brain.action_feedback import EffectActor
from couch.brain.scene_feedback import SceneFeedback
from couch.brain.scene_reader import Hypothesis, summarize


def test_hypotheses_are_evidence_only():
    assert Hypothesis.parse("MODE: PLAYABLE").context == "uncertain"
    response = "SEE: context\nPASSIVE: stays put\nTEST: displacement\nMODE: SCRIPTED"
    assert Hypothesis.parse(response).context == "scripted"
    assert Hypothesis.parse(response + "\nMODE: PLAYABLE").context == "uncertain"
    log = summarize(np.array([[2, 0], [2, 1], [2, 0], [2, 0], [2, 0], [2, 0]]), 2, ["X"])
    assert "1 ticks stick center, X" in log and "2 ticks stick center, no buttons" in log
    with pytest.raises(ValueError):
        summarize(np.zeros((5, 2)), 2, ["X"])


class Reader:
    def __init__(self):
        self.started = threading.Event()
        self.resume = threading.Event()

    def read(self, clips, histories):
        self.clips = clips
        self.histories = histories
        self.started.set()
        assert self.resume.wait(5)
        return [Hypothesis(x, "observation", "passive", "test") for x in ["scripted", "playable"]]


class Learner:
    center = 0
    pads_table = np.array([[0, 0], [1, 1]], dtype=np.uint8)

    def reset(self, n):
        self.changes = []

    def choose_action_for_effect(self, frame, goal, body):
        return {"action_id": int(body not in self.changes)}

    def observe_frames(self, before, action, after, body, goal_for_avoid):
        self.changes.append(body)
        self.window = (before.item(), after.item(), action, goal_for_avoid)


@pytest.mark.parametrize("reset", [True, False])
def test_context_cannot_drop_predictions_or_update_a_later_attempt(reset):
    reader = Reader()
    notes = []
    scenes = SceneFeedback(reader, ["X"], 0, stride=1, on_result=lambda s, h, delay: notes.append((s, h)))
    nav = Learner()
    actor = EffectActor(nav, 3, lambda f: f[:, 0].tolist(), lambda last, f: np.ones(2, bool), scenes=scenes)
    actor.reset(2)
    sent = None

    def step(t, previous):
        return actor.step(np.array([[t], [t]]), previous, images=np.array([[t + 50], [t + 50]]))

    try:
        for t in range(4):
            sent = step(t, sent)
        assert reader.started.wait(2)
        for t in range(4, 9):
            sent = step(t, sent)
            assert sent[:, 0].tolist() == [0, 0]
        assert nav.changes == [0, 1] and nav.window == (0, 3, 1, 0)
        assert not notes and not reader.resume.is_set()
        assert scenes.skipped == 2
        assert reader.clips[0][:, 0].tolist() == [50, 51, 52, 53]
        assert reader.histories[0].count("position 1, X") == 3
        if reset:
            actor.reset(2)
        reader.resume.set()
        scenes.future.result(timeout=2)
        sent = step(9, None if reset else sent)
        if reset:
            assert not nav.changes and not notes
        else:
            assert nav.changes == [0, 1] and nav.window == (0, 3, 1, 0)
            assert sent[:, 0].tolist() == [0, 0]
            assert [(s.start, s.end, h.context) for s, h in notes] == [(0, 3, "scripted"), (0, 3, "playable")]
    finally:
        reader.resume.set()
        scenes.close()


def test_neutral_dynamics_are_separate_even_when_language_predicts_playable():
    reader = Reader()
    reader.resume.set()
    passive = []
    scenes = SceneFeedback(reader, ["X"], 0, stride=1, observe_passive=lambda s, h: passive.append(s.body))
    nav = Learner()
    nav.choose_action_for_effect = lambda *args, **kwargs: {"action_id": 0}
    actor = EffectActor(nav, 3, lambda f: [1, 2], lambda last, f: [True, True], scenes=scenes)
    actor.reset(2)
    sent = None
    try:
        for t in range(4):
            sent = actor.step(np.array([[t], [t]]), sent)
        scenes.future.result(timeout=2)
        scenes.poll()
        assert not nav.changes
        assert passive == [0, 1] and scenes.passive_count == 2
        sample, hypothesis = scenes.last_passive[1]
        assert hypothesis.context == "playable" and sample.before.item() == 0 and sample.after.item() == 3
        actor.reset(2)
        assert scenes.last_passive == [None, None]
    finally:
        scenes.close()
