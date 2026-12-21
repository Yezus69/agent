import numpy as np
import pytest

from couch.brain.action_feedback import ActionFeedback, EffectActor


@pytest.mark.parametrize("length", range(2, 7))
def test_exact_preframe_and_complete_actual_sequence(length):
    frames = np.arange(length + 1)[:, None]
    commands = np.arange(length * 3).reshape(length, 3)
    feedback = ActionFeedback(2)
    original = frames[0].copy()
    planned = commands.copy()
    for i in range(2):
        feedback.begin(i, frames[0], planned, i)
    frames[0] += 100
    planned += 10
    for t, pad in enumerate(commands):
        x = feedback.observe(0, pad, True)
        if t + 1 < length:
            assert x is None
        else:
            assert x.payload == 0 and x.observed == length
            np.testing.assert_array_equal(x.before, original)
            np.testing.assert_array_equal(x.pads, commands)
        # One changed button must invalidate the entire other intervention.
        assert feedback.observe(1, pad + (t == 1), True) is None
    assert feedback.completed.tolist() == [1, 0]
    assert feedback.interrupted.tolist() == [0, 1]


class Navigator:
    center = 0
    pads_table = np.array([[0, 0], [1, 1]], dtype=np.uint8)

    def reset(self, n):
        self.events = []

    def choose_action_for_effect(self, frame, goal, body):
        return {"action_id": 1}

    def observe_frames(self, before, action, after, body, goal_for_avoid):
        self.events.append((before.item(), action, after.item(), body, goal_for_avoid))

    def _to_60x80(self, rgb):
        return rgb


def test_handoff_credits_original_goal_and_abstains_on_interruption():
    nav = Navigator()
    player = EffectActor(nav, 4, lambda x: [int(x[0, 0]), int(x[1, 0])], lambda last, x: x[:, 0] >= 0)
    player.reset(2)
    for t in range(5):
        issued = player.act(np.array([[t], [-1 if t == 2 else t]]))
        if t == 2:
            assert not issued[1].any()
    assert nav.events == [(0, 1, 4, 0, 0)]
    player.feedback.close()
    assert player.feedback.interrupted.tolist() == [1, 2]
    player.reset(2)
    assert not player.feedback.completed.any()
    assert not nav.events


def test_changed_final_pad_does_not_receive_credit_and_abstention_is_safe():
    nav = Navigator()
    player = EffectActor(nav, 2, lambda x: ["prior", None], lambda last, x: [True, True])
    player.reset(2)
    sent = None
    for t in range(3):
        sent = player.step(np.array([[t], [t]]), sent)
        if t == 1:
            sent[0, 1] = 0
        assert not sent[1].any()
    assert player.feedback.interrupted.tolist() == [1, 0]
    assert nav.events == []
