"""Executed sequence retention: passive exploration, causal credit, and visual-goal recall."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.experiments import ExperimentConfig, Experiments  # noqa: E402
from agent.gamespec import ActionHead, ActionSpace  # noqa: E402
from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_RESTART  # noqa: E402

PAD = ActionSpace((ActionHead("p", 5, kind="axis"), ActionHead("q", 2), ActionHead("r", 2)))


def _memory(n=1, capacity=32, window=4):
    return Experiments(n, 8, PAD, cfg=ExperimentConfig(window_steps=window, capacity=capacity))


def _picture(t):
    x = np.zeros(8, np.float32)
    x[:3] = (np.cos(t / 9), np.sin(t / 9), 0.3)
    return x / np.linalg.norm(x)


@pytest.mark.parametrize("lag", [0, 1])
def test_collection_preserves_every_candidate_and_its_causal_context(lag):
    memory = _memory()
    executing, token = PAD.neutral(), -1
    observed, proposed = {}, {}
    for t in range(40 + lag):
        before, after = _picture(t), _picture(t + 1)
        if t < 40:
            candidate = np.array([1 + t % 4, t % 2, (t // 3) % 2])
            decided, next_token = memory.act(0, before, _picture(max(0, t - 1)), executing, candidate)
            np.testing.assert_array_equal(decided, candidate)
            proposed.setdefault(next_token, (before.copy(), _picture(max(0, t - 1)), executing.copy()))
            if not lag:
                executing, token = decided, next_token
        if token >= 0:
            observed.setdefault(token, []).append((before.copy(), executing.copy(), after.copy()))
        memory.observe(before[None], executing[None], after[None], np.array([token]), np.zeros(1, np.uint8))
        if lag and t < 40:
            executing, token = decided, next_token
    assert memory.n == 10
    assert np.all(memory.lengths[:memory.n] == 4)
    for row in range(memory.n):
        history, decision = observed[int(memory.trial_ids[row])], proposed[int(memory.trial_ids[row])]
        np.testing.assert_array_equal(memory.actions[row], np.stack([h[1] for h in history]))
        np.testing.assert_allclose(memory.starts[row], history[0][0], atol=1e-6)
        np.testing.assert_allclose(memory.proposal_starts[row], decision[0], atol=1e-6)
        np.testing.assert_allclose(memory.proposal_priors[row], decision[1], atol=1e-6)
        np.testing.assert_array_equal(memory.proposal_actions[row], decision[2])
        assert np.allclose(memory.proposal_starts[row], memory.starts[row]) == (lag == 0)
        matches, _ = memory._context(*decision)
        assert row in matches
        endpoint = np.mean([h[2] for h in history[-3:]], axis=0)
        np.testing.assert_allclose(memory.ends[row], endpoint / np.linalg.norm(endpoint), atol=1e-6)


def test_unexecuted_and_replaced_proposals_receive_no_credit():
    memory = _memory()
    before, after = _picture(0), _picture(20)
    action, token = memory.act(0, before, before, PAD.neutral(), np.array([1, 1, 0]))
    memory.observe(before[None], PAD.neutral()[None], after[None], np.array([-1]), np.zeros(1, np.uint8))
    assert memory.n == 0
    action[0] = 2
    memory.observe(before[None], action[None], after[None], np.array([token]), np.zeros(1, np.uint8))
    assert memory.n == 0 and memory.summary()["mismatches"] == 1


@pytest.mark.parametrize("replay", [False, True])
def test_interruption_retains_only_the_executed_lagged_prefix(replay):
    memory = _memory(window=4)
    start, goal = _picture(0), _picture(12)
    sequence = [np.array([1, 0, 0]), np.array([2, 1, 0]), np.array([3, 0, 1]), np.array([4, 1, 1])]
    if replay:
        before = start
        for candidate in sequence:
            action, token = memory.act(0, before, start, PAD.neutral(), candidate)
            memory.observe(before[None], action[None], goal[None], np.array([token]), np.zeros(1, np.uint8))
            before = goal
        original_family = memory.family_ids[0]
    count_before = memory.n

    def propose(frame, previous, pending, index):
        return memory.toward(0, frame, previous, pending, goal) if replay else memory.act(
            0, frame, previous, pending, sequence[index])

    first, token = propose(start, start, PAD.neutral(), 0)
    # The first decision waits behind an already executing neutral input.
    f1, f2, f3 = _picture(1), _picture(3), _picture(6)
    memory.observe(start[None], PAD.neutral()[None], f1[None], np.array([-1]), np.zeros(1, np.uint8))
    second, second_token = propose(f1, start, first, 1)
    memory.observe(f1[None], first[None], f2[None], np.array([token]), np.zeros(1, np.uint8))
    tail, tail_token = propose(f2, f1, second, 2)
    memory.observe(f2[None], second[None], f3[None], np.array([second_token]), np.zeros(1, np.uint8))
    assert token == second_token == tail_token
    memory.interrupt(0)
    row = count_before
    assert memory.n == count_before + 1
    assert memory.summary()["prefixes"] == 1
    assert memory.summary()["completed"] == count_before
    assert memory.summary()["active"] == 0
    np.testing.assert_array_equal(memory.actions[row], np.stack([first, second]))
    np.testing.assert_array_equal(memory.canonical[row], np.stack([first, second]))
    np.testing.assert_allclose(memory.proposal_starts[row], start, atol=1e-6)
    np.testing.assert_allclose(memory.starts[row], f1, atol=1e-6)
    endpoint = f2 + f3
    np.testing.assert_allclose(memory.ends[row], endpoint / np.linalg.norm(endpoint), atol=1e-6)
    if replay:
        assert memory.family_ids[row] != original_family
        assert np.count_nonzero(memory.family_ids[:memory.n] == original_family) == 1
        np.testing.assert_array_equal(memory.canonical[0], sequence)
    # This queued tail subsequently executes, but it belongs to a retired token, not the retained prefix.
    memory.observe(f3[None], tail[None], goal[None], np.array([tail_token]), np.zeros(1, np.uint8))
    assert memory.n == count_before + 1
    np.testing.assert_array_equal(memory.actions[row], np.stack([first, second]))
    np.testing.assert_allclose(memory.ends[row], endpoint / np.linalg.norm(endpoint), atol=1e-6)


def test_cut_records_all_owned_settling_inputs_and_persists(tmp_path):
    memory = _memory()
    start, end = _picture(0), _picture(20)
    before, previous, previous_action = start, start, PAD.neutral()
    executed = []
    for t in range(5):
        candidate = np.array([1 + t % 4, t % 2, 1])
        action, token = memory.act(0, before, previous, previous_action, candidate)
        np.testing.assert_array_equal(action, candidate)
        executed.append(action)
        after = np.zeros(8, np.float32) if t < 2 else end
        flags = FLAG_CUT | FLAG_BLACK if t == 0 else FLAG_BLACK if t == 1 else 0
        memory.observe(before[None], action[None], after[None], np.array([token]), np.array([flags], np.uint8))
        assert memory.n == int(t == 4)
        previous, before, previous_action = before, after, action
    np.testing.assert_allclose(memory.ends[0], end, atol=1e-6)
    np.testing.assert_array_equal(memory.actions[0], executed)
    memory.note_death(0)
    memory.save(tmp_path / "memory.npz")
    resumed = _memory()
    resumed.load(tmp_path / "memory.npz")
    for name in ("starts", "priors", "ends", "proposal_starts", "proposal_priors", "proposal_actions",
                 "previous_actions", "family_ids", "trial_ids", "deaths", "lengths", "recalled"):
        np.testing.assert_array_equal(getattr(resumed, name), getattr(memory, name))
    np.testing.assert_array_equal(resumed.actions[0], memory.actions[0])
    np.testing.assert_array_equal(resumed.canonical[0], memory.canonical[0])
    assert resumed.summary()["active"] == 0


@pytest.mark.parametrize("foreign", [np.array([0, 0, 0]), np.array([2, 1, 0])])
def test_interrupted_cut_cannot_credit_foreign_continuation(foreign):
    memory = _memory()
    start, end = _picture(0), _picture(20)
    action, token = memory.act(0, start, start, PAD.neutral(), np.array([1, 0, 0]))
    memory.observe(start[None], action[None], np.zeros((1, 8), np.float32), np.array([token]),
                   np.array([FLAG_CUT | FLAG_BLACK], np.uint8))
    memory.interrupt(0)
    for _ in range(4):
        memory.observe(end[None], foreign[None], end[None], np.array([-1]), np.zeros(1, np.uint8))
    assert memory.n == 0 and memory.summary()["active"] == 0


def test_restart_and_darkness_never_invent_a_success_or_override_exploration():
    memory = _memory()
    start, end = _picture(0), _picture(20)
    candidate = np.array([1, 1, 0])
    action, token = memory.act(0, start, start, PAD.neutral(), candidate)
    memory.observe(start[None], action[None], end[None], np.array([token]), np.array([FLAG_RESTART], np.uint8))
    assert memory.n == 0 and memory.summary()["active"] == 0
    for _ in range(150):
        action, token = memory.act(0, np.zeros(8), np.zeros(8), candidate, candidate)
        np.testing.assert_array_equal(action, candidate)
        memory.observe(np.zeros((1, 8)), action[None], np.zeros((1, 8)), np.array([token]), np.array([FLAG_BLACK], np.uint8))
    assert memory.n == 0 and memory.summary()["active"] <= 1


def test_random_self_play_can_supply_opposite_visual_goal_controls():
    pad = ActionSpace((ActionHead("input", 3, kind="axis"),))
    memory = Experiments(1, 4, pad, cfg=ExperimentConfig(window_steps=4, capacity=512))
    rng = np.random.default_rng(18)

    def picture(angle):
        return np.array([np.cos(angle), np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)], np.float32) / np.sqrt(2)

    angle, seen, previous, previous_action = 0.0, [], picture(0), pad.neutral()
    for t in range(1600):
        if t % 4 == 0:
            candidate = np.array([rng.integers(1, 3)])
        before = picture(angle)
        action, token = memory.act(0, before, previous, previous_action, candidate)
        angle += (0, 0.12, -0.12)[int(action[0])]
        after = picture(angle)
        seen.append(after)
        memory.observe(before[None], action[None], after[None], np.array([token]), np.zeros(1, np.uint8))
        previous, previous_action = before, action
    seen = np.stack(seen)
    for offset, expected in ((0.36, 1), (-0.36, 2)):
        goal = seen[np.argmax(seen @ picture(angle + offset))]
        decision = memory.toward(0, picture(angle), previous, previous_action, goal)
        assert decision is not None
        assert int(decision[0][0]) == expected
        memory.interrupt(0)
    assert memory.toward(0, np.zeros(4), np.zeros(4), previous_action, goal) is None


def test_failed_repeats_reduce_the_original_familys_claim(tmp_path):
    memory = _memory(window=4)
    start, goal = _picture(0), _picture(12)
    action = np.array([1, 1, 0])
    # One observed success, followed by revisits at which the same mechanism no longer moves.
    before = start
    for t in range(4):
        selected, token = memory.act(0, before, start, action, action)
        after = goal if t else _picture(6)
        memory.observe(before[None], selected[None], after[None], np.array([token]), np.zeros(1, np.uint8))
        before = after
    family = memory.family_ids[0]
    repeats = 0
    for _ in range(12):
        decision = memory.toward(0, start, start, action, goal)
        if decision is None:
            break
        for t in range(4):
            selected, token = decision if t == 0 else memory.toward(0, start, start, action, goal)
            memory.observe(start[None], selected[None], start[None], np.array([token]), np.zeros(1, np.uint8))
        repeats += 1
    assert 1 <= repeats < 12
    assert memory.toward(0, start, start, action, goal) is None
    assert np.all(memory.family_ids[:memory.n] == family)
    assert memory.recalled[1:memory.n].all()
    memory.save(tmp_path / "failures.npz")
    resumed = _memory(window=4)
    resumed.load(tmp_path / "failures.npz")
    assert resumed.toward(0, start, start, action, goal) is None


def test_pending_recall_keeps_a_private_canonical_sequence_when_ring_overwrites():
    memory = _memory(n=2, capacity=1, window=4)
    start, goal = _picture(0), _picture(12)
    sequence = [np.array([1 + t % 4, t % 2, 0]) for t in range(4)]
    for t, candidate in enumerate(sequence):
        frames = np.stack([start, start])
        action, token = memory.act(0, start, start, PAD.neutral(), candidate)
        memory.observe(frames, np.stack([action, PAD.neutral()]), np.stack([goal, start]),
                       np.array([token, -1]), np.zeros(2, np.uint8))
    recalled = memory.toward(0, start, start, PAD.neutral(), goal)
    assert recalled is not None
    np.testing.assert_array_equal(recalled[0], sequence[0])
    # Another instance fills the one-slot ring while this recalled sequence remains pending.
    for _ in range(4):
        action, token = memory.act(1, start, start, PAD.neutral(), np.array([4, 1, 1]))
        memory.observe(np.stack([start, start]), np.stack([PAD.neutral(), action]), np.stack([start, start]),
                       np.array([-1, token]), np.zeros(2, np.uint8))
    for expected in sequence[1:]:
        decision = memory.toward(0, start, start, PAD.neutral(), goal)
        np.testing.assert_array_equal(decision[0], expected)
