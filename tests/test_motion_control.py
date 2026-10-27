import copy

import numpy as np
import pytest
import torch

from couch.agent import continuous, effects
from couch.agent.motor import Dyn
from couch.tests.test_body import make
from tests.test_continuous_review import FACTORS, interval
from tests.test_effects import row


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def analytic(online):
    weight = np.zeros_like(online.published)
    start = 142 + 3 * sum(FACTORS)
    weight[start + FACTORS[0] + 1, 0] = 1.
    online.published = weight
    online.model.weight = weight.copy()
    online.version = (online.published, online.model.seen)
    online.version = (online.published, online.model.seen)


def candidates():
    pads = np.zeros((16, 20, len(FACTORS)), np.int64)
    pads[7, :, 1] = 1
    return pads


def bank():
    goal = np.zeros((1, 70), np.float32)
    goal[0, 0] = 1
    return goal


def current(online, tick):
    online.stream.current[0] = (tick, np.zeros((2, 70)), np.zeros((3, len(FACTORS)), np.int64))


def test_motion_choices_reach_actual_sent_pad_and_masked_action_fails(tmp_path, monkeypatch):
    agent, _ = make(tmp_path, n=1, learn=False, think=False)
    agent.enable_consequence()
    motion = agent.consequence.motion
    motion.enable(bank(), learn=False, report=agent.log)
    analytic(motion)
    sample = candidates()
    monkeypatch.setattr(agent.chunks, "gseq", lambda n, k, dev: torch.as_tensor(sample[None], device=dev).clone())
    monkeypatch.setattr(agent.chunks, "step", lambda: np.zeros((1, len(FACTORS)), np.int64))
    monkeypatch.setattr(effects, "rate", lambda a, b, dt: np.zeros(70, np.float32))
    monkeypatch.setattr(effects.Linear, "add", lambda *args: pytest.fail("a frozen read fitted motion weights"))
    sent = []
    try:
        for tick in range(6):
            agent.acknowledge_intervals(tick - 1, [interval(tick - 1, [[0] * 9], [100000000])])
            agent.see(torch.zeros(1, 240, 320, 3, dtype=torch.uint8))
            agent.observe(torch.zeros(1, 15, 20, 64, dtype=torch.int8), torch.zeros(1, 72, 96, 3, dtype=torch.uint8),
                          torch.tensor([[1, 4, 0, 0]]), None, np.asarray([tick == 0]))
            if tick == 4:
                motion.published = np.zeros_like(motion.published)
                motion.version = (motion.published, motion.model.seen)
                motion.version = (motion.published, motion.model.seen)
            sent.append(agent.act(None, None, None, None).sample().cpu().numpy().copy())
        assert sent[3][0, 1] == 1
        assert sent[4][0, 1] == 1
        assert sent[5][0, 1] == 0
        assert not motion.data and motion.model.seen == 0
    finally:
        agent.stop()


def test_frozen_sensing_produces_real_context_and_outcomes_without_fitting(tmp_path, monkeypatch):
    model = continuous.Online(Dyn(FACTORS).eval(), 1, "cpu", "cpu", False, archive=tmp_path)
    logged = []
    model.motion.enable(bank(), seed=44, learn=False, report=lambda path, value: logged.append((path, value)))
    analytic(model.motion)
    before = copy.deepcopy(model.motion.model.state())
    monkeypatch.setattr(effects.Linear, "add", lambda *args: pytest.fail("frozen inference tried to update"))
    monkeypatch.setattr(effects, "grayscale", lambda image: image[..., 0])
    monkeypatch.setattr(effects, "rate", lambda a, b, dt: np.full(70, float(b[0, 0] - a[0, 0]), np.float32))
    previous, staged = np.zeros((1, 2, 9), np.int64), np.zeros((1, 9), np.int64)
    for tick in range(40):
        model.stream.acknowledge_intervals(tick - 1, [interval(tick - 1, [[0] * 9], [100000000])])
        model.observe_motion(tick, np.full((1, 72, 96, 3), tick, np.uint8), previous, staged, [tick == 0])
        model.motion.steer(0, tick, candidates())
        assert not model.update()
    assert model.motion.stream.current[0][0] == 39
    assert any(path == "motion_choices.jsonl" for path, _ in logged)
    assert any(path == "motion_outcomes.jsonl" for path, _ in logged)
    assert len(model.motion.data) == 0 and not model.motion.rows and not model.motion.batch
    for key in ("gram", "cross", "weight"):
        np.testing.assert_array_equal(before[key], model.motion.model.state()[key])
    assert before["seen"] == model.motion.model.seen


def test_current_choice_uses_action_and_goal_but_not_retrospective_outcomes():
    online = effects.Online(FACTORS, 1, None, continuous.segments, continuous.DiskReplay)
    online.enable(bank(), seed=81, learn=False)
    analytic(online)
    current(online, 30)
    assert online.steer(0, 30, candidates()) == 7
    online.emit({"body": 0, "t": 30, "end_tick": 40, "target": np.full(70, -1000.), "elapsed": 1., "horizon": 1.})
    assert online.steer(0, 30, candidates()) == 7
    online.goals[0][:] = 0
    assert online.choose(0, 30, candidates()) == 0
    assert online.choose(0, 31, candidates()) is None
    online.goals[0][0] = 1
    online.published[:] = 0
    assert online.choose(0, 30, candidates()) == 0


@pytest.mark.parametrize("shuffle", [False, True])
def test_continuing_goal_rng_partial_batch_and_weights_match_without_reset(tmp_path, shuffle):
    original = effects.Online(FACTORS, 1, tmp_path, continuous.segments, continuous.DiskReplay, shuffle=shuffle)
    repertoire = np.random.default_rng(42).normal(size=(12, 70)).astype(np.float32)
    original.enable(repertoire, seed=713, learn=True)
    for index in range(45):
        original.add(row(index))
    for tick in (0, 29, 30, 60, 71):
        current(original, tick)
        original.steer(0, tick, candidates())
    saved = original.state()
    resumed = effects.Online(FACTORS, 1, tmp_path, continuous.segments, continuous.DiskReplay, saved, shuffle)
    resumed.enable(repertoire, seed=999999, learn=True)
    assert resumed.control["seed"] == 713
    assert len(resumed.batch) == 13
    for tick in (72, 89, 90, 120, 150, 180):
        for online in (original, resumed):
            current(online, tick)
        assert original.steer(0, tick, candidates()) == resumed.steer(0, tick, candidates())
        np.testing.assert_array_equal(original.goals[0], resumed.goals[0])
    for index in range(45, 64):
        original.add(row(index))
        resumed.add(row(index))
    for key in ("gram", "cross", "weight"):
        np.testing.assert_array_equal(original.model.state()[key], resumed.model.state()[key])
    assert original.model.seen == resumed.model.seen == 64
    assert original.trace == resumed.trace
    with pytest.raises(ValueError, match="repertoire changed"):
        resumed.enable(repertoire * 2, learn=True)


def test_frozen_goal_schedule_has_no_path_from_missing_observations():
    repertoire = np.random.default_rng(93).normal(size=(9, 70)).astype(np.float32)
    learners = [effects.Online(FACTORS, 1, None, continuous.segments, continuous.DiskReplay) for _ in range(2)]
    for online in learners:
        online.enable(repertoire, seed=183, learn=False)
    for tick in range(95):
        current(learners[0], tick)
        if tick % 7:
            current(learners[1], tick)
        else:
            learners[1].stream.current.clear()
        for online in learners:
            online.steer(0, tick, candidates())
        np.testing.assert_array_equal(learners[0].goals[0], learners[1].goals[0])
        assert learners[0].control["active"] == learners[1].control["active"]
