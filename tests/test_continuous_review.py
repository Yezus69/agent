import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent import body, continuous
from couch.agent.motor import Dyn, onehot
from couch.tests.test_body import make, step
from couch.tests.test_body_resume import equal, factory, observed, populate, resume_parent


FACTORS = [25] + [2] * 8


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def interval(t=0, actions=None, durations=None):
    if actions is None:
        actions = [[12, 0, 0, 0, 0, 0, 0, 0, 0], [13, 1, 0, 0, 0, 0, 0, 0, 0], [14, 0, 0, 0, 0, 0, 0, 0, 0]]
    durations = durations or [20000000, 30000000, 50000000]
    start = 1000000000 + t * 100000000
    history = {"version": 1, "complete": True, "generation": "native-a", "from_frame": 3 * t + 1,
               "to_frame": 3 * t + 4, "from_ns": start, "to_ns": start + sum(durations), "segments": []}
    for j, (pad, duration) in enumerate(zip(actions, durations)):
        history["segments"].append({"frame": 3 * t + j + 1, "seq": 3 * t + j + 1, "applied_ns": start,
                                    "capture_ns": start + duration, "client_ns": start - 1, "pad": pad,
                                    "start_ns": start, "end_ns": start + duration, "duration_ns": duration, "iterations": 1})
        start += duration
    return history


def inputs(n=2, ticks=3):
    generator = torch.Generator().manual_seed(90210)
    tok3 = torch.randint(-50, 51, (n, 3, 15, 20, 64), dtype=torch.int8, generator=generator)
    prev = torch.zeros(n, 2, len(FACTORS), dtype=torch.long)
    prev[..., 0] = 12
    foot3 = torch.tensor([160., 120., 1., 1., 0.]).expand(n, 3, 5).clone()
    pads = torch.zeros(n, ticks, len(FACTORS), dtype=torch.long)
    pads[..., 0] = 12
    pads[1::2, :, 1] = 1
    return tok3, prev, foot3, pads, torch.full((n, ticks), 0.1)


def rows(n=8):
    tok3, prev, foot3, pads, seconds = inputs(n)
    result = []
    for i in range(n):
        target = tok3[i, -1].clone()
        target[4:11, 7:14] += 10 if i % 2 else -10
        result.append({"tok3": tok3[i].numpy().copy(), "prev": prev[i].numpy().copy(), "foot3": foot3[i].numpy().copy(),
                       "pads": pads[i].numpy().copy(), "seconds": seconds[i].numpy().copy(), "target": target.numpy().copy(),
                       "body": i % 3, "t": 10 * i})
    return result


def test_native_mixture_keeps_each_action_and_its_actual_duration():
    history = interval()
    previous = {"generation": history["generation"], "to_ns": history["from_ns"], "to_frame": history["from_frame"]}
    pads, seconds = continuous.segments(history, FACTORS, previous)
    np.testing.assert_array_equal(pads, [s["pad"] for s in history["segments"]])
    np.testing.assert_allclose(seconds, [0.02, 0.03, 0.05], rtol=0, atol=1e-8)
    changed = copy.deepcopy(history)
    changed["segments"][0]["pad"], changed["segments"][2]["pad"] = changed["segments"][2]["pad"], changed["segments"][0]["pad"]
    alternate, _ = continuous.segments(changed, FACTORS, previous)
    assert not np.array_equal(pads, alternate)


@pytest.mark.parametrize("fault", ["missing_tail", "gap", "overlap", "wrong_duration", "bad_pad", "fractional_pad", "generation", "frame_gap", "incomplete"])
def test_invalid_native_history_cannot_become_a_training_action(fault):
    history = interval()
    previous = {"generation": history["generation"], "to_ns": history["from_ns"], "to_frame": history["from_frame"]}
    if fault == "missing_tail":
        history["segments"].pop()
    elif fault in ("gap", "overlap"):
        history["segments"][1]["start_ns"] += 1 if fault == "gap" else -1
    elif fault == "wrong_duration":
        history["segments"][1]["duration_ns"] += 1
    elif fault == "bad_pad":
        history["segments"][1]["pad"][1] = 2
    elif fault == "fractional_pad":
        history["segments"][1]["pad"][0] = 12.5
    elif fault == "generation":
        previous["generation"] = "another-process"
    elif fault == "frame_gap":
        previous["to_frame"] -= 1
    else:
        history["complete"] = False
    with pytest.raises(ValueError):
        continuous.segments(history, FACTORS, previous)


def test_native_and_planner_segmentations_have_the_same_held_input_meaning():
    torch.manual_seed(774)
    model = continuous.Model(Dyn(FACTORS).eval())
    tok3, prev, foot3, pads, _ = inputs(1, 1)
    h = model.encode(tok3, prev, foot3)
    one = model.advance(h, pads, torch.tensor([[0.1]]))
    split = model.advance(h, pads.expand(1, 2, -1), torch.tensor([[0.04, 0.06]]))
    torch.testing.assert_close(one, split, rtol=1e-6, atol=1e-7)
    zero_tail = model.advance(h, torch.cat([pads, 1 + pads], 1), torch.tensor([[0.1, 0.0]]))
    torch.testing.assert_close(one, zero_tail, rtol=0, atol=0)


def test_last_executed_button_and_elapsed_time_reach_recurrent_state():
    torch.manual_seed(775)
    model = continuous.Model(Dyn(FACTORS).eval())
    tok3, prev, foot3, pads, seconds = inputs(1)
    h = model.encode(tok3, prev, foot3)
    baseline = model.advance(h, pads, seconds)
    altered = pads.clone()
    altered[:, -1, -1] = 1
    assert not torch.equal(baseline, model.advance(h, altered, seconds))
    assert not torch.equal(baseline, model.advance(h, pads, seconds * 0.5))
    ordered = pads.clone()
    ordered[:, 0, 1] = 1
    assert not torch.equal(model.advance(h, ordered, seconds), model.advance(h, ordered.flip(1), seconds))


def test_explicit_recurrence_matches_retained_gru_weights():
    torch.manual_seed(780)
    model = continuous.Model(Dyn(FACTORS).eval(), dynamics="hold")
    tok3, prev, foot3, pads, seconds = inputs(2, 1)
    h = model.encode(tok3, prev, foot3)
    expected_gru = model.dyn.gru(onehot(pads, FACTORS), h[None].contiguous())[1][0]
    expected = h + (-torch.expm1(torch.tensor(-1.0))) * (expected_gru - h)
    torch.testing.assert_close(model.advance(h, pads, seconds), expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("ticks", [1, 3, 10])
def test_elapsed_ticks_compose_the_original_gru_instead_of_saturating_a_single_transition(ticks):
    torch.manual_seed(783)
    model = continuous.Model(Dyn(FACTORS).eval(), dynamics="ticks")
    tok3, prev, foot3, pads, seconds = inputs(2, ticks)
    pads[1, ticks // 2:, 0] = 24
    h = model.encode(tok3, prev, foot3)
    expected = model.dyn.gru(onehot(pads, FACTORS), h[None].contiguous())[1][0]
    actual = model.advance(h, pads, seconds)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=2e-7)
    legacy = copy.deepcopy(model)
    legacy.dynamics = "hold"
    assert (legacy.advance(h, pads, seconds) - expected).abs().max() > 1e-4


def test_fractional_mixed_actions_are_invariant_to_native_segment_partition():
    torch.manual_seed(784)
    model = continuous.Model(Dyn(FACTORS).eval(), dynamics="ticks")
    tok3, prev, foot3, _, _ = inputs(2)
    h = model.encode(tok3, prev, foot3)
    a, b, c = torch.zeros(3, len(FACTORS), dtype=torch.long)
    a[0], b[0], c[0], b[7], c[2] = 12, 4, 24, 1, 1
    coarse = torch.stack([torch.stack([a, b, c]), torch.stack([c, a, b])])
    duration = torch.tensor([[.15, .225, .125], [.25, .1, .05]])
    split = coarse[:, [0, 0, 1, 1, 1, 2, 2]]
    pieces = torch.tensor([[.04, .11, .05, .075, .1, .025, .1], [.1, .15, .03, .02, .05, .02, .03]])
    actual = model.advance(h, coarse, duration)
    torch.testing.assert_close(actual, model.advance(h, split, pieces), rtol=1e-6, atol=2e-7)
    expected = []
    for i in range(2):
        state = h[i:i + 1]
        for pad, seconds in zip(coarse[i], duration[i]):
            whole = int(float(seconds) / .1 + 1e-6)
            for _ in range(whole):
                state = model.dyn.gru(onehot(pad[None, None], FACTORS), state[None].contiguous())[1][0]
            fraction = float(seconds) / .1 - whole
            if fraction > 1e-6:
                proposal = model.dyn.gru(onehot(pad[None, None], FACTORS), state[None].contiguous())[1][0]
                state = state + fraction * (proposal - state)
        expected.append(state[0])
    torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-6, atol=2e-7)


def test_self_observation_loss_updates_encoder_and_recurrence_without_mutating_parent():
    torch.manual_seed(776)
    parent = Dyn(FACTORS).eval()
    retained = copy.deepcopy(parent.state_dict())
    learner = continuous.Learner(parent, seed=13, batch=4, replay=4)
    for row in rows():
        learner.add(row)
    before = copy.deepcopy(learner.net.dyn.state_dict())
    for _ in range(3):
        assert learner.update()
    equal(retained, parent.state_dict())
    for prefix in ("enc.", "gru."):
        assert any(not torch.equal(v, learner.net.dyn.state_dict()[k]) for k, v in before.items() if k.startswith(prefix))
        grads = [p.grad for name, p in learner.net.dyn.named_parameters() if name.startswith(prefix) and p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)


def test_goal_enters_choice_cost_but_not_future_prediction():
    torch.manual_seed(777)
    model = continuous.Model(Dyn(FACTORS).eval())
    tok3, prev, foot3, pads, seconds = inputs(2)
    goal = tok3[:, 0].float() / 64
    before = model.predict(tok3, prev, foot3, pads, seconds).detach().clone()
    alternatives = pads[:, None].expand(-1, 2, -1, -1).clone()
    alternatives[:, 1, -1, 1] = 1 - alternatives[:, 1, -1, 1]
    durations = seconds[:, None].expand(-1, 2, -1).clone()
    scores = model.candidates(tok3, prev, foot3, alternatives, durations, goal)
    expected = torch.stack([-(model.predict(tok3, prev, foot3, alternatives[:, k], durations[:, k]) - goal).square().mean((1, 2, 3)) for k in range(2)], 1)
    torch.testing.assert_close(scores, expected, rtol=1e-6, atol=1e-7)
    changed_goal = model.candidates(tok3, prev, foot3, alternatives, durations, goal + 1)
    assert not torch.equal(scores, changed_goal)
    torch.testing.assert_close(before, model.predict(tok3, prev, foot3, pads, seconds), rtol=0, atol=0)


@pytest.mark.parametrize("shuffle", [False, True])
def test_nonempty_optimizer_replay_and_randomness_resume_the_exact_next_update(shuffle):
    torch.manual_seed(778)
    parent = Dyn(FACTORS).eval()
    learner = continuous.Learner(parent, seed=123, batch=4, replay=4, shuffle=shuffle)
    for row in rows():
        learner.add(row)
    assert learner.update() and learner.update()
    state = learner.state()
    assert state["optimizer"]["state"]
    restored = continuous.Learner(parent, seed=999, batch=2, replay=1, shuffle=shuffle, state=state)
    equal(state, restored.state())
    assert learner.update() and restored.update()
    equal(learner.state(), restored.state())
    assert learner.last_trace["indexes"] == restored.last_trace["indexes"]


@pytest.mark.parametrize("mode", ["hold", "ticks"])
def test_saved_dynamics_override_new_constructor_defaults_without_changing_the_next_update(mode):
    torch.manual_seed(785)
    parent = Dyn(FACTORS).eval()
    learner = continuous.Learner(parent, seed=65, batch=4, replay=4, dynamics=mode)
    for row in rows():
        learner.add(row)
    assert learner.update() and learner.update()
    state = learner.state()
    assert state["dynamics"] == mode
    restored = continuous.Learner(parent, seed=678, state=state, dynamics="ticks" if mode == "hold" else "hold")
    assert restored.net.dynamics == mode
    equal(state, restored.state())
    assert learner.update() and restored.update()
    equal(learner.state(), restored.state())
    assert learner.last_trace == restored.last_trace


def test_checkpoint_without_dynamics_keeps_the_historical_hold_semantics():
    torch.manual_seed(786)
    parent = Dyn(FACTORS).eval()
    legacy = continuous.Learner(parent, seed=66, batch=4, replay=4, dynamics="hold")
    for row in rows():
        legacy.add(row)
    assert legacy.update() and legacy.update()
    checkpoint = legacy.state()
    checkpoint.pop("dynamics")
    restored = continuous.Learner(parent, seed=999, state=checkpoint)
    assert restored.net.dynamics == "hold"
    equal(legacy.state(), restored.state())
    assert legacy.update() and restored.update()
    equal(legacy.state(), restored.state())
    assert legacy.last_trace == restored.last_trace


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_two_restores_own_optimizer_tensors_and_cannot_mutate_the_checkpoint(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA backend required")
    torch.manual_seed(781)
    parent = Dyn(FACTORS).eval()
    original = continuous.Learner(parent, device=device, seed=321, batch=4, replay=4)
    for row in rows():
        original.add(row)
    assert original.update() and original.update()
    checkpoint = original.state()
    retained = copy.deepcopy(checkpoint)
    first = continuous.Learner(parent, device=device, state=checkpoint)
    second = continuous.Learner(parent, device=device, state=checkpoint)
    second_before = second.state()
    assert first.update()
    equal(retained, checkpoint)
    equal(second_before, second.state())
    assert second.update()
    equal(first.state(), second.state())
    assert first.last_trace == second.last_trace


def test_replay_owns_observations_and_inference_does_not_change_learned_state():
    learner = continuous.Learner(Dyn(FACTORS).eval(), batch=2)
    row = rows(2)[0]
    learner.add(row)
    snapshot = learner.state()
    row["tok3"][:] = 0
    row["target"][:] = 0
    row["seconds"][:] = 100
    equal(snapshot, learner.state())
    tok3, prev, foot3, pads, seconds = inputs(2)
    with torch.no_grad():
        learner.net.predict(tok3, prev, foot3, pads, seconds)
        learner.net.candidates(tok3, prev, foot3, pads[:, None], seconds[:, None], tok3[:, -1].float() / 64)
    equal(snapshot, learner.state())


def test_stream_credits_the_observed_interval_not_a_stale_callback():
    emitted = []
    stream = continuous.Stream(FACTORS, 1, emitted.append, horizons=(0.1,))
    tok3, prev, foot3, _, _ = inputs(1)
    stream.observe(0, tok3.numpy(), prev.numpy(), foot3.numpy(), np.array([True]))
    stream.acknowledge_intervals(-30, [interval()])
    stream.observe(1, (tok3 + 1).numpy(), prev.numpy(), foot3.numpy(), np.array([False]))
    assert not emitted


def test_stream_stores_prior_observation_and_actual_mixed_pads_with_future_only_as_target():
    emitted = []
    stream = continuous.Stream(FACTORS, 1, emitted.append, horizons=(0.1,))
    tok3, prev, foot3, _, _ = inputs(1)
    original = tok3.numpy().copy()
    stream.observe(0, original, prev.numpy(), foot3.numpy(), np.array([True]))
    history = interval()
    stream.acknowledge_intervals(0, [history])
    future = (tok3 + 1).numpy()
    stream.observe(1, future, prev.numpy(), foot3.numpy(), np.array([False]))
    assert len(emitted) == 1
    row = emitted[0]
    np.testing.assert_array_equal(row["tok3"], original[0])
    np.testing.assert_array_equal(row["target"], future[0, -1])
    np.testing.assert_array_equal(row["pads"], [s["pad"] for s in history["segments"]])
    np.testing.assert_allclose(row["seconds"].sum(), 0.1, rtol=0, atol=1e-7)
    assert row["t"] == 0 and row["body"] == 0


def test_body_full_checkpoint_retains_consequence_state_and_frozen_published_weights(factory):
    agent = factory()
    populate(agent)
    legacy = observed(agent)
    agent.enable_consequence()
    agent.consequence.inbox.extend(rows(32))
    assert agent.update() and agent.update() and agent.update()
    agent.consequence.net.load_state_dict(agent.consequence.learner.net.state_dict())
    assert agent.update()
    agent.consequence.set_goal(0, 0)
    agent.consequence.enabled = True
    equal(legacy, observed(agent))
    path = agent.dir.parent / "learner.pt"
    agent.save(path).result()
    retained = agent.consequence.state()
    assert agent.update()
    expected = agent.consequence.state()
    resumed = factory(path)
    equal(retained, resumed.consequence.state())
    equal(legacy, observed(resumed))
    assert resumed.update()
    equal(expected, resumed.consequence.state())
    frozen = factory(path, learn=False)
    equal(retained, frozen.consequence.state())
    assert frozen.consequence.enabled
    assert not frozen.update()
    equal(retained, frozen.consequence.state())


def test_body_shuffled_arm_reaches_the_consequence_optimizer(tmp_path):
    agent, _ = make(tmp_path, n=1, learn=True, think=False, shuffle=True)
    try:
        agent.enable_consequence()
        assert agent.consequence.learner.shuffle
    finally:
        agent.disk.shutdown(wait=True)


@pytest.mark.parametrize("winner", [0, 7])
def test_remembered_goal_choice_becomes_executed_pad_without_pointer_replan_replacement(tmp_path, monkeypatch, winner):
    agent, _ = make(tmp_path, n=1, learn=False, think=False)
    try:
        agent.enable_consequence()
        agent.consequence.learner.add(rows(2)[0])
        agent.consequence.set_goal(0, 0)
        agent.consequence.enabled = True
        agent.eps = (0.0, 0.0)
        offered, sent = [], []

        def scores(tok3, prev, foot3, pads, seconds, goal):
            offered.append(pads.detach().cpu().clone())
            values = torch.zeros(1, pads.shape[1])
            values[:, winner] = 10
            return values

        def steer(t):
            agent.son[:] = True
            agent.sg[:] = [190, 160]

        monkeypatch.setattr(agent.consequence.net, "candidates", scores)
        monkeypatch.setattr(agent, "steer", steer)
        for _ in range(body.EVERY):
            sent.append(step(agent).cpu().numpy()[0])
        assert len(offered) == 1
        np.testing.assert_array_equal(np.stack(sent), offered[0][0, winner].numpy())
        assert not agent.closed[0]
        assert agent.counts["replans"] == 0
    finally:
        agent.disk.shutdown(wait=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend required")
def test_cuda_backward_after_frozen_read_updates_shared_recurrence():
    torch.manual_seed(779)
    learner = continuous.Learner(Dyn(FACTORS).eval(), device="cuda:0", seed=17, batch=4, replay=4)
    for row in rows():
        learner.add(row)
    before = copy.deepcopy(learner.net.dyn.state_dict())
    for _ in range(3):
        with torch.no_grad():
            x = continuous.batch(learner.data[:4], learner.device)
            prediction = learner.net.predict(x["tok3"], x["prev"], x["foot3"], x["pads"], x["seconds"])
            assert torch.isfinite(prediction).all()
        assert learner.update()
    for prefix in ("enc.", "gru."):
        assert any(not torch.equal(v, learner.net.dyn.state_dict()[k]) for k, v in before.items() if k.startswith(prefix))
    assert np.isfinite(learner.loss)
    state = learner.state()
    resumed = continuous.Learner(Dyn(FACTORS).eval(), device="cuda:0", seed=567, state=state)
    equal(state, resumed.state())
    assert learner.update() and resumed.update()
    equal(learner.state(), resumed.state())
    assert learner.last_trace == resumed.last_trace


def test_disk_replay_restores_immutable_prefixes_and_owns_rows(tmp_path):
    archive = continuous.DiskReplay(tmp_path / "archive")
    original = rows(4)
    for row in original:
        archive.append(row)
    checkpoint = archive.state()
    retained = copy.deepcopy(checkpoint)
    first = continuous.DiskReplay(tmp_path / "first", checkpoint)
    second = continuous.DiskReplay(tmp_path / "second", checkpoint)
    archive.append(rows(6)[-1])
    first.append(rows(8)[-1])
    original[0]["target"][:] = 0
    read = second[0]
    read["tok3"][:] = 0
    equal(retained, checkpoint)
    equal(rows(4), second[:])
    equal(rows(4), first[:4])
    assert len(archive) == len(first) == 5 and len(second) == 4
    assert first.state()["parts"][-1]["path"] != checkpoint["parts"][-1]["path"]
    second.append(rows(6)[-1])
    assert second.state()["parts"][-1]["path"] != first.state()["parts"][-1]["path"]
    equal(rows(4), continuous.DiskReplay(tmp_path / "old", checkpoint)[:])
    equal(rows(6)[-1], second[-1])
    with pytest.raises(IndexError):
        second[len(second)]


@pytest.mark.parametrize("fault", ["payload", "checksum", "offset", "truncate_payload", "truncate_index"])
def test_disk_replay_rejects_corrupted_source_evidence(tmp_path, fault):
    archive = continuous.DiskReplay(tmp_path / "archive")
    archive.append(rows(2)[0])
    checkpoint = archive.state()
    path = Path(checkpoint["parts"][0]["path"])
    if fault == "payload":
        with path.open("r+b") as f:
            f.seek(path.stat().st_size // 2)
            value = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([value[0] ^ 1]))
    elif fault in ("checksum", "offset"):
        with path.with_suffix(".idx").open("r+b") as f:
            start, length, digest = archive.record.unpack(f.read(archive.record.size))
            if fault == "offset":
                start += 1
            else:
                digest = bytes([digest[0] ^ 1]) + digest[1:]
            f.seek(0)
            f.write(archive.record.pack(start, length, digest))
    else:
        broken = path if fault == "truncate_payload" else path.with_suffix(".idx")
        with broken.open("r+b") as f:
            f.truncate(broken.stat().st_size - 1)
    with pytest.raises(ValueError):
        restored = continuous.DiskReplay(tmp_path / "restore", checkpoint)
        restored[0]


@pytest.mark.parametrize("shuffle", [False, True])
def test_disk_replay_migration_resume_and_bounded_reads_preserve_exact_update(tmp_path, monkeypatch, shuffle):
    torch.manual_seed(782)
    parent = Dyn(FACTORS).eval()
    memory = continuous.Learner(parent, seed=61, batch=4, replay=4, shuffle=shuffle)
    for row in rows():
        memory.add(row)
    assert memory.update() and memory.update()
    checkpoint = memory.state()
    disk = continuous.Learner(parent, seed=987, shuffle=shuffle, state=checkpoint, archive=tmp_path / "archive")
    descriptor = disk.state()["data"]
    assert descriptor["kind"] == "disk" and len(descriptor["parts"]) == 1
    equal(checkpoint["data"], disk.data[:])
    restored = continuous.Learner(parent, seed=567, shuffle=shuffle, state=disk.state())
    equal(disk.state(), restored.state())
    accessed = []
    getitem = continuous.DiskReplay.__getitem__

    def read(self, index):
        accessed.append(index)
        return getitem(self, index)

    monkeypatch.setattr(continuous.DiskReplay, "__getitem__", read)
    assert memory.update() and disk.update() and restored.update()
    assert len(accessed) == 2 * memory.batch
    assert all(isinstance(i, (int, np.integer)) for i in accessed)
    assert memory.last_trace == disk.last_trace == restored.last_trace
    expected, actual = memory.state(), disk.state()
    equal({k: v for k, v in expected.items() if k != "data"}, {k: v for k, v in actual.items() if k != "data"})
    equal(actual, restored.state())
    assert len(accessed) == 2 * memory.batch


def test_body_disk_checkpoint_branches_append_without_changing_retained_evidence(factory):
    agent = factory()
    agent.enable_consequence()
    agent.consequence.inbox.extend(rows(32))
    assert agent.update() and agent.update()
    path = agent.dir.parent / "learner.pt"
    agent.save(path).result()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    descriptor = checkpoint["consequence"]["learner"]["data"]
    assert descriptor["kind"] == "disk"
    resumed = factory(path)
    equal(agent.consequence.state(), resumed.consequence.state())
    extra = rows(34)[-1]
    agent.consequence.inbox.append(extra)
    resumed.consequence.inbox.append(extra)
    assert agent.update() and resumed.update()
    assert agent.consequence.learner.last_trace == resumed.consequence.learner.last_trace
    a, b = agent.consequence.state(), resumed.consequence.state()
    equal(a["published"], b["published"])
    equal({k: v for k, v in a["learner"].items() if k != "data"}, {k: v for k, v in b["learner"].items() if k != "data"})
    assert a["learner"]["data"]["parts"][-1]["path"] != b["learner"]["data"]["parts"][-1]["path"]
    equal(agent.consequence.learner.data[:], resumed.consequence.learner.data[:])
    frozen = factory(path, learn=False)
    assert len(frozen.consequence.learner.data) == 32
    equal(rows(32), frozen.consequence.learner.data[:])
    equal(checkpoint["consequence"], frozen.consequence.state())


def test_online_pending_queue_fails_before_discarding_evidence(tmp_path):
    online = continuous.Online(Dyn(FACTORS).eval(), 1, "cpu", "cpu", True, archive=tmp_path / "archive")
    row = rows(2)[0]
    for _ in range(4096):
        online.enqueue(row)
    with pytest.raises(RuntimeError, match="fell behind"):
        online.enqueue(row)
    assert len(online.inbox) == 4096
