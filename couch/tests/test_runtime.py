import copy
import json
import time

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from couch.adapter.base import Ack, Frame
from couch.adapter.sm64 import SPEC, frame_ns
from couch.adapter.sm64_process import STRICT_EXE
from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.memory.replay import LEDGER_KIND, LIVE_REASON, SCRIPTED_SOURCE, Replay, Table
from couch.memory.topomap import TopoMap
from couch.perception.encoder import Encoder
from couch.runtime import calib
from couch.runtime.actor import LAG, Actor
from couch.runtime.probe import neutral
from couch.runtime.publish import Ring, Staging, capture, flatten_params, inputs, write_blob
from couch.student.goal_encoder import FLAG, pack_flags
from couch.student.model import Student, logprob, sample
from couch.teacher.guards import decode_macro

NEUTRAL = neutral(SPEC)

P, R, C = 300, 15, 20
SIZES = [25] + [3] * 14
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")


def build(seed, dev):
    torch.manual_seed(seed)
    return Student(P, R, C, SPEC.factors, load("sm64")["student"]).to(dev).eval()


def random_x(dev, rng):
    x = inputs(P, dev, NEUTRAL)
    for k in ("F", "c", "goal_inputs", "flags", "node_desc", "desc_cur", "desc_goal"):
        x[k].normal_()
    x["nmask"][:, :16] = 1
    x["a_prev"][0] = torch.tensor((rng.random(15) * SIZES).astype(np.int16))
    return x


def set_x(x, src):
    for k, v in x.items():
        v.copy_(src[k])


class FakeAdapter:
    action_spec, native_fps, realtime, brief = SPEC, 30, False, ""

    def __init__(self, rng):
        self.frames = rng.integers(0, 256, (32, 240, 320, 3), np.uint8)
        self.frame_id, self.cmd, self.pending, self._acks, self.native = 0, 0, False, [], None

    def get_frame(self):
        if self.pending:
            self.frame_id, self.pending = self.frame_id + 3, False
            if self.native is not None:
                self.native += [self.frames[(self.frame_id - k) // 3 % 32] for k in (2, 1, 0)]
        return Frame(self.frame_id, frame_ns(self.frame_id), self.frames[self.frame_id // 3 % 32])

    def set_pad(self, a, tap_frames=2):
        self.get_frame()
        self.cmd, self.pending, ns = self.cmd + 1, True, frame_ns(self.frame_id)
        self._acks.append(
            Ack(self.cmd, ns, ns + tap_frames * 100_000_000 // 3 if (np.asarray(a)[1:] == 1).any() else None)
        )
        return self.cmd

    def acks(self):
        out, self._acks = self._acks, []
        return out


def test_flag_layout():
    f = pack_flags(0, np.zeros(8), 0, 0, 0, 0, 0, 0, 0, 1, 1, 1)
    assert f[FLAG["lag"]] == f[FLAG["nocontrol"]] == f[FLAG["target_source"]] == 1
    assert LAG == 26 and not f[28:].any()


def test_write_blob_versions(tmp_path):
    net = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 2))
    ref = torch.cat([p.detach().reshape(-1) for p in net.parameters()])
    flat = flatten_params(net)
    assert torch.equal(flat, ref) and all(p.data.data_ptr() >= flat.data_ptr() for p in net.parameters())
    flat.mul_(2)
    assert torch.equal(net[0].weight.detach().reshape(-1), 2 * ref[: net[0].weight.numel()])
    assert write_blob(flat, {"S": 0.5}, tmp_path) == 1
    assert write_blob(flat, {"S": 0.7}, tmp_path) == 2
    assert (tmp_path / "version").read_text() == "2"
    assert json.loads((tmp_path / "sidecar-2.json").read_text()) == {"S": 0.7, "version": 2}
    blob = torch.frombuffer(bytearray((tmp_path / "blob-2.bin").read_bytes()), dtype=torch.bfloat16)
    assert torch.equal(blob, flat.to(torch.bfloat16)) and not (tmp_path / "blob.tmp").exists()


@cuda
def test_publish_state_rebuild(tmp_path):
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    ticks = [random_x(dev, rng) for _ in range(133)]
    live, other = build(0, dev).to(torch.bfloat16), build(1, dev).to(torch.bfloat16)
    x, state, flat = inputs(P, dev, NEUTRAL), live.init_state(1, dev), flatten_params(live)
    gen = torch.Generator(dev)
    gen.manual_seed(3)
    graph, out = capture(live, x, state, gen)
    ring = Ring(x, 128)
    for xt in ticks[:130]:
        set_x(x, xt)
        graph.replay()
        ring.push(x)
    assert ring.n == 130 and state["t"].item() == 130
    write_blob(torch.cat([p.detach().reshape(-1) for p in other.parameters()]), {"S": 1.0}, tmp_path)
    stg = Staging(live, P)
    assert stg.poll(tmp_path) and not stg.poll(tmp_path) and stg.sidecar == {"S": 1.0, "version": 1}
    stg.gen.manual_seed(7)
    t0 = time.perf_counter()
    stg.rebuild(ring)
    stg.stream.synchronize()
    print(f"\nrebuild of 128 ticks: {(time.perf_counter() - t0) * 1e3:.0f} ms")
    assert stg.n == 130
    for xt in ticks[130:132]:
        set_x(x, xt)
        graph.replay()
        ring.push(x)
    stg.catch_up(ring)
    assert stg.n == 132
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ms = stg.swap(flat, state, gen)
    torch.cuda.synchronize()
    print(f"swap: {ms:.3f} ms on the tick thread, {(time.perf_counter() - t0) * 1e3:.2f} ms to completion")
    assert torch.equal(flat, stg.flat) and state["t"].item() == 130 and state["ring"][3].sum().item() == 128
    set_x(x, ticks[132])
    graph.replay()
    got = {k: out[k].clone() for k in ("h", "z", "logits", "a", "V1", "loc")}
    assert torch.equal(flat, flatten_params(other))
    rs, rg = other.init_state(1, dev), torch.Generator(dev)
    rg.manual_seed(7)
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        for xt in ticks[2:133]:
            o, rs = other.step(xt, rs, rg)
            a = sample(o["pi_logits"], other.unimix, rg)
    assert torch.equal(got["a"], a) and torch.equal(got["logits"], torch.cat(o["pi_logits"], -1).half())
    for k in ("h", "z", "V1", "loc"):
        assert torch.equal(got[k], o[k]), k
    assert state["t"].item() == rs["t"].item() == 131


@pytest.fixture(scope="module")
def enc():
    torch.set_num_threads(1)
    return Encoder("cuda:0") if torch.cuda.is_available() else None


@pytest.fixture
def cfg(monkeypatch):
    cfg = load("sm64")
    cfg["perception"]["pca"]["fit_at_s"] = 2
    monkeypatch.setattr(calib, "MAP_CALIB_S", 3)
    return cfg


def check_replay(replay, n, fit=20):
    m, t = replay.m, np.arange(n)
    assert len(replay) == n and (m["ambiguous"][:n] == 0).all()
    assert (m["a_exposure"][1:n] == m["a"][: n - 1]).all() and (m["a_exposure"][0] == NEUTRAL).all()
    assert (np.diff(m["cmd_id"][:n]) == 1).all() and m["cmd_id"][0] == 1 and (m["t"][:n] == t).all()
    assert (np.diff(m["capture_ns"][:n]) == 100_000_000).all() and (m["pre_pca"][:n] == (t < fit)).all()
    assert replay.hz_valid[: (n - 1) // 16 + 1].all() and np.isfinite(replay.hz[: (n - 1) // 16 + 1]).all()
    assert np.isfinite(m["logits"][:n].astype(np.float32)).all() and (m["mu_logprob"][:n] <= 0).all()
    idle = (t != fit + 1) & (m["goal_instance_id"][:n] == 0)
    assert (m["lag"][:n][t != fit] == 0).all() and (m["flags"][:n][idle] == 0).all()
    assert (m["node_id"][:n] >= 0).sum() == n - fit - 30 and (m["node_id"][:n][t < fit + 30] == -1).all()
    assert cv2.imdecode(np.frombuffer(replay.jpeg(n - 1), np.uint8), cv2.IMREAD_COLOR).shape == (240, 320, 3)


@cuda
def test_rgb_geometry_is_canonical_in_graph_flags_assessor_and_replay(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    cfg["perception"]["tracker"]["rgb"] = dict(enabled=True)
    adapter = FakeAdapter(np.random.default_rng(11))
    adapter.frames[:] = adapter.frames[0]
    replay = Replay(tmp_path / "replay", P, 15, 67, 64)
    actor = Actor(cfg, adapter, enc, build(0, enc.device), replay, enc.device, tmp_path)
    try:
        actor.queue_rgb([200, 200, 400, 400], 0)
        actor.run(3, pace=False)
        prior = actor.rgb_tracker.tf.copy()
        assert actor.rgb_tracker.active and not prior[3]
        actor.queue_rgb([400, 500, 800, 900], 1)
        actor.run(1, pace=False)
        expected = actor.kernel.h["rgb_state"][:8]
        torch.testing.assert_close(actor.x["tfeats"][0, 0].cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(actor.x["flags"][0, 8:16].cpu().float(), expected, rtol=0.01, atol=0.001)
        np.testing.assert_array_equal(actor.result["tracker"][0, :8], expected)
        np.testing.assert_array_equal(actor.result["f"][320:328], expected)
        np.testing.assert_array_equal(replay.m["tfeats"][3, 0], expected)
        np.testing.assert_allclose(replay.m["rgb_prior"][3], prior, atol=1e-4)
        assert replay.m["rgb_prior_active"][3] == replay.m["tgt_mask"][3, 0] == 1
        assert not np.allclose(replay.m["rgb_prior"][3, :3], replay.m["tfeats"][3, 0, :3])
        assert actor.tracker.counts[0] == 4 and actor.kernel.syncs == 4
    finally:
        actor.close()


@cuda
def test_settled_servo_eight_tick_hold_uses_causal_graph_exposures(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    cfg["perception"]["tracker"]["rgb"] = dict(enabled=True)
    cfg["perception"]["servo"].update(
        settle_ticks=4,
        measured_samples=5,
        unmeasured_hold_ticks=2,
        isolated_actions=True,
        balanced_bootstrap=True,
        balanced_axes_only=True,
        require_positive_area=True,
    )
    adapter = FakeAdapter(np.random.default_rng(12))
    adapter.frames[:] = adapter.frames[0]
    replay = Replay(tmp_path / "replay", P, 15, 67, 64)
    actor = Actor(cfg, adapter, enc, build(0, enc.device), replay, enc.device, tmp_path, "student")
    original = actor.servo.act
    actor.servo.act = lambda t, instance, goal_type, *args: original(t, 1, "navigate", *args)
    try:
        actor.queue_rgb([300, 300, 600, 600], 0)
        actor.run(1, pace=False)
        choice = actor.servo.choice
        assert actor.servo.hold_until == 8
        for t in range(1, 9):
            actor.run(1, pace=False)
            assert actor.result["effect_count"][choice] == max(0, t - 3)
            assert actor.result["effect_streak"][choice] == t
        assert (replay.m["a"][:8] == actor.servo.actions[choice]).all()
        assert (replay.m["a_exposure"][1:9] == replay.m["a"][:8]).all()
        assert (replay.m["scripted_source"][:8] == SCRIPTED_SOURCE.index("servo")).all()
        assert replay.m["override_mask"][:8].all() and not replay.m["mu_logprob"][:8].any()
        assert not replay.m["ambiguous"][:9].any() and actor.kernel.syncs == 9
        assert not np.array_equal(replay.m["a"][8], replay.m["a"][0])
    finally:
        actor.close()


@cuda
def test_motor_macro_bypasses_servo_and_records_complete_causal_action(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    cfg["teacher"]["motor"] = dict(enabled=True)
    cfg["perception"]["tracker"]["rgb"] = dict(enabled=True)
    adapter = FakeAdapter(np.random.default_rng(13))
    adapter.frames[:] = adapter.frames[0]
    replay = Replay(tmp_path / "replay", P, 15, 67, 64)
    actor = Actor(cfg, adapter, enc, build(0, enc.device), replay, enc.device, tmp_path, "student")
    macro = [dict(control="forward", value="hold", ms=800, **{"with": [dict(control="A", value="hold")]})]
    script, masks = decode_macro(macro, SPEC, cfg["runtime"]["tick_hz"], isolated=True)
    actor.macro, actor.macro_mask = script, masks
    calls = []
    actor.servo.act = lambda *args: calls.append(args[0])
    try:
        actor.queue_rgb([300, 300, 600, 600], 0)
        actor.run(9, pace=False)
        assert calls == [] and actor.macro_i == 8
        assert actor.motor_wait_until == 7 + 20 * cfg["runtime"]["tick_hz"]
        assert (replay.m["a"][:8] == script).all()
        assert (replay.m["a_exposure"][1:9] == script).all()
        assert (replay.m["scripted_source"][:8] == SCRIPTED_SOURCE.index("macro")).all()
        assert (replay.m["a"][8] == NEUTRAL).all()
        assert replay.m["scripted_source"][8] == SCRIPTED_SOURCE.index("injected")
        assert replay.m["override_mask"][:9].all() and not replay.m["mu_logprob"][:9].any()
        actor.motor_wait_until = actor.t
        actor.run(1, pace=False)
        assert calls == [9] and actor.macro_i == 8
        assert (replay.m["a_exposure"][9] == NEUTRAL).all()
        assert not replay.m["ambiguous"][:10].any() and actor.kernel.syncs == 10
    finally:
        actor.close()


@cuda
@pytest.mark.parametrize("auto_confirm", [False, True])
def test_transition_review_hold_completion_and_next_goal_in_actor(tmp_path, enc, cfg, auto_confirm):
    from couch.learn import rewards
    from couch.manager.candidates import Cand, success
    from couch.memory.replay import REQUEST_KIND, VERIFY_REASON

    torch.cuda.set_device(enc.device)
    cfg["perception"]["pca"]["fit_at_s"] = 1000
    cfg["perception"]["tracker"]["rgb"] = dict(enabled=True)
    cfg["teacher"]["verify"].update(transition_review_s=2, transition_wait_s=30)
    adapter = FakeAdapter(np.random.default_rng(14))
    before, after = adapter.frames[0].copy(), adapter.frames[1].copy()
    adapter.frames[:3], adapter.frames[3:] = before, after
    replay = Replay(tmp_path / "replay", P, 15, 67, 64)
    actor = Actor(cfg, adapter, enc, build(0, enc.device), replay, enc.device, tmp_path, "student", teacher=True)
    feature, embedding = np.eye(1, 128, dtype=np.float32)[0], np.eye(1, 256, dtype=np.float32)[0]
    target = dict(box=[300, 300, 600, 600], tgt_feat=feature, cx=0.45, cy=0.45, area=0.09, valid=1)
    first = Cand(
        "teacher",
        0,
        1,
        (None, None, None),
        "cross the visible opening",
        embedding,
        0,
        0,
        success(2, evidence="the view changes from the source side to the room beyond"),
        np.zeros(945, np.float32),
        targets=[target],
    )
    second = Cand(
        "teacher",
        0,
        2,
        (None, None, None, 2),
        "interact with the visible object",
        np.roll(embedding, 1),
        0,
        1,
        success(3, evidence="the object changes after interaction", target_track=2),
        np.ones(945, np.float32),
        targets=[target],
    )
    try:
        actor.map.calibrate(np.linspace(0.5, 1, 101), embedding, 0)
        actor.run(1, pace=False)
        initial = actor.manager.commit(first, actor.t, 0, actor.lf, [first], 0)
        actor.on_commit(initial, actor.t, 0)
        actor.run(25, pace=False)
        requests = actor.tab["requests"].rows
        jobs = requests[
            (requests["kind"] == REQUEST_KIND.index("VERIFY"))
            & (requests["reason"] == VERIFY_REASON.index("scene_change"))
        ]
        assert len(jobs) == 1 and actor.verifier.waiting(actor.t)
        job = jobs[0].copy()
        assert job["before_t"] == initial.t_start and job["after_t"] >= initial.t_start + 20
        assert replay.m["tfeats"][: actor.t, 0, 2].max() < 0.15
        assert not actor.ledger.events("completion") and actor.manager.active is initial
        actor.manager.teacher, actor.forced = second, True
        age = initial.age_ticks
        if auto_confirm:
            actor.nocontrol, actor.confirm, actor.tap_t = 1, 1, -(10**9)
            actor.controllability = lambda exposure, ambiguous: None
        held_from = int(job["after_t"]) + 1
        actor.run(2, pace=False)
        assert actor.manager.active is initial and initial.age_ticks == age and actor.forced
        held_to = actor.t
        assert (replay.m["a"][held_from:held_to] == NEUTRAL).all()
        assert replay.m["override_mask"][held_from:held_to].all()
        assert not replay.m["mu_logprob"][held_from:held_to].any()
        assert (replay.m["scripted_source"][held_from:held_to] == SCRIPTED_SOURCE.index("injected")).all()
        labels = Table.open(tmp_path / "replay", "verify_labels", "w")
        labels.append(
            instance=initial.instance_id,
            before_t=job["before_t"],
            after_t=job["after_t"],
            answer=1,
            query_t=actor.t,
        )
        actor.run(2, pace=False)
        (completed,) = actor.ledger.events("completion")
        (crossing,) = actor.ledger.events("crossing")
        done_t = int(completed["t"])
        assert completed["instance"] == crossing["instance"] == initial.instance_id
        assert completed["paid"] == 1 and completed["confirmation"] == 1 and not completed["soft"]
        assert replay.m["goal_instance_id"][done_t] == initial.instance_id
        assert actor.manager.active.schema_id == second.schema_id and not actor.verifier.waiting(actor.t)
        assert replay.m["goal_instance_id"][done_t + 1] == actor.manager.active.instance_id
        attempt = actor.tab["attempts"].rows[0]
        assert attempt["outcome"] == 0 and attempt["t_end"] == done_t
        assert attempt["successor"] == actor.manager.active.instance_id
        win = {key: value[: actor.t][None] for key, value in replay.m.items()}
        credit = rewards.labels(win, None, cfg, 0, ledger=actor.ledger)
        assert credit["completion_paid"].sum() == 1 and credit["completion_paid"][0, done_t]
        assert (replay.m["a_exposure"][1 : actor.t] == replay.m["a"][: actor.t - 1]).all()
        assert actor.kernel.syncs == actor.t and not replay.m["ambiguous"][: actor.t].any()
    finally:
        actor.close()


@cuda
def test_actor_latency_budget(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    rng = np.random.default_rng(0)
    replay = Replay(tmp_path / "replay", P, 15, 67, 512)
    student, pub = build(0, enc.device), tmp_path / "pub"
    actor = Actor(cfg, FakeAdapter(rng), enc, student, replay, enc.device, tmp_path, "student", pub)
    stats = actor.run(300, pace=False)
    print(f"\nactor fake adapter, student policy, 300 unpaced ticks: {stats}")
    write_blob(actor.flat, {"S": 1.0}, tmp_path / "pub")
    stats2 = actor.run(40)
    assert actor.ring.n == actor.t and actor.kernel.syncs == actor.t
    for key, value in actor.ring.x.items():
        torch.testing.assert_close(value[(actor.t - 1) % actor.ring.L], actor.x[key][0], rtol=0, atol=0)
    actor.close()
    saved = actor.map.load(tmp_path / "map" / "snapshot.npz")
    assert saved.t == (actor.t - 1) // actor.snap_every * actor.snap_every
    assert (saved.last_t <= saved.t).all() and actor.snaps == 6
    print(f"after publish, 40 ticks paced at 10 Hz: swaps {stats2['swaps']} ms, {stats2}")
    check_replay(replay, len(replay))
    assert stats["p99"] < 40 and len(stats2["swaps"]) == 1 and actor.staging.version == 1
    assert stats["lag"] <= 1 and stats2["lag"] == stats["lag"]
    assert (replay.m["mu_logprob"][:300] > np.log(0.01 / 25)).all()


@cuda
def test_actor_uniform_policy(tmp_path, enc, cfg):
    rng = np.random.default_rng(1)
    replay = Replay(tmp_path / "replay", P, 15, 67, 128)
    actor = Actor(cfg, FakeAdapter(rng), enc, build(0, enc.device), replay, enc.device, tmp_path)
    stats = actor.run(100, pace=False)
    print(f"\nuniform policy 100 ticks: {stats}")
    check_replay(replay, 100)
    a = replay.m["a"][:100]
    assert (a[:, 0] < 25).all() and (a[:, 1:] < 3).all() and len(np.unique(a[:, 0])) > 10
    rep = np.concatenate([[0], replay.m["lag"][:99]]) > 0
    mu = replay.m["mu_logprob"][:100]
    assert np.allclose(mu[~rep], np.log(1 / np.array(SIZES))) and (mu[rep] == 0).all()


@cuda
def test_tick_map_append_merge_remove(tmp_path, enc, cfg):
    cfg["map"]["max_nodes"] = 8
    replay = Replay(tmp_path / "replay", P, 15, 67, 128)
    actor = Actor(cfg, FakeAdapter(np.random.default_rng(32)), enc, build(32, enc.device), replay, enc.device, tmp_path)
    actor.run(21, pace=False)
    desc = actor.result["desc"][0].copy()
    topo = TopoMap(cfg["map"], cfg["runtime"]["tick_hz"])
    topo.calibrate(np.linspace(0.5, 1, 101), -desc, actor.t)
    kernel = actor.kernel
    kernel.h["map_mode"].fill_(1)
    kernel.h["loc_enabled"].zero_()

    def check():
        kernel.map(topo)
        alive = np.flatnonzero(topo.merged_into[: topo.next_id] == -1)
        assert np.array_equal(kernel.map_ids[: len(alive)], alive)
        assert (kernel.map_ids[len(alive) :] == -1).all()
        assert np.array_equal(kernel.h["views"].numpy()[: len(alive)], topo.views[alive])
        assert np.array_equal(kernel.h["view_mask"].numpy()[: len(alive)].sum(1), topo.view_count[alive])
        assert not kernel.h["view_mask"][len(alive) :].any()
        out = kernel.replay()
        cos = np.full((topo.next_id, topo.cfg["max_views"]), -2, np.float32)
        cos[alive] = out["cos"][: len(alive)]
        packed, view = out["selected"].astype(int)
        selected = (-1 if packed < 0 else int(kernel.map_ids[packed]), int(view))
        ref = copy.deepcopy(topo)
        expected = ref.localize(out["desc"][0], None, topo.t + 1)
        assert topo.localize(out["desc"][0], None, topo.t + 1, cos=cos, selected=selected) == expected
        snapshot = ref.snapshot()
        for key, value in topo.snapshot().items():
            assert np.array_equal(value, snapshot[key]), key

    check()
    topo._birth(desc, topo.t)
    check()
    other = np.roll(desc, 1)
    topo._birth(other, topo.t)
    topo.localize(other, None, topo.t + 1, False, True)
    check()
    topo._merge(0, 1)
    check()
    topo._remove(2, -2)
    check()
    topo._birth(-other, topo.t)
    check()
    actor.close()


@cuda
def test_actor_m1_fake(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    rng = np.random.default_rng(2)
    script = np.zeros((200, 15), np.int16)
    script[:90, 0] = rng.integers(0, 25, 90)
    script[:90, 1:] = rng.integers(0, 3, (90, 14)) * (rng.random((90, 14)) < 0.2)
    script[90:, 0] = 22
    replay, pub = Replay(tmp_path / "replay", P, 15, 67, 256), tmp_path / "pub"
    student = build(0, enc.device)
    actor = Actor(cfg, FakeAdapter(rng), enc, student, replay, enc.device, tmp_path, "student", pub, script)
    stats = actor.run(90, pace=False)
    m, t = replay.m, np.arange(90)
    assert actor.fit_t == 20 and actor.cal_t == 50 and actor.pca is not None and (tmp_path / "pca.pt").exists()
    assert (m["pre_pca"][:90] == (t < 20)).all() and (m["a"][:90] == script[:90]).all()
    assert (m["scripted"][:90] == 1).all() and (m["mu_logprob"][:90] == 0).all()
    assert (m["override_mask"][:90] == 1).all() and not m["flags"][:90, 28:].any()
    assert (m["node_id"][:50] == -1).all() and (m["node_id"][50:90] >= 0).all()
    assert (m["planner_ids"][51:90, 0] >= 0).all()
    assert m["new_node"][50] == 1 and m["view_idx"][50] == 0 and (m["visits"][50:90] >= 1).all()
    assert (m["planner_feats"][51:90, 0, 0] > 0).all() and actor.snaps == 1
    assert (tmp_path / "map" / "snapshot.npz").exists()
    assert actor.ctrl == 1.0 and not actor.armed and stats["lag"] <= 1
    actor.reset_event()
    assert actor.map.events == 4
    write_blob(actor.flat, {"S": 1.0, "idm_armed": True, "f_star": 0, "loc_cos": 0.9}, pub)
    stats2 = actor.run(40)
    actor.close()
    assert len(stats2["swaps"]) == 1 and actor.armed and actor.f_star == 0 and actor.loc_on and actor.ctrl != 1.0
    assert (m["a_exposure"][90] == NEUTRAL).all() and (m["a_exposure"][91:130] == script[90:129]).all()
    assert (m["a"][90:130, 0] == 22).all() and (m["node_id"][90:130] >= 0).all() and len(actor.sidecars) == 1
    assert (m["a_exposure"][1:90] == script[:89]).all() and (np.diff(m["cmd_id"][:130]) == 1).all()


def box_feat(F, box, R=R, C=C):
    ry, rx = (np.arange(R) + 0.5) * 1000 / R, (np.arange(C) + 0.5) * 1000 / C
    inside = ((ry >= box[0]) & (ry < box[2]))[:, None] & ((rx >= box[1]) & (rx < box[3]))[None]
    return np.asarray(F, np.float32)[inside.ravel()].mean(0)


@cuda
def test_actor_live_fake(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    rng = np.random.default_rng(4)
    replay = Replay(tmp_path / "replay", P, 15, 67, 400)
    script = np.tile(NEUTRAL, (55, 1))
    script[:, 0] = rng.integers(0, 25, 55)
    student = build(0, enc.device)
    actor = Actor(
        cfg, FakeAdapter(rng), enc, student, replay, enc.device, tmp_path, "student", None, script, Assessor(), True
    )
    stars, lives = [58, 748, 133, 893], [68, 118, 133, 178]
    els = [
        dict(name="stars", box_2d=stars, type="counter", polarity="+", progress=True, lives=False, value=0),
        dict(name="lives", box_2d=lives, type="counter", polarity="+", progress=False, lives=True, value=4),
    ]
    (tmp_path / "hud_schema.json").write_text(
        json.dumps(dict(t=0, elements=els, root_elems=["stars"], root_slots=[0], root_verify_text=None))
    )
    (tmp_path / "controls.json").write_text(json.dumps(dict(confirm="A", pause="START", camera=[], controls=[])))
    hl = Table.open(tmp_path / "replay", "hud_labels", "w")
    hl.append(
        t=10,
        vals=np.array([0, 4] + [0] * 6, np.float32),
        mask=np.array([1, 1] + [0] * 6, np.uint8),
        hud_changed=0,
        query_t=12,
    )
    actor.run(60, pace=False)
    m = replay.m
    assert actor.elements[0]["name"] == "stars" and actor.confirm == 1 and (m["hud_mask"][30:60, :2] == 1).all()
    assert m["hud_feat"][59].astype(np.float32).any() and m["hud_vals"][59, 1] == 4 and m["hud_val_mask"][59, 1] == 1
    ct = Table.open(tmp_path / "replay", "contracts", "w")
    boxes, feats, valid = np.full((6, 4), -1, np.int16), np.zeros((6, 128), np.float16), np.zeros(6, np.uint8)
    boxes[0], feats[0], valid[0] = [300, 300, 700, 700], box_feat(m["F"][55], [300, 300, 700, 700]), 1
    enc_in = np.zeros(945, np.float16)
    enc_in[:256] = 1 / 16
    ct.append(
        proposal_id=0,
        schema_id=1,
        issued_t=58,
        sent_frame_t=55,
        tag_instance=0,
        ttl_s=60,
        source=0,
        family=0,
        type=2,
        success=0,
        elem=0,
        elem_name=b"stars",
        k=1,
        node=-1,
        target_node=-1,
        hops_at_start=-1,
        parent=-1,
        pre_at_node=-1,
        pre_elem=-1,
        pre_min=0,
        stale=0,
        justification=b"",
        text=b"collect a star",
        evidence=b"star +1",
        macro=json.dumps([dict(control="forward", value="hold", ms=500)]).encode(),
        e_g=enc_in[:256].astype(np.float32),
        encoder_inputs=enc_in,
        boxes=boxes,
        tgt_feats=feats,
        tgt_valid=valid,
    )
    actor.run(20, pace=False)
    g = actor.manager.active
    assert g is not None and g.text == "collect a star" and g.instance_id == 1 and g.t_start == 60
    at = Table.open(tmp_path / "replay", "attempts", "r").rows
    assert len(at) == 1 and at["instance"][0] == 1 and at["proposal_id"][0] == 0 and at["outcome"][0] == -1
    assert (m["goal_instance_id"][61:80] == 1).all() and (m["tgt_mask"][61:80, 0] == 1).all()
    assert (m["flags"][61:80, 0:8].argmax(1) == 2).all() and np.isfinite(m["psi"][61:80]).all()
    override = m["override_mask"][61:80].astype(bool)
    assert override.any() and not m["mu_logprob"][61:80][override].any()
    assert (m["scripted"][61:80] == override.any(1)).all() and not m["flags"][61:80, 28:].any()
    tf, requests = np.zeros((6, 8), np.float32), actor.tab["requests"]
    actor.lost_x, before = False, len(requests)
    for lost in (1, 1, 0, 1):
        tf[0, 3] = lost
        actor.triggers(actor.t, actor.map.cur, False, False, tf, valid)
    rows = requests.rows[before:]
    lost_rows = rows[rows["reason"] == LIVE_REASON.index("target_lost")]
    assert len(lost_rows) == 2 and (lost_rows["instance"] == g.instance_id).all()
    hl.append(
        t=88,
        vals=np.array([1, 4] + [0] * 6, np.float32),
        mask=np.array([1, 1] + [0] * 6, np.uint8),
        hud_changed=0,
        query_t=89,
    )
    actor.run(30, pace=False)
    actor.close()
    led = Table.open(tmp_path / "replay", "ledger", "r").rows
    comp = led[led["kind"] == LEDGER_KIND.index("completion")]
    assert len(comp) == 1 and comp["instance"][0] == 1 and comp["t"][0] == 88 and comp["paid"][0] == 1
    assert m["goal_instance_id"][88] == 1 and m["goal_instance_id"][60] == 0
    assert comp["confirmation"][0] == 0 and comp["elem_name"][0] == b"stars" and comp["k"][0] == 1
    at = Table.open(tmp_path / "replay", "attempts", "r").rows
    assert at["outcome"][0] == 0 and at["t_end"][0] == 88 and (m["goal_instance_id"][89:110] != 1).all()
    stats = json.loads((tmp_path / "actor_stats.json").read_text())
    assert stats["t"] >= 100 and stats["tracker"]["ticks"] > 0
    assert (m["ledger_flags"][94:110, 0] > 0).all() and (m["ledger_flags"][61:88, 0] == 0).all()


@cuda
@pytest.mark.skipif(not STRICT_EXE.exists(), reason="no SM64 build")
def test_actor_sm64_smoke(tmp_path, enc, cfg):
    from couch.adapter.sm64 import Sm64

    replay = Replay(tmp_path / "replay", P, 15, 67, 512)
    game = Sm64(tmp_path / "game", seed=1)
    try:
        actor = Actor(cfg, game, enc, build(0, enc.device), replay, enc.device, tmp_path, "student")
        stats = actor.run(300, pace=False)
    finally:
        game.close()
    print(f"\nactor real SM64, student policy, 300 ticks: {stats}")
    check_replay(replay, 300)
    assert stats["p99"] < 40 and actor.stats()["nodes"] >= 1


@cuda
def test_macro_behavior_logprob_zero(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    macro = [
        dict(control="forward", value="hold", ms=1000),
        dict(control="A", value="tap", ms=300),
        dict(control="C_LEFT", value="hold", ms=500),
    ]
    script, masks = decode_macro(macro, SPEC, cfg["runtime"]["tick_hz"])
    assert script.shape == (18, 15) and script[0, 0] == 22 and script[10, 1] == 1 and (script[13:, 7] == 2).all()
    replay = Replay(tmp_path / "replay", P, 15, 67, 64)
    adapter, student = FakeAdapter(np.random.default_rng(3)), build(0, enc.device)
    actor = Actor(cfg, adapter, enc, student, replay, enc.device, tmp_path, "student")
    actor.macro, actor.macro_mask = script, masks
    actor.run(30, pace=False)
    m = replay.m
    rows = m["scripted_source"][:30] == 2
    override = m["override_mask"][:30][rows].astype(bool)
    assert rows.sum() >= 16 and (override.sum(1) == 1).all()
    assert not m["mu_logprob"][:30][rows][override].any()
    assert (m["mu_logprob"][:30][rows][~override] < 0).all()
    assert not m["flags"][:30, 28:].any()


@cuda
def test_behavior_logprob_override_mask(tmp_path, enc, cfg):
    torch.cuda.set_device(enc.device)
    replay = Replay(tmp_path / "replay", P, 15, 67, 64)
    student = build(0, enc.device)
    actor = Actor(cfg, FakeAdapter(np.random.default_rng(5)), enc, student, replay, enc.device, tmp_path, "student")
    steer = NEUTRAL.copy()
    steer[0] = 22
    actor.servo.act = lambda *a, **k: steer
    actor.run(30, pace=False)
    m = replay.m
    rows = np.flatnonzero(m["scripted_source"][:30] == SCRIPTED_SOURCE.index("servo"))
    override = m["override_mask"][rows].astype(bool)
    assert len(rows) >= 25 and override[:, 0].all() and not override[:, 1:].any()
    assert (m["scripted"][rows] == 1).all() and (m["a"][rows, 0] == steer[0]).all()
    assert (m["mu_logprob"][rows, 0] == 0).all()
    lg = torch.from_numpy(m["logits"][rows].astype(np.float32)).split(student.sizes, -1)
    a = torch.from_numpy(m["a"][rows].astype(np.int64))
    lp = logprob(list(lg), a, student.unimix, torch.from_numpy(m["pause_mask"][rows])).numpy()
    pressed = m["a"][rows, 1:] != NEUTRAL[1:]
    assert pressed.any()
    assert (m["mu_logprob"][rows][:, 1:][pressed] < 0).all()
    np.testing.assert_allclose(m["mu_logprob"][rows][:, 1:], lp[:, 1:], atol=1e-3)


@cuda
def test_student_practice_runs_published_policy_without_servo_and_keeps_mu(tmp_path, enc, cfg):
    from couch.manager.candidates import Cand, success

    torch.cuda.set_device(enc.device)
    cfg["perception"]["pca"]["fit_at_s"] = 1000
    cfg["teacher"]["motor"] = dict(enabled=True, student_practice=True, settle_wait_s=2)
    cfg["teacher"]["eps_macro"].update(start=0.5, end=0.5)
    adapter = FakeAdapter(np.random.default_rng(17))
    adapter.frames[:] = adapter.frames[0]
    replay = Replay(tmp_path / "replay", P, 15, 67, 64)
    student = build(0, enc.device)
    actor = Actor(cfg, adapter, enc, student, replay, enc.device, tmp_path, "student", teacher=True)
    feature, embedding = np.eye(1, 128, dtype=np.float32)[0], np.eye(1, 256, dtype=np.float32)[0]
    target = dict(box=[300, 300, 600, 600], tgt_feat=feature, cx=0.45, cy=0.45, area=0.09, valid=1)
    candidate = Cand(
        "teacher",
        0,
        1,
        (None, None, None),
        "cross the visible opening",
        embedding,
        0,
        0,
        success(2, evidence="the view changes from the source side to the room beyond"),
        np.zeros(945, np.float32),
        targets=[target],
    )
    try:
        actor.map.calibrate(np.linspace(0.5, 1, 101), embedding, 0)
        actor.run(1, pace=False)
        inst = actor.manager.commit(candidate, actor.t, 0, actor.lf, [candidate], 0)
        actor.on_commit(inst, actor.t, 0)
        start = actor.t
        actor.control_trial([dict(control="forward", value="hold", ms=200)], start, inst.instance_id, False)
        calls = []
        actor.servo.act = lambda *args: calls.append(args[0])
        actor.run(3, pace=False)
        m, rows = replay.m, np.arange(start, start + 2)
        assert calls == []
        assert m["motor_trial"][rows].all() and not m["motor_trial"][start + 2]
        assert (m["scripted_source"][rows] == SCRIPTED_SOURCE.index("none")).all()
        assert not m["override_mask"][rows].any()
        assert (m["goal_instance_id"][start : start + 3] == inst.instance_id).all()
        assert m["scripted_source"][start + 2] == SCRIPTED_SOURCE.index("injected")
        assert (m["a"][start + 2] == NEUTRAL).all()
        assert (m["a_exposure"][rows + 1] == m["a"][rows]).all()
        lg = torch.from_numpy(m["logits"][rows].astype(np.float32)).split(student.sizes, -1)
        a = torch.from_numpy(m["a"][rows].astype(np.int64))
        pause = torch.from_numpy(m["pause_mask"][rows])
        expected = logprob(list(lg), a, student.unimix, pause).numpy()
        np.testing.assert_allclose(m["mu_logprob"][rows], expected, atol=1e-3)
        assert (m["mu_logprob"][rows][~pause.numpy().astype(bool)] < 0).all()
    finally:
        actor.close()
