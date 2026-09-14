from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.adapter.base import Ack, Frame
from couch.adapter.sm64 import SPEC, Sm64, frame_ns
from couch.configs import load
from couch.learn import motor, rewards
from couch.memory.replay import SCRIPTED_SOURCE, TABLES, Replay
from couch.runtime import actor as runtime
from couch.runtime.actor import LAG, Actor
from couch.runtime.probe import neutral
from couch.teacher.guards import decode_macro


class Bridge:
    def __init__(self):
        self.tick, self.frames, self.commands = 0, deque(), []

    def send_act_frame(self, sx, sy, buttons, repeat):
        self.commands.append((sx, sy, buttons, repeat))
        self.tick += repeat
        self.frames.append((np.full((240, 320, 3), self.tick, np.uint8), self.tick, b""))

    def recv_frame(self):
        return self.frames.popleft()


def setup(tmp_path, monkeypatch, costs=(0.12, 0.02, 0.02), realtime=False, tail=0):
    clock, costs = [0.0], deque(costs)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(perf_counter=lambda: clock[0], sleep=lambda _: None))
    game = Sm64.__new__(Sm64)
    game.proc, game.pending, game.cmd, game._acks, game.native = Bridge(), 0, 0, [], None
    game.repeat, game.realtime = 3, realtime
    game.frame = Frame(0, 0, np.zeros((240, 320, 3), np.uint8))
    actor, cfg = Actor.__new__(Actor), load("sm64")
    cfg["teacher"]["motor"] = dict(enabled=True, settle_wait_s=0)
    actor.cfg, actor.hz, actor.tick_ns, actor.tap_frames = cfg, 10, 100_000_000, 2
    actor.adapter = (
        game
        if realtime is not None
        else SimpleNamespace(get_frame=game.get_frame, acks=game.acks, set_pad=game.set_pad)
    )
    actor.error, actor.t, actor.prev_ns, actor.prev_id = None, 0, None, -1
    actor.lag_prev, actor.n_lag, actor.n_wall_late, actor.ms = 0, 0, 0, 999
    actor.lag_budget, actor.dominant, actor.neutral = 100, 0.6, neutral(SPEC)
    actor.a, actor.applies, actor.actions = actor.neutral.copy(), [], {}
    actor.replay = Replay(tmp_path / "replay", 1, 15, 67, 16)
    actor.replay.goals[1]["valid"] = 1
    actor.map = SimpleNamespace(cur=-1, view_idx=-1, hops=lambda *_: -1, births=0, n_alive=0, tau_loc=None)
    actor.pca, actor.cal_t, actor.n_moving, actor.snap_every = object(), 10**9, 0, 50
    actor.calib = SimpleNamespace(push_cos=lambda *_: None)
    actor.rgb_tracker, actor.teacher, actor.loc_on = None, False, False
    actor.result, actor.new_t, actor.entry_t, actor.reacq = None, -100, 0, False
    actor.effects = SimpleNamespace(reset_pending=False)
    actor.tracker = SimpleNamespace(sync=lambda *_: None)
    actor.raw_hud = SimpleNamespace(push=lambda *_: None)
    actor.boxes = []
    actor.hud = SimpleNamespace(current=lambda _: (np.zeros(8), np.zeros(8), np.zeros(8)))
    goal = SimpleNamespace(instance_id=1, type=0, target_source=0)
    actor.manager = SimpleNamespace(active=goal, tick=lambda *_a, **_k: None, next_id=2)
    actor.verifier = SimpleNamespace(
        inst=goal,
        f0=None,
        t0=0,
        hist=[],
        waiting=lambda _: False,
        resolve=lambda: None,
        check=lambda *_: None,
        provisional_due=lambda _: [],
    )
    actor.f_win, actor.psi_hist, actor.nocontrol, actor.n_nocontrol = [], [], 0, 0
    actor.script, actor.policy, actor.motor, actor.bootstrap_until = None, "student", True, 0
    actor.macro, actor.macro_mask = decode_macro([dict(control="A", value="tap", ms=200)], SPEC, 10, isolated=True)
    actor.macro_i, actor.motor_wait_until = 0, 0
    actor.policy_trial_start, actor.policy_trial_until, actor.policy_trial_instance = 0, 0, 0
    actor.servo = SimpleNamespace(actions=np.tile(actor.neutral, (1, 1)), act=lambda *_: None)
    actor.pause_names, actor.buttons, actor.confirm, actor.ctrl, actor.last_inject = set(), {}, None, 1.0, 0
    actor.override_total, actor.lf = np.zeros(15), np.zeros(16)
    actor.sizes = np.array([25] + [3] * 14)
    actor.ctl, actor.pending, actor.swaps = cfg["runtime"]["controllability"], False, []
    actor.minutes, actor.snaps, actor.tab = [], 0, {"ledger": []}
    actor.sidecar = {}
    actor.armed, actor.last_pause_t = False, -100
    for name in ("calibrate", "ingest", "ledger_inputs", "controllability", "hud_reads", "triggers", "decide"):
        setattr(actor, name, lambda *_: None)
    actor.control_class = lambda a: (a[0] != 12, False, False)
    actor.student_proposal, actor.f_window = lambda _: None, lambda: None
    actor.life, actor.boundary = lambda *_: False, lambda *_: False

    def write_stats(_):
        clock[0] += tail

    actor.write_stats = write_stats
    actor.cpu = dict(hud_mask=torch.zeros(1, 8), a_prev=torch.zeros(1, 15), flags=torch.zeros(1, 32))

    def goal_inputs(_t, _node, _tf, _mask, lag):
        actor.cpu["flags"][0, LAG] = lag
        return None, -1

    actor.goal_inputs = goal_inputs
    shapes = dict(
        effect_reset=(),
        mgr_desc=(1, 256),
        candidates=(1, 12, 945),
        rgb=(1, 240, 320, 3),
        crops=(1, 8, 3, 64, 64),
        hud_vals=(8,),
        hud_mask=(8,),
        tail=(4,),
        dt=(),
        tick=(),
        exposure=(15,),
        ambiguous=(),
        pause=(1, 15),
        map_mode=(),
        loc_enabled=(),
    )
    graph = SimpleNamespace(h={k: torch.zeros(shape) for k, shape in shapes.items()}, map=lambda _: None)

    def replay():
        clock[0] += costs.popleft()
        action = actor.neutral.copy()
        action[0] = 14
        return dict(
            tracker=np.zeros((6, 12)),
            tracker_hist=np.zeros((6, 50)),
            tracker_counts=np.zeros(4),
            F=np.zeros((1, 1, 128)),
            c=np.zeros((1, 192)),
            desc=np.zeros((1, 256)),
            camera=np.zeros(1, bool),
            loc=np.zeros((1, 4)),
            psi=np.zeros(1),
            f=np.zeros(372),
            tgt_feat=np.zeros((6, 128)),
            tfeats=np.zeros((6, 8)),
            tgt_mask=np.zeros(6, np.uint8),
            a=action[None],
            mu=np.full((1, 15), -1.0),
            effects=np.zeros((1, 3)),
            effect_count=np.zeros(1),
            trusted=np.zeros(1, bool),
            h=np.zeros((1, 3072)),
            z=np.zeros((1, 2048)),
            hud_feat=np.zeros((1, 8, 128)),
            logits=np.zeros((1, 67)),
            flags=actor.cpu["flags"].numpy().copy(),
            V=np.zeros((2, 1)),
        )

    graph.replay, actor.kernel = replay, graph
    return actor, game


def eligible_episode(actor):
    clips = np.zeros(1, TABLES["clip_labels"])
    clips["instance"], clips["kind"], clips["within"], clips["weight"] = 1, 2, 1, 1
    clips["t_end"], clips["query_t"] = 2, 3
    return motor.episodes(actor.replay, clips, np.zeros(0, TABLES["ledger"]), actor.cfg)


@pytest.mark.parametrize("realtime", [False, True, None])
def test_slow_fresh_step_preserves_lockstep_tap_release_and_realtime_fallback(tmp_path, monkeypatch, realtime):
    actor, game = setup(tmp_path, monkeypatch, realtime=realtime)
    stats = actor.run(3, pace=False)
    m = actor.replay.m
    np.testing.assert_allclose(m["ms"][:3], [120, 20, 20], atol=1e-4)
    np.testing.assert_array_equal(m["capture_ns"][:3], [0, frame_ns(3), frame_ns(6)])
    np.testing.assert_array_equal(m["a_exposure"][1:3], m["a"][:2])
    assert not m["ambiguous"][:3].any() and game.proc.tick == 9
    assert stats["wall_late"] == actor.stats()["wall_late"] == 1
    assert actor.macro_i == 2 and m["override_mask"][:2].all() and not m["mu_logprob"][:2].any()
    if realtime is False:
        assert m["a"][:3, 1].tolist() == [1, 0, 0]
        assert m["scripted_source"][:3].tolist() == [2, 2, 0]
        assert not m["lag"][:3].any() and not m["flags"][:3, LAG].any() and stats["lag"] == 0
        assert eligible_episode(actor) == [(0, 2, 1)]
    else:
        assert m["a"][:3, 1].tolist() == [1, 1, 0]
        assert m["scripted_source"][:3].tolist() == [2, 4, 2]
        assert m["lag"][:3].tolist() == [1, 0, 0] and stats["lag"] == 1
        assert m["flags"][:3, LAG].tolist() == [0, 1, 0]
        assert eligible_episode(actor) == []


@pytest.mark.parametrize("realtime", [False, True])
def test_post_action_wall_overrun_is_recorded_on_same_step_without_sync_repeat(tmp_path, monkeypatch, realtime):
    actor, _ = setup(tmp_path, monkeypatch, costs=(0.02, 0.02, 0.02), tail=0.12, realtime=realtime)
    stats = actor.run(3, pace=False)
    np.testing.assert_allclose(actor.replay.m["ms"][:3], [140, 20, 20], atol=1e-4)
    assert stats["wall_late"] == 1 and stats["lag"] == int(realtime)
    assert actor.replay.m["a"][:2, 1].tolist() == [1, int(realtime)]
    assert eligible_episode(actor) == ([] if realtime else [(0, 2, 1)])


def test_sync_stale_frame_still_repeats_masks_and_rejects_motor_credit(tmp_path, monkeypatch):
    actor, game = setup(tmp_path, monkeypatch, costs=(0.02, 0.02, 0.02))
    actor.tick()
    get_frame, last_frame, calls = game.get_frame, game.frame, []

    def stale_once():
        calls.append(1)
        return last_frame if len(calls) == 1 else get_frame()

    game.get_frame = stale_once
    actor.run(2, pace=False)
    m = actor.replay.m
    assert m["capture_ns"][0] == m["capture_ns"][1] < m["capture_ns"][2]
    assert m["lag"][:3].tolist() == [0, 1, 0]
    assert m["flags"][:3, LAG].tolist() == [0, 1, 0]
    assert m["scripted_source"][1] == SCRIPTED_SOURCE.index("injected") and m["override_mask"][1].all()
    assert (m["a"][1] == m["a"][0]).all() and actor.macro_i == 2
    assert actor.stats()["wall_late"] == 0 and actor.stats()["lag"] == 1
    win = {k: v[:3][None] for k, v in m.items()}
    assert rewards.labels(win, None, actor.cfg, 0)["mask"][0].tolist() == [0, 1, 0]
    assert eligible_episode(actor) == []


def test_fresh_sync_frame_keeps_ambiguous_ack_exposure_invalid(tmp_path, monkeypatch):
    actor, game = setup(tmp_path, monkeypatch, costs=(0.02, 0.02, 0.02))
    actor.tick()
    acks = game.acks
    game.acks = lambda: [Ack(a.command_id, a.apply_ns + 50_000_000, a.release_ns) for a in acks()]
    actor.run(2, pace=False)
    m = actor.replay.m
    assert m["ambiguous"][1] == 1 and not m["lag"][:3].any()
    assert m["scripted_source"][1] == SCRIPTED_SOURCE.index("macro")
    assert actor.stats()["wall_late"] == 0 and eligible_episode(actor) == []


@pytest.mark.parametrize("realtime", [False, True])
def test_pending_review_neutral_precedes_repeat_without_clearing_invalidity(tmp_path, monkeypatch, realtime):
    actor, game = setup(tmp_path, monkeypatch, costs=(0.12 if realtime else 0.02, 0.02), realtime=realtime)
    actor.tick()
    actor.verifier.waiting = lambda _: True
    if not realtime:
        get_frame, last_frame, calls = game.get_frame, game.frame, []

        def stale_once():
            calls.append(1)
            return last_frame if len(calls) == 1 else get_frame()

        game.get_frame = stale_once
    actor.tick()
    m = actor.replay.m
    assert m["a"][0, 1] == 1 and (m["a"][1] == actor.neutral).all()
    assert m["scripted_source"][1] == SCRIPTED_SOURCE.index("injected")
    assert m["override_mask"][1].all() and not m["mu_logprob"][1].any()
    assert m["flags"][1, LAG] == 1 and actor.macro_i == 1
    assert m["lag"][:2].tolist() == ([1, 0] if realtime else [0, 1])
    assert actor.stats()["wall_late"] == int(realtime)


def test_explicit_probe_keeps_precedence_over_pending_review(tmp_path, monkeypatch):
    actor, _ = setup(tmp_path, monkeypatch, costs=(0.12, 0.02), realtime=True)
    actor.tick()
    actor.verifier.waiting = lambda _: True
    actor.script = np.tile(actor.neutral, (2, 1))
    actor.script[1, 0] = 10
    actor.tick()
    m = actor.replay.m
    assert (m["a"][1] == actor.script[1]).all()
    assert m["scripted_source"][1] == SCRIPTED_SOURCE.index("probe")
    assert m["flags"][1, LAG] == 1 and m["override_mask"][1].all() and not m["mu_logprob"][1].any()
    assert actor.macro_i == 1
