"""Delayed perception must improve control without inventing learning or recovery."""

from __future__ import annotations

import json
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.gamespec import ActionHead, ActionSpace  # noqa: E402
from agent.ground import Motion  # noqa: E402
from agent.mind import Mind  # noqa: E402
from agent.navigator import Navigator, _Goal  # noqa: E402
from agent.perception import VisualHistory  # noqa: E402


PAD = ActionSpace((
    ActionHead("move", 5, kind="axis", vectors=((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1))),
    ActionHead("interact", 2),
))


class PixelBody:
    """A deterministic tracker: its measured feet are encoded in the frame itself."""

    def __init__(self, feet=(0.5, 0.7)):
        self.looks = []
        self.replayed = []
        self.prev = None
        self.fixed = False
        self._place(feet)

    def _place(self, feet):
        self.feet = np.array(feet, dtype=float)
        self.box = np.r_[self.feet - [0.05, 0.15], self.feet + [0.05, 0]]
        self.known = self.fresh = True

    def look(self, box, feet, seen=None, now=None):
        self.looks.append((box, feet, seen, now))
        self.fixed = box is None
        self._place((0.5, 0.9) if self.fixed else feet)

    def step(self, rgb, gray, motion):
        self.replayed.append(int(rgb[0, 0, 2]))
        if motion.cut:
            self.lose()
        elif self.known and not self.fixed:
            self._place(rgb[0, 0, :2] / 100.0)
        self.prev = gray

    def lose(self):
        self.box = self.feet = None
        self.known = self.fresh = self.fixed = False


@pytest.fixture
def nav(tmp_path):
    mind = SimpleNamespace(calls=0, seconds=0.0, failures=0, look=lambda *args: None)
    navigator = Navigator(PAD, 1, mind, tmp_path, log=lambda *args: None, workers=1)
    navigator._film = lambda *args: None
    it = navigator.inst[0]
    it.body = PixelBody()
    it.gm.w, it.gm.h = 320, 180
    it.gm.prev = np.zeros((180, 320), np.uint8)
    it.small = np.zeros((180, 320, 3), np.uint8)
    it.last_request = 0
    yield navigator
    navigator.pool.shutdown(wait=True, cancel_futures=True)


def picture(step, feet=(0.5, 0.7)):
    rgb = np.zeros((180, 320, 3), np.uint8)
    rgb[0, 0] = (round(feet[0] * 100), round(feet[1] * 100), step)
    return rgb


def remember(nav, step, feet=(0.5, 0.7), *, shift=0.0, cut=False):
    it = nav.inst[0]
    rgb = picture(step, feet)
    gray = np.zeros(rgb.shape[:2], np.uint8)
    H = np.array([[1, 0, shift], [0, 1, 0], [0, 0, 1]], float)
    motion = Motion(H, ratio=0.95, cut=cut, still=shift == 0)
    it.body._place(feet)
    it.history.append(step, rgb, gray, motion, it.body)
    it.hist.append(motion)
    it.small, it.gm.prev = rgb, gray
    nav.step = step
    return rgb


def result(feet=(0.5, 0.7), *, point=(0.9, 0.3), status="corrected"):
    return dict(id=1, cell=(1, 1), point=point, objective="explore the connected path", goal="walk ahead",
                evidence="ground", objective_point=None, body_status=status, no_body=status == "first_person",
                avatar=None if feet is None else [feet[0] - 0.05, feet[1] - 0.15, feet[0] + 0.05, feet[1]],
                avatar_point=None if feet is None else list(feet))


def pending(nav, res, at):
    future = Future()
    future.set_result(res)
    nav.inst[0].pending = (future, at, nav.inst[0].history.get(at).rgb, None)


@pytest.mark.parametrize("following_camera", [False, True])
def test_body_confirmation_uses_same_frame_and_replays_object_motion(nav, following_camera):
    it = nav.inst[0]
    source_feet = (0.4, 0.7)
    remember(nav, 10, source_feet)
    for step in (11, 12, 13):
        feet = source_feet if following_camera else (0.4 + 0.1 * (step - 10), 0.7)
        remember(nav, step, feet, shift=0.15 if following_camera else 0.0)
    it.pending_motion = [(10, np.array([1.0, 0.0]), np.array([6.0, 0.0]))]
    assert nav._accept_body(0, result(source_feet), 10)
    assert nav.stats["track_confirmed"] == 1
    assert nav.servo.n == 1
    assert it.look_step == 10
    assert it.body.replayed == [11, 12, 13]
    np.testing.assert_allclose(it.body.feet, source_feet if following_camera else (0.7, 0.7))
    np.testing.assert_allclose(it.history.get(13).feet, it.body.feet)
    assert nav.stats["body_replayed_frames"] == 3


def test_body_correction_is_processed_while_the_destination_is_still_active(nav):
    it = nav.inst[0]
    remember(nav, 10, (0.3, 0.7))
    remember(nav, 11, (0.6, 0.7))
    existing = it.goal = _Goal((0.9, 0.3), result(), 5, None)
    pending(nav, result((0.3, 0.7), point=None), 10)
    nav.act(np.array([it.small]))
    assert it.goal is existing
    assert len(it.body.looks) == 1
    assert it.body.replayed == [11]
    assert nav.stats["body_updates"] == 1
    assert it.pending is None
    assert it.next is None  # a body-only response cannot become a destination


def test_stale_response_across_a_cut_cannot_relocate_body_or_queue_a_destination(nav):
    it = nav.inst[0]
    remember(nav, 10, (0.3, 0.7))
    remember(nav, 11, (0.6, 0.7), cut=True)
    current = it.body.feet.copy()
    pending(nav, result((0.3, 0.7)), 10)
    it.last_request = nav.step
    nav.act(np.array([it.small]))
    np.testing.assert_array_equal(it.body.feet, current)
    assert it.body.looks == []
    assert it.goal is None and it.next is None
    assert nav.stats["body_stale"] == 1


def test_learning_confirmation_has_an_exact_temporal_boundary(nav):
    it = nav.inst[0]
    for step in (9, 10, 11):
        remember(nav, step)
    positive, negative = [], []
    nav.trav = SimpleNamespace(add_positive=lambda p: positive.append(p.copy()),
                               add_negative=lambda p: negative.append(p.copy()))
    it.pending_motion = [(step, np.array([1.0, 0.0]), np.array([float(step), 0.0])) for step in (9, 10, 11)]
    it.pending_labels = [(9, np.array([1.0, 0.0]), True), (10, np.array([0.0, 1.0]), False),
                         (11, np.array([0.5, 0.5]), False)]
    nav._verify_evidence(it, 10, True)
    assert nav.servo.n == 2
    assert nav.stats["labels_pos"] == nav.stats["labels_neg"] == 1
    assert len(positive) == len(negative) == 1
    assert [s[0] for s in it.pending_motion] == [11]
    assert [s[0] for s in it.pending_labels] == [11]
    nav._verify_evidence(it, 10, True)
    assert nav.servo.n == 2 and len(positive) == len(negative) == 1


def test_wrong_track_discards_unverified_evidence_without_claiming_recovery(nav):
    it = nav.inst[0]
    remember(nav, 10, (0.2, 0.7))
    it.pending_motion = [(10, np.array([1.0, 0.0]), np.array([2.0, 0.0]))]
    it.pending_labels = [(10, np.array([1.0, 0.0]), False), (11, np.array([0.0, 1.0]), False)]
    it.sunk, it.sunk_step, it.medium, it.returned = True, 8, 0.2, True
    it.escape_left, it.slow_for, it.good_for = 60, 20, 0
    assert nav._accept_body(0, result((0.8, 0.7)), 10)
    assert nav.stats["track_wrong"] == 1
    assert nav.servo.n == 0
    assert it.pending_motion == [] and it.pending_labels == []
    assert it.sunk and it.sunk_step == 8 and it.medium == 0.2 and it.returned
    assert it.escape_left == 60 and it.slow_for == 20 and it.good_for == 0


@pytest.mark.parametrize("status,first_person", [("", False), ("occluded", False), ("first_person", True)])
def test_null_body_needs_explicit_first_person_evidence(nav, status, first_person):
    it = nav.inst[0]
    remember(nav, 10)
    assert nav._accept_body(0, result(None, status=status), 10)
    assert it.body.fixed is first_person
    assert it.body.known is first_person
    if first_person:
        np.testing.assert_allclose(it.body.feet, [0.5, 0.9])
    else:
        assert it.body.feet is None


@pytest.mark.parametrize("status,first_person", [(None, False), ("occluded", False), ("first_person", True)])
def test_mind_never_infers_first_person_from_null_coordinates(status, first_person):
    args = dict(candidate=1, avatar=None, avatar_point=None)
    if status is not None:
        args["body_status"] = status
    llm = SimpleNamespace(chat=lambda *a, **k: json.dumps(dict(tool="go", args=args)))
    mind = Mind(llm, None, log=lambda *a: None)
    chosen = mind.look(np.zeros((180, 320, 3), np.uint8), {})
    assert chosen is not None
    assert chosen["no_body"] is first_person
    assert chosen["body_status"] == ("first_person" if first_person else "occluded")


@pytest.mark.parametrize("coordinates", ["box", "feet", "none"])
def test_confirmed_word_never_overwrites_explicit_visual_coordinates(coordinates):
    tracker_box = np.array([0.1, 0.2, 0.2, 0.4])
    measured_box = [0.6, 0.5, 0.7, 0.8]
    args = dict(candidate=1, body_status="confirmed", avatar=None, avatar_point=None)
    if coordinates == "box":
        args["avatar"] = measured_box
    elif coordinates == "feet":
        args["avatar_point"] = [0.65, 0.8]
    llm = SimpleNamespace(chat=lambda *a, **k: json.dumps(dict(tool="go", args=args)))
    mind = Mind(llm, None, log=lambda *a: None)
    # Localization now comes from a separate observation of the same frame.
    mind.body_observer = SimpleNamespace(look=lambda frame: dict(
        avatar=args["avatar"], avatar_point=args["avatar_point"],
        body_status="confirmed" if coordinates != "none" else "occluded"))
    chosen = mind.look(np.zeros((180, 320, 3), np.uint8), {}, body_box=tracker_box)
    assert chosen is not None and not chosen["no_body"]
    if coordinates == "none":
        assert chosen["avatar"] is None and chosen["avatar_point"] is None
    else:
        np.testing.assert_allclose(chosen["avatar_point"], [0.65, 0.8])
        if coordinates == "box":
            np.testing.assert_allclose(chosen["avatar"], measured_box)
        assert not np.allclose(chosen["avatar"], tracker_box)


def test_observe_stages_fixed_camera_movement_until_same_frame_confirmation(nav, monkeypatch):
    it = nav.inst[0]
    frame = picture(0, (0.55, 0.7))
    motion = Motion(np.eye(3), ratio=0.95, still=True)
    monkeypatch.setattr(it.gm, "step", lambda *a, **k: motion)
    it.still_for = 100
    nav.observe(np.array([frame]), acted=np.array([[1, 0]]), flags=np.array([0]))
    assert nav.servo.n == 0
    assert len(it.pending_motion) == 1
    step, stick, velocity = it.pending_motion[0]
    assert step == 0 and it.still_for == 0
    np.testing.assert_allclose(stick, [1.0, 0.0])
    np.testing.assert_allclose(velocity, [16.0, 0.0])
    assert nav._accept_body(0, result((0.55, 0.7)), 0)
    assert nav.servo.n == 1 and it.pending_motion == []


def test_classifier_halt_is_not_new_negative_training_evidence(nav):
    it = nav.inst[0]
    nav.step, it.last_request = 10, 10
    nav.servo.n, nav.servo.gain, nav.servo.M = 40, 10.0, np.eye(2) * 10
    it.goal = _Goal((0.9, 0.7), result(), 5, None)
    it.goal.patch = np.array([1.0, 0.0])
    it.goal.path_patches = [np.array([0.0, 1.0])]
    score, known = np.ones((40, 80)), np.ones((40, 80), bool)
    score[28, 43] = score[28, 47] = 0.0
    it.tmap = (score, known)
    negative = []
    nav.trav = SimpleNamespace(add_negative=lambda p: negative.append(p.copy()))
    actions = nav.act(np.array([it.small]))
    assert nav.stats["halts"] == 1 and nav.stats["interrupted"] == 1 and nav.stats["blocked"] == 0
    assert it.goal is None and int(actions[0, nav.axis]) == 0
    assert negative == [] and it.pending_labels == [] and nav.stats["labels_neg"] == 0


def test_periodic_body_refresh_continues_with_active_and_queued_destinations(nav, monkeypatch):
    it = nav.inst[0]
    nav.step = nav.BODY_LOOK_STEPS
    existing = it.goal = _Goal((0.9, 0.3), result(), 0, None)
    queued = it.next = (result(), 0, it.small.copy(), None)
    calls = []

    def submit(function, *args):
        calls.append(args)
        return Future()  # the model is still thinking while control continues

    monkeypatch.setattr(nav.pool, "submit", submit)
    frames = np.array([picture(nav.step)])
    nav.act(frames)
    assert len(calls) == 1 and it.pending is not None
    assert it.goal is existing and it.next is queued
    assert it.last_request == nav.BODY_LOOK_STEPS
    seen, _, seen_body = calls[0][:3]
    expected_frame, expected_box = frames[0].copy(), it.body.box.copy()
    frames.fill(255)
    it.body.box.fill(0)
    np.testing.assert_array_equal(seen, expected_frame)
    np.testing.assert_array_equal(seen_body, expected_box)


def test_sinking_does_not_label_an_unvisited_destination_as_observed_bad_ground(nav):
    it = nav.inst[0]
    nav.step, it.last_request = 10, 10
    it.sunk, it.sunk_step, it.returned = True, 9, True
    it.goal = _Goal((0.9, 0.3), result(), 5, None)
    it.goal.patch = np.array([1.0, 0.0])
    it.goal.path_patches = [np.array([0.0, 1.0])]
    negative = []
    nav.trav = SimpleNamespace(add_negative=lambda p: negative.append(p.copy()))
    nav.act(np.array([it.small]))
    assert nav.stats["sunk"] == 1 and it.goal is None
    assert negative == [] and it.pending_labels == [] and nav.stats["labels_neg"] == 0


def test_replayed_motion_lessons_use_corrected_endpoints_and_drop_old_ground_patches(nav):
    it = nav.inst[0]
    remember(nav, 10, (0.50, 0.7))
    remember(nav, 11, (0.55, 0.7), shift=0.01)
    remember(nav, 12, (0.60, 0.7), shift=0.01)
    controls = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    it.pending_motion = [(10, controls[0], np.array([4.0, 0.0])),
                         (11, controls[0], np.array([999.0, 999.0])),
                         (12, controls[1], np.array([999.0, 999.0]))]
    it.pending_labels = [(11, np.array([1.0, 0.0]), False)]
    it.pending_ground = [(11, np.array([0.99, 0.99]))]
    assert nav._accept_body(0, result((0.52, 0.7)), 10)
    assert nav.stats["track_confirmed"] == 1 and nav.servo.n == 1
    assert [s[0] for s in it.pending_motion] == [11, 12]
    np.testing.assert_allclose(it.pending_motion[0][1], controls[0])
    np.testing.assert_allclose(it.pending_motion[1][1], controls[1])
    np.testing.assert_allclose(it.pending_motion[0][2], [6.4, 0.0], atol=1e-10)
    np.testing.assert_allclose(it.pending_motion[1][2], [12.8, 0.0], atol=1e-10)
    np.testing.assert_allclose(it.history.get(10).feet, [0.52, 0.7])
    assert it.body.looks[0][3] is None  # the semantic source is not shifted by a colour remeasurement
    assert it.pending_labels == [] and it.pending_ground == []
    assert nav.stats["labels_neg"] == 0


def test_strong_identity_correction_retains_actions_for_fresh_replayed_lessons(nav):
    it = nav.inst[0]
    remember(nav, 10, (0.20, 0.7))  # the old tracker followed the wrong object
    remember(nav, 11, (0.82, 0.7))
    remember(nav, 12, (0.85, 0.7))
    x, y = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    wrong_velocity = np.array([999.0, 999.0])
    it.pending_motion = [(9, x, wrong_velocity), (10, y, wrong_velocity),
                         (11, x, wrong_velocity), (12, y, wrong_velocity)]
    it.pending_labels = [(9, np.array([1.0, 0.0]), True), (11, np.array([0.0, 1.0]), False)]
    assert nav._accept_body(0, result((0.80, 0.7)), 10)
    assert nav.stats["track_wrong"] == 1 and nav.servo.n == 0
    assert [s[0] for s in it.pending_motion] == [11, 12]
    np.testing.assert_array_equal(it.pending_motion[0][1], x)
    np.testing.assert_array_equal(it.pending_motion[1][1], y)
    np.testing.assert_allclose(it.pending_motion[0][2], [6.4, 0.0], atol=1e-10)
    np.testing.assert_allclose(it.pending_motion[1][2], [9.6, 0.0], atol=1e-10)
    assert it.pending_labels == []
    # A later independent confirmation can learn the corrected trajectory, never the old identity's samples.
    assert nav._accept_body(0, result((0.85, 0.7)), 12)
    assert nav.servo.n == nav.stats["motion_confirmed"] == 2
    assert it.pending_motion == []


def test_delayed_model_failure_retains_recent_evidence_and_never_confirms_expired_samples(nav, monkeypatch):
    it = nav.inst[0]
    it.history = VisualHistory(capacity=3)
    motion = Motion(np.eye(3), ratio=0.95, still=True)
    monkeypatch.setattr(it.gm, "step", lambda *a, **k: motion)
    for step in range(8):
        nav.step = step
        it.pending_labels.append((step, np.array([1.0, 0.0]), True))
        frame = picture(step, (0.51 + 0.01 * step, 0.7))
        nav.observe(np.array([frame]), acted=np.array([[1, 0]]), flags=np.array([0]))
    assert [s[0] for s in it.pending_motion] == [5, 6, 7]
    assert [s[0] for s in it.pending_ground] == [5, 6, 7]
    assert [s[0] for s in it.pending_labels] == [5, 6, 7]
    assert nav.servo.n == 0
    # Verification independently refuses expired evidence, even if a stale row somehow remains buffered.
    it.pending_motion.insert(0, (0, np.array([1.0, 0.0]), np.array([999.0, 999.0])))
    it.pending_labels.insert(0, (0, np.array([0.0, 1.0]), False))
    positive, negative = [], []
    nav.trav = SimpleNamespace(add_positive=lambda p: positive.append(p.copy()),
                               add_negative=lambda p: negative.append(p.copy()))
    nav._verify_evidence(it, 7, True)
    assert nav.servo.n == 3 and nav.stats["motion_confirmed"] == 3
    assert len(positive) == 3 and negative == []
    assert it.pending_motion == [] and it.pending_ground == [] and it.pending_labels == []


def test_prolonged_sinking_can_escape_without_a_remembered_return_point(nav):
    it = nav.inst[0]
    nav.servo.n, nav.servo.gain, nav.servo.M = 40, 10.0, np.eye(2) * 10
    it.sunk, it.sunk_step, it.medium = True, 10, 0.2
    it.returned, it.firm, it.crawling = False, None, 0
    nav.step = it.sunk_step + nav.SUNK_ESCAPE_AFTER - 1
    it.last_request = nav.step
    actions = nav.act(np.array([it.small]))
    assert nav.stats.get("escapes", 0) == 0 and int(actions[0, nav.axis]) == 0
    actions = nav.act(np.array([it.small]))
    direction = int(actions[0, nav.axis])
    assert direction != 0 and nav.stats["escapes"] == 1
    assert it.escape_left == nav.SUNK_ESCAPE_STEPS - 1
    assert not it.returned and it.firm is None
    for _ in range(9):
        actions = nav.act(np.array([it.small]))
        assert int(actions[0, nav.axis]) == direction
    assert it.sunk and it.escape_left == nav.SUNK_ESCAPE_STEPS - 10
    assert nav.stats["escapes"] == 1


def test_pilot_walks_are_accounted_to_the_arm_that_started_them(nav):
    it = nav.inst[0]
    nav.step, it.last_request = 10, 10
    nav.servo.n, nav.servo.gain, nav.servo.M = 40, 10.0, np.eye(2) * 10

    class StillPilot:
        ready = True

        def decide(self, i, feat, thumbs, goal, feet, kind):
            return np.zeros((4, 2), np.int64), 3.0

        def reset(self, i):
            pass

    nav.pilot = StillPilot()
    it.goal = _Goal((0.9, 0.7), result(), 5, None, arm="pilot")
    it.feature = np.ones(4, np.float32)
    frames = np.array([it.small])
    for _ in range(nav.BLOCKED_AFTER + 8):
        nav.act(frames, feats=np.ones((1, 4), np.float32), thumbs=np.zeros((1, 45, 80, 6), np.uint8))
        if it.goal is None or it.goal.handed_off:
            break
    assert it.goal is not None and it.goal.handed_off and it.goal.arm == "servo"
    assert it.goal.pilot_idle == it.goal.pilot_steps > 0 and len(it.goal.pilot_actions) == it.goal.pilot_steps
    nav._close(0, "arrived")
    assert nav.arms["pilot"] == dict(goals=1, arrived=0, handed_off=1) and nav.arms["servo"]["goals"] == 0
    rec = json.loads(nav.log_path.read_text().splitlines()[-1])
    assert rec["arm"] == "pilot" and rec["handed_off"] and rec["pilot_idle"] == rec["pilot_steps"]
    it.goal = _Goal((0.9, 0.7), result(), 5, None, arm="servo")
    nav._close(0, "arrived")
    assert nav.arms["servo"] == dict(goals=1, arrived=1)
    nav.arms["pilot"].update(goals=40, arrived=0)
    nav.arms["servo"].update(goals=40, arrived=30)
    picks = [nav._pick_arm() for _ in range(300)]
    assert 0.05 < picks.count("pilot") / 300 < 0.3           # a losing pilot keeps only its exploration floor


def test_arrival_tolerates_the_carried_uncertainty_of_an_untextured_destination(nav):
    it = nav.inst[0]
    nav.step, it.last_request = 10, 10
    nav.servo.n, nav.servo.gain, nav.servo.M = 40, 10.0, np.eye(2) * 10
    it.feature = np.ones(4, np.float32)
    frames, feats, thumbs = np.array([it.small]), np.ones((1, 4), np.float32), np.zeros((1, 45, 80, 6), np.uint8)
    # 15 px from a destination on plain ground: no template ever re-measured it, its carried error is 19 px
    it.goal = _Goal((0.5 + 15 / 320, 0.7), result(point=(0.5 + 15 / 320, 0.7)), 5, None)
    it.goal.sigma = 0.06
    assert not nav._uncertain(it, it.goal)
    nav.act(frames, feats=feats, thumbs=thumbs)
    assert it.goal is None and nav.stats["arrived"] == 1 and nav.stats["blocked"] == 0 and nav.stats["trials"] == 0
    # a point lost to within 64 px while the body stands 20 px from it is not a destination any more
    it.goal = _Goal((0.5 + 20 / 320, 0.7), result(), 5, None)
    it.goal.sigma = 0.2
    nav.act(frames, feats=feats, thumbs=thumbs)
    assert it.goal is None and nav.stats["interrupted"] == 1


def test_a_still_picture_without_a_fit_carries_a_point_unchanged():
    p, sigma = np.array([0.6, 0.4]), 0.01
    for _ in range(60):
        p, sigma = Navigator._transport(p, sigma, Motion(None, failed=True, still=True), (320, 180))
    assert sigma == 0.01
    _, sigma = Navigator._transport(p, sigma, Motion(None, failed=True, shift=8.0), (320, 180))
    assert sigma > 0.02
    from agent.ground import GroundMotion
    gm = GroundMotion(320)
    lawn = np.full((180, 320, 3), 80, np.uint8)
    gm.step(lawn)
    motion = gm.step(lawn)
    assert motion.failed and motion.still                       # nothing to fit, nothing moved


def test_the_critic_names_destinations_while_the_mind_looks_and_the_mind_can_take_over(nav):
    it = nav.inst[0]
    nav.step, it.last_request = 10, 10
    nav.servo.n, nav.servo.gain, nav.servo.M = 40, 10.0, np.eye(2) * 10
    it.feature = np.ones(4, np.float32)

    class RightIsBest:
        ready = True

        def score(self, feat, thumb, points, feet):
            return np.ones(len(points)), np.asarray(points)[:, 0]

    nav.critic, nav.CRITIC_EXPLORE = RightIsBest(), 0.0
    frame = np.random.default_rng(1).integers(0, 255, (180, 320, 3), np.uint8)   # textured: rings everywhere
    it.small = frame
    feats, thumbs = np.ones((1, 4), np.float32), np.zeros((1, 45, 80, 6), np.uint8)
    nav.act(np.array([frame]), feats=feats, thumbs=thumbs)
    assert it.goal is not None and it.goal.chooser == "critic" and it.goal.point[0] > 0.7
    assert it.goal.experience_token is not None and it.goal.look["chooser"] == "critic"
    critic_goal = it.goal
    nav.credit(np.array([1.0]))                 # this frame was made under no walk: nobody is credited
    assert critic_goal.novel == 0
    nav.act(np.array([frame]), feats=feats, thumbs=thumbs)
    nav.credit(np.array([1.0]))
    nav.credit(np.array([0.5]))
    assert critic_goal.novel == 1 and critic_goal.novelty == 1.5
    # the mind's pick arrives and the mind wins the draw: it takes the walk over at once; a walk cut short is
    # not held against its chooser
    nav._pick_chooser = lambda: "mind"
    remember(nav, 12)
    pending(nav, result(point=(0.2, 0.3)), 12)
    nav.act(np.array([it.small]), feats=feats, thumbs=thumbs)
    nav.credit(np.array([1.0]))
    assert critic_goal.novel == 2 and it.goal is not None and it.goal.chooser == "mind" and it.next_arm == "mind"
    assert nav.choosers == {"mind": dict(goals=0, novel=0), "critic": dict(goals=0, novel=0)}
    rec = json.loads(nav.log_path.read_text().splitlines()[-1])
    assert rec["chooser"] == "critic" and rec["outcome"] == "superseded"
    # a walk that ends is tallied once the frame it ended on has paid its novelty
    nav.act(np.array([it.small]), feats=feats, thumbs=thumbs)
    nav._close(0, "arrived")
    nav.credit(np.array([1.0]))
    assert nav.choosers == {"mind": dict(goals=1, novel=1), "critic": dict(goals=0, novel=0)}
    # when the critic wins the draw the mind's pick is only its opinion: the critic walks instead
    nav._pick_chooser = lambda: "critic"
    remember(nav, 13)
    pending(nav, result(point=(0.2, 0.3)), 13)
    nav.act(np.array([it.small]), feats=feats, thumbs=thumbs)
    assert it.goal is not None and it.goal.chooser == "critic" and nav.stats["picks_to_critic"] == 1
    # ... unless the critic is barred (sunk, escaping, an overlay): then the mind's pick is walked
    nav._close(0, "arrived")
    it.sunk, it.unseen_looks = True, 0
    remember(nav, 14)
    pending(nav, result(point=(0.2, 0.3)), 14)
    nav.act(np.array([it.small]), feats=feats, thumbs=thumbs)
    assert it.goal is not None and it.goal.chooser == "mind" and it.next_arm == "mind"
    it.sunk = False
    # Thompson sampling over the new places each chooser's walks found, with a floor for each
    del nav._pick_chooser
    nav.choosers["critic"].update(goals=40, novel=30)
    nav.choosers["mind"].update(goals=40, novel=5)
    picks = [nav._pick_chooser() for _ in range(300)]
    assert 0.7 < picks.count("critic") / 300 < 0.95
