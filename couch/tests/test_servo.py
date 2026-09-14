import numpy as np
import torch

from couch.adapter.base import STICK, ActionSpec
from couch.configs import load
from couch.perception.servo import Effects, Servo, phi

CFG = load("sm64")["perception"]["servo"]
SPEC = ActionSpec([("stick_l", "grid", 25), ("btn", "tap_hold", 2)], {"btn": ["A", "CAM"]})


def setup():
    effects, servo = Effects(CFG, SPEC), Servo(CFG, SPEC, 10, np.random.default_rng(0))
    return effects, servo


def run(servo, effects, t, target, **kw):
    args = dict(instance=1, goal_type="navigate", active=True, reacquired=False, camera=effects.camera().numpy())
    args.update(kw)
    return servo.act(
        t,
        **args,
        target=np.asarray(target),
        mean=effects.estimate().numpy(),
        count=effects.count.numpy(),
        trusted=effects.trusted.numpy(),
    )


def update(e, target, action, ambiguous=False):
    e.update(torch.tensor(target, dtype=torch.float32), torch.tensor(True), action, torch.tensor(ambiguous))


def test_servo_units():
    effects, servo = setup()
    effects.persist[0, 0] = 0.02
    effects.persist[1, 1] = 0.01
    target = [0.2, 0.5, 0.02, 0, 0, 0, 0, 0]
    action = run(servo, effects, 0, target)
    assert np.array_equal(action, effects.actions[1])
    predicted_area = (0.02 + CFG["area_eps"]) * np.exp(5 * 0.02) - CFG["area_eps"]
    assert np.isclose(predicted_area, 0.02220859)
    assert phi(predicted_area, 0.2, 0.5) < phi(0.02, 0.25, 0.5)
    for t in range(1, CFG["hold_ticks"]):
        assert np.array_equal(run(servo, effects, t, target), action)
    assert not servo.progress.any()


def test_servo_picks_approaching_cell():
    effects, servo = setup()
    effects.persist[2, 1] = 0.02
    target = [0.2, 0.5, 0.04, 0, 0, 0, 0, 0]
    assert np.array_equal(run(servo, effects, 0, target), effects.actions[2])
    previous = phi(target[2], target[0], target[1])
    target[0] += 0.1
    run(servo, effects, 5, target)
    assert np.isclose(servo.progress[1], phi(target[2], target[0], target[1]) - previous)
    action = effects.actions[3]
    update(effects, target, action)
    target[2] *= 2
    update(effects, target, action)
    zoom = effects.persist[3, 0].item()
    assert zoom > 0
    for _ in range(400):
        update(effects, target, action)
    assert effects.persist[3, 0] < 0.02 * zoom
    total, prior = effects.total.clone(), effects.persist.clone()
    effects.reset()
    assert not effects.count.any() and not effects.mean.any()
    assert torch.equal(effects.total, total) and torch.equal(effects.persist, prior)
    assert torch.allclose(effects.estimate(), prior)


def test_servo_trust_gate_resets_stale_control():
    effects, servo = setup()
    target = [0.1, 0.5, 0.1, 0, 0, 0, 0, 0]
    action = effects.actions[0]
    for _ in range(150):
        update(effects, target, action)
    for _ in range(CFG["trust"]["distrust_samples"]):
        target[0] += 0.1
        update(effects, target, action)
    assert effects.resets[0] == 1 and not effects.trusted[0] and effects.count[0] == 0 and effects.fast[0] == 0
    assert not effects.mean[0].any() and not effects.estimate()[0].any()
    for _ in range(5):
        target[0] += 0.1
        update(effects, target, action)
        assert not effects.trusted[0]
        assert not np.array_equal(run(servo, effects, 0, target), action)
    for _ in range(60):
        update(effects, target, action)
    assert effects.trusted[0]


def test_servo_distrust_interrupts_active_hold():
    effects, servo = setup()
    target = [0.2, 0.5, 0.1, 0, 0, 0, 0, 0]
    effects.persist[2, 1] = 0.02
    action = run(servo, effects, 0, target)
    assert np.array_equal(action, effects.actions[2])
    effects.trusted[2] = False
    replacement = run(servo, effects, 1, target)
    assert replacement is not None and not np.array_equal(replacement, action)
    assert effects.trusted[servo.choice]
    effects.trusted.zero_()
    for t in range(2, 2 * CFG["hold_ticks"]):
        assert run(servo, effects, t, target) is None


def test_effects_ignore_mixed_and_ambiguous_exposure():
    effects, _ = setup()
    target, action = [0.2, 0.5, 0.1, 0, 0, 0, 0, 0], effects.actions[0]
    update(effects, target, action)
    for ambiguous, mixed, lost in ((True, False, False), (False, True, False), (False, False, True)):
        target[0] += 0.1
        a = action.clone()
        if mixed:
            a[1] = 1
        target[3] = lost
        update(effects, target, a, ambiguous)
    assert not effects.count.any() and not effects.total.any()


def test_effects_ignore_reacquisition_jump_and_resume():
    from couch.perception.tracker import Tracker

    effects, _ = setup()
    tracker = Tracker(load("sm64")["perception"]["tracker"], 15, 20)
    template = np.eye(1, 128, dtype=np.float32)[0]
    frame = np.zeros((300, 128), np.float32)
    frame[:, 1], frame[144] = 1, template
    tracker.set(0, template, (4.5 / 20, 7.5 / 15), -1, None)
    for t in range(21):
        if t == 1:
            frame[144], frame[156] = frame[0], template
        _, target, active = tracker.update(frame, t)
        effects.update(
            torch.tensor(target[0]),
            torch.tensor(active[0]),
            effects.actions[0],
            torch.tensor(False),
            reacquired=torch.tensor(tracker.reacquired[0]),
        )
    assert tracker.reacquired[0] and not tracker.lost[0] and tracker.cx[0] > 0.8
    assert effects.count[0] == 19 and effects.persist[0, 1].abs() < 1e-6
    frame[156], frame[157] = frame[0], template
    _, target, _ = tracker.update(frame, 21)
    update(effects, target[0], effects.actions[0])
    assert effects.count[0] == 20 and np.isclose(effects.persist[0, 1], 0.0005)


def test_servo_lost_camera_handoff_and_reacquisition():
    effects, servo = setup()
    target = [0.1, 0.5, 0.1, 1, 0, 0, 1, 0]
    cam = len(effects.names) - 1
    effects.persist[cam, 1], effects.total[cam] = 0.06, 20
    assert effects.camera()[cam]
    assert np.array_equal(run(servo, effects, 0, target), effects.actions[cam])
    assert run(servo, effects, 200, target) is None and servo.lost_off
    assert run(servo, effects, 201, target) is None and servo.handoffs == 1
    target[3] = 0
    assert run(servo, effects, 202, target) is None
    assert run(servo, effects, 203, target, reacquired=True) is not None and not servo.lost_off
    assert not servo.elapsed.any()
    effects, servo = setup()
    target[3], known = 1, np.zeros(len(effects.names), bool)
    known[cam - 1 : cam + 1] = True
    assert not effects.camera().any()
    first = run(servo, effects, 0, target, camera=known)
    assert first is not None and not servo.lost_off and (first == effects.actions[known]).all(1).any()
    later = run(servo, effects, 25, target, camera=known)
    assert later is not None and not np.array_equal(first, later)


def test_named_camera_cell_matches_map_and_reaches_lost_recovery():
    from types import SimpleNamespace

    from couch.runtime.actor import Actor

    actor, (effects, servo) = Actor.__new__(Actor), setup()
    actor.adapter, actor.neutral = SimpleNamespace(action_spec=SPEC), np.array([12, 0, 0])
    actor.camera_names, actor.measured_camera = {"half_left"}, {(0, STICK["right"])}
    actions = effects.actions.numpy()
    cameras = np.array([actor.control_class(a)[2] for a in actions])
    left = np.flatnonzero(actions[:, 0] == STICK["half_left"])[0]
    half_right = np.flatnonzero(actions[:, 0] == STICK["half_right"])[0]
    right = np.flatnonzero(actions[:, 0] == STICK["right"])[0]
    assert actor.control_class(actions[left]) == (False, True, True)
    assert actor.control_class(actions[half_right]) == (True, False, False)
    assert cameras[left] and cameras[right] and not cameras[half_right]
    target = [0.1, 0.5, 0.1, 1, 0, 0, 1, 0]
    assert np.array_equal(run(servo, effects, 0, target, camera=cameras), actions[left])


def test_servo_lost_direction_uses_signed_effect_along_both_image_axes():
    for edge, choice in enumerate((-1, -2, -2, -1)):
        effects, servo = setup()
        camera = np.zeros(len(effects.names), bool)
        camera[-2:] = True
        effects.persist[-2:, 1:] = torch.tensor([[0.06, -0.2], [-0.06, 0.2]])
        target = np.array([0.5, 0.5, 0.1, 1, 0, 0, 0, 0])
        target[4 + edge] = 1
        action = run(servo, effects, 0, target, camera=camera)
        assert np.array_equal(action, effects.actions[choice]), edge
        assert not servo.lost_off


def test_servo_vertical_unmeasured_camera_sweep_budget_and_reacquisition():
    for edge in (0, 1):
        effects, servo = setup()
        camera = np.zeros(len(effects.names), bool)
        camera[-2:] = True
        target = np.array([0.5, 0.5, 0.1, 1, 0, 0, 0, 0])
        target[4 + edge] = 1
        for t, choice in ((0, -2), (19, -2), (20, -1), (39, -1), (40, -2)):
            assert np.array_equal(run(servo, effects, t, target, camera=camera), effects.actions[choice])
        end = CFG["lost_camera_s"] * 10
        assert run(servo, effects, end - 1, target, camera=camera) is not None
        assert run(servo, effects, end, target, camera=camera) is None and servo.lost_off
        target[3] = 0
        assert run(servo, effects, end + 1, target, camera=camera, reacquired=True) is not None
        assert not servo.lost_off
    effects, servo = setup()
    target = [0.5, 0.5, 0.1, 1, 0, 0, 0, 0]
    assert run(servo, effects, 0, target, camera=np.ones(len(effects.names), bool)) is None
    assert servo.lost_off


def test_servo_decay_and_progress_handoffs():
    effects, servo = setup()
    target = [0.2, 0.5, 0.1, 0, 0, 0, 0, 0]
    assert run(servo, effects, 0, target) is not None and servo.eps == 1
    assert run(servo, effects, 200, target) is None and servo.yields[1] and servo.eps == 0
    assert run(servo, effects, 400, target) is not None and servo.yields[0]
    assert servo.eps == 1 and servo.handoffs == 2
    run(servo, effects, 36000, target, instance=2)
    assert np.isclose(servo.eps, CFG["eps_end"])
    servo.history.clear()
    for _ in range(CFG["handoff_instances"]):
        servo.history.append((np.array([0.9, 1.0]), np.ones(2)))
    assert run(servo, effects, 36005, target, instance=3) is None and servo.eps == 0


def test_servo_rebox_preserves_instance_history():
    effects, servo = setup()
    target = [0.2, 0.5, 0.1, 0, 0, 0, 0, 0]
    run(servo, effects, 0, target)
    target[0] = 0.3
    run(servo, effects, 5, target)
    progress, elapsed = servo.progress.copy(), servo.elapsed.copy()
    servo.lost_off = True
    servo.reset(6)
    assert not servo.lost_off and not servo.history
    assert np.array_equal(servo.progress, progress) and np.array_equal(servo.elapsed, elapsed)
    run(servo, effects, 6, target)
    servo.reset(7)
    run(servo, effects, 7, target, instance=2)
    assert len(servo.history) == 1
    assert np.array_equal(servo.history[0][0], progress)
    assert np.array_equal(servo.history[0][1], elapsed)
    assert not servo.progress.any() and not servo.elapsed.any()
    run(servo, effects, 107, target, instance=2)
    stalled = servo.stalled.copy()
    servo.reset(107)
    run(servo, effects, 107, target, instance=2)
    assert np.array_equal(servo.stalled, stalled)
    assert run(servo, effects, 207, target, instance=2) is None and servo.yields[1]


def test_actor_rebox_resets_only_changed_primary_target():
    from types import SimpleNamespace

    from couch.perception.tracker_gpu import GPUTracker
    from couch.runtime.actor import Actor

    actor = Actor.__new__(Actor)
    actor.effects, actor.servo = setup()
    actor.manager = SimpleNamespace(active=None)
    actor.tracker = GPUTracker.__new__(GPUTracker)
    actor.tracker.commands = torch.zeros(6, 3, dtype=torch.int64)
    actor.tracker.templates, actor.tracker.centers = torch.zeros(6, 128), torch.zeros(6, 2)
    actor.effects.mean.fill_(0.02)
    actor.effects.persist.fill_(0.03)
    actor.effects.count.fill_(40)
    actor.effects.prev_valid.fill_(True)
    actor.tracker.templates[0, 0] = 1
    actor.servo.lost_off = True
    boxes, templates, valid = np.full((6, 4), [100, 100, 500, 500]), np.zeros((6, 128), np.float32), np.zeros(6, bool)
    valid[3], templates[3, 1] = True, 1
    actor.rebox(boxes, templates, valid, 20, 30)
    assert actor.servo.lost_off and (actor.effects.count == 40).all() and actor.effects.prev_valid
    valid[0], templates[0, 0] = True, 1
    actor.rebox(boxes, templates, valid, 21, 31)
    assert not actor.servo.lost_off and (actor.effects.count == 40).all() and not actor.effects.prev_valid
    templates[0] = templates[3]
    actor.rebox(boxes, templates, valid, 22, 32)
    assert not actor.effects.count.any() and not actor.effects.mean.any()
    assert (actor.effects.persist == 0.03).all() and actor.tracker.templates[0, 1] == 1
