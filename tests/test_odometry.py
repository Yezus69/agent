"""Path integration on the mock gym (top-down camera): the odometry must track the true displacement from
pixels and presses alone, start a fresh frame at a scene cut, and accept an anchor (loop closure)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.babble import Babble  # noqa: E402
from agent.mock_env import MOCK_ACTIONS, MockFleet  # noqa: E402
from agent.odometry import TOP_DOWN, Odometry  # noqa: E402


def _gray(frames: np.ndarray) -> np.ndarray:
    return np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])


def test_top_down_odometry_tracks_the_mock_track():
    N = 4
    fleet = MockFleet(N, seed=1)
    rng = np.random.default_rng(0)
    babble = Babble(N, rng, MOCK_ACTIONS)
    odo = Odometry(N, (90, 160), MOCK_ACTIONS.axis_vectors(), axis=0, camera=TOP_DOWN)
    res = fleet.observe()
    odo.update(_gray(res.frames), np.zeros((N, 2), dtype=np.int64))
    true = [np.array([[s.x, s.z] for s in fleet.states])]
    est = [np.stack([odo.x, odo.z], 1)]
    frames_seen = [odo.frame.copy()]
    for _ in range(500):
        a = babble.draw()
        res = fleet.step(a)
        broken = np.array([s.dead > 0 or s.black > 0 for s in fleet.states])
        for i in range(N):
            if broken[i]:
                odo.new_frame(i)
        odo.update(_gray(res.frames), a, broken=broken)
        true.append(np.array([[s.x, s.z] for s in fleet.states]))
        est.append(np.stack([odo.x, odo.z], 1))
        frames_seen.append(odo.frame.copy())
    true, est, frames_seen = np.array(true), np.array(est), np.array(frames_seen)
    cos_all = []
    for i in range(N):
        same = frames_seen[1:, i] == frames_seen[:-1, i]
        dt = np.diff(true[:, i], axis=0)[same]
        de = np.diff(est[:, i], axis=0)[same]
        m = (np.linalg.norm(dt, axis=1) > 1) & (np.linalg.norm(de, axis=1) > 1e-6)
        assert m.sum() > 100
        cos = (dt[m] * de[m]).sum(1) / (np.linalg.norm(dt[m], axis=1) * np.linalg.norm(de[m], axis=1))
        cos_all.append(cos.mean())
        # the map unit is consistent: the ratio true/odometric displacement is stable within an instance
        ratio = np.linalg.norm(dt[m], axis=1) / np.linalg.norm(de[m], axis=1)
        assert np.percentile(ratio, 75) / max(1e-6, np.percentile(ratio, 25)) < 3.0
    assert min(cos_all) > 0.8, cos_all
    assert odo.stats["cuts"] >= 1 and odo._next_frame >= 2
    assert odo.summary()["measured"] > 1500


def test_frame_links_and_bearing():
    from agent.odometry import FrameLinks
    links = FrameLinks()
    assert links.known(0) and not links.known(3)
    # frame 3's heading 0.2 looked the same way as frame 0's heading 1.0: rot[3] = 0.8
    links.note_match(3, 0.2, 0, 1.0)
    assert links.known(3) and abs(links.to_root(0.2, 3) - 1.0) < 1e-9
    assert abs(links.between(3, 0) - 0.8) < 1e-9 and abs(links.between(0, 3) + 0.8) < 1e-9
    # a second frame linked through frame 3, then a repeat match refines rather than replaces
    links.note_match(7, 0.0, 3, 0.2)
    assert abs(links.to_root(0.0, 7) - 1.0) < 1e-9
    links.note_match(7, 0.0, 3, 0.4)
    assert 1.0 < links.to_root(0.0, 7) < 1.2
    odo = Odometry(1, (90, 160), MOCK_ACTIONS.axis_vectors(), axis=0, camera=TOP_DOWN)
    # a goal straight ahead of a camera heading psi lies at bearing (right 0, forward 1)
    r, f, d = Odometry.bearing(0.0, 0.0, np.pi / 2, 0.0, 3.0)
    assert abs(r) < 1e-6 and abs(f - 1.0) < 1e-6 and abs(d - 3.0) < 1e-9
    r, f, d = Odometry.bearing(0.0, 0.0, np.pi / 2, 3.0, 0.0)     # to the camera's right
    assert abs(r - 1.0) < 1e-6 and abs(f) < 1e-6
    # to_map inverts to_camera
    dx, dz = Odometry.to_map(*Odometry.to_camera(1.5, -2.0, 0.7), 0.7)
    assert abs(dx - 1.5) < 1e-9 and abs(dz + 2.0) < 1e-9
    odo.x[0], odo.z[0], odo.psi[0] = 0.0, 0.0, 0.0
    v, dist = odo.stick_toward(0, 0.0, 5.0)     # with psi = 0 the camera faces +x, so +z lies to its LEFT
    assert MOCK_ACTIONS.heads[0].labels[v] == "W" and abs(dist - 5.0) < 1e-9
    v, _ = odo.stick_toward(0, 5.0, 0.0)
    assert MOCK_ACTIONS.heads[0].labels[v] == "N"
    # every mock direction is a full value; on the N64 stick only the outer ring is
    assert odo.axis_full[1:].all()
    from agent.actions import N64_ACTIONS
    n64 = Odometry(1, (90, 160), N64_ACTIONS.axis_vectors(), axis=0)
    labels = N64_ACTIONS.heads[0].labels
    assert all(labels[k].endswith("++") for k in np.flatnonzero(n64.axis_full))
    assert n64.axis_full.sum() == 8
