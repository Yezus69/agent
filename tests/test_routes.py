"""Route geometry: a walk recorded with the odometry is recalled as a point in the current camera frame,
forwards and backwards, within one odometry frame and across frames linked by a recognised place."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.mock_env import MOCK_ACTIONS  # noqa: E402
from agent.odometry import FrameLinks, Odometry  # noqa: E402
from agent.routes import RouteStore  # noqa: E402


def _walk(psi_dep: float, steps: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Map displacement of a walk given as (right, forward) steps in the departure camera frame."""
    x = z = 0.0
    for r, f in steps:
        dx, dz = Odometry.to_map(r, f, psi_dep)
        x += dx
        z += dz
    return x, z, psi_dep


def test_reckon_forward_backward_and_across_frames():
    D = 8
    rs = RouteStore(D, MOCK_ACTIONS.axis_vectors(), axis=0)
    links = FrameLinks()
    feat = np.ones(D, dtype=np.float32) / np.sqrt(D)
    acts = np.zeros((6, 2), dtype=np.int8)
    acts[:, 0] = 3
    # a walk from u=1 to v=2 in frame 0: 4 forward then 3 right, camera heading 0.3 throughout
    psi = 0.3
    x, z, _ = _walk(psi, [(0, 1)] * 4 + [(1, 0)] * 3)
    dr, df = Odometry.to_camera(x, z, psi)
    assert abs(dr - 3.0) < 1e-9 and abs(df - 4.0) < 1e-9
    rid = rs.add(1, 2, feat, feat, acts, 10, geometry=(0, psi, psi, dr, df, False))
    assert rid is not None and rs.summary()["with_geometry"] == 1
    # forward from u with the same heading: the point is 3 right, 4 forward, 5 away
    rk = rs.reckon(1, 2, 0, psi, links, feat)
    assert rk is not None
    _, r, f, dist, back = rk
    assert not back and abs(r - 3.0) < 1e-6 and abs(f - 4.0) < 1e-6 and abs(dist - 5.0) < 1e-6
    # a view that does NOT match the route's views: the heading relation comes from the integrated heading
    other = np.zeros(D, dtype=np.float32)
    other[0] = 1.0
    # the camera has since turned left by 90 degrees: what was ahead is now to the right
    rk = rs.reckon(1, 2, 0, psi + np.pi / 2, links, other, step=20)
    _, r, f, dist, back = rk
    assert abs(r - 4.0) < 1e-6 and abs(f + 3.0) < 1e-6
    # a matching view anchors the heading: the point is where it was, whatever the integrated heading says
    rk = rs.reckon(1, 2, 0, psi + np.pi / 2, links, feat, step=20)
    _, r, f, dist, back = rk
    assert abs(r - 3.0) < 1e-6 and abs(f - 4.0) < 1e-6
    # backwards: from v to u the point is the negated walk
    rk = rs.reckon(2, 1, 0, psi, links, feat)
    _, r, f, dist, back = rk
    assert back and abs(r + 3.0) < 1e-6 and abs(f + 4.0) < 1e-6 and abs(dist - 5.0) < 1e-6
    # an old route without a view anchor is not trusted
    assert rs.reckon(1, 2, 0, psi, links, other, step=10_000) is None
    # another odometry frame (after a death): unknown until a place links the frames
    assert rs.reckon(1, 2, 5, 0.0, links, other, step=20) is None
    # frame 5's heading 1.0 looked the way frame 0's heading 0.3 looked -> the walk's departure heading in
    # frame 5 terms is 1.0, so at heading 1.0 the point is straight where it was
    links.note_match(5, 1.0, 0, 0.3)
    rk = rs.reckon(1, 2, 5, 1.0, links, other, step=20)
    assert rk is not None
    _, r, f, dist, back = rk
    assert abs(r - 3.0) < 1e-6 and abs(f - 4.0) < 1e-6
    # a full dead-reckoned walk toward the point converges: integrate to_map steps of the stick chosen each decision
    odo = Odometry(1, (90, 160), MOCK_ACTIONS.axis_vectors(), axis=0)
    odo.psi[0] = psi
    target = np.array(Odometry.to_map(3.0, 4.0, psi))
    for _ in range(12):
        v, d = odo.stick_toward(0, float(target[0]), float(target[1]))
        if d < 0.3:
            break
        step = odo.axis_dir[v] * min(1.0, d)
        dx, dz = Odometry.to_map(float(step[0]), float(step[1]), odo.psi[0])
        odo.x[0] += dx
        odo.z[0] += dz
    assert np.hypot(odo.x[0] - target[0], odo.z[0] - target[1]) < 0.75
    # persistence keeps the geometry
    tmp = REPO / "runs" / "_test_routes"
    rs.save(tmp)
    rs2 = RouteStore(D, MOCK_ACTIONS.axis_vectors(), axis=0)
    rs2.load(tmp)
    assert rs2.summary()["with_geometry"] == 1
    rk2 = rs2.reckon(1, 2, 0, psi, links, feat)
    assert rk2 is not None and abs(rk2[3] - 5.0) < 1e-6
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
