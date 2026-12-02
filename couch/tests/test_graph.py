import numpy as np
import torch

from couch.brain.embodied import ProximityHead
from couch.brain.graph import EpisodicWaypointGraph
from couch.brain.replay import FrontierReplayBuffer


def test_waypoint_graph_chaining_and_dead_ends():
    torch.manual_seed(0)
    prox = ProximityHead(d_vis=32, d_p=16).eval()
    g = EpisodicWaypointGraph(n_bodies=2, cap=32, d=32, device="cpu", add_prox=0.95, add_cmnn=0.95, arrive_prox=0.5, arrive_cmnn=0.9)
    # Build a 4-node linear chain 0 -> 1 -> 2 -> 3 (with a fade portal between 1 and 2!)
    vs = [torch.nn.functional.normalize(torch.randn(64, 32), dim=-1) for _ in range(4)]
    rgbs = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    for step, v in enumerate(vs):
        S = v[None].expand(2, -1, -1)
        is_dark = np.array([False, False])
        if step == 2:
            # Simulate black fade between node 1 and node 2
            g.observe_batch(step * 10 - 2, S, S, rgbs, np.array([True, True]), np.array([False, False]), prox)
        g.observe_batch(step * 10, S, S, rgbs, is_dark, np.array([step == 0, step == 0]), prox)
    assert g.n >= 4
    assert g.scene_depth[2] >= 1  # portal fade incremented scene_depth!
    path = g.shortest_path(0, 3)
    assert path == [1, 2, 3], f"expected [1,2,3], got {path}"
    # Teacher ranks node 3 top, node 1 trap
    g.apply_teacher_ranks(top_ids=[3], trap_ids=[1], all_shown=[0, 1, 2, 3])
    assert g.teacher_score[3] > 0 and g.dead_end[1] >= 2.0
    assert g.assign_plan(0, 0)
    assert len(g.plans[0]) >= 1


def test_frontier_replay_prioritization():
    buf = FrontierReplayBuffer(cap=3)
    for p in (1.0, 5.0, 2.0, 10.0):
        buf.add(p, {"x": torch.full((4,), p)})
    assert len(buf) == 3
    prios = sorted(it[0] for it in buf.items)
    assert prios == [2.0, 5.0, 10.0]
    batch = buf.sample(4, device="cpu")
    assert batch["x"].shape == (3, 4)
