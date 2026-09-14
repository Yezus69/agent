from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.configs import load
from couch.learn.her import historical_edges, neighborhood, resolve
from couch.learn.rewards import labels, segments
from couch.manager.candidates import place_e_g
from couch.memory.replay import GOAL, TABLES, fields
from couch.memory.topomap import Snapshot
from couch.student.goal_encoder import FLAG
from couch.student.planner import Planner
from couch.teacher.guards import FAMILY, SOURCE, SUCCESS, TYPE


class Replay:
    def __init__(self, m, goals):
        self.m, self.goals = m, goals

    def __len__(self):
        return len(self.m["t"])

    def goal_inputs(self, ids):
        return self.goals["encoder_inputs"][ids]


@pytest.fixture
def data():
    cfg = load("sm64")
    cfg["learn"]["burnin"] = 8
    cfg["rewards"]["her"].update(p=1, node_frac=1, k_range=[64, 64])
    m = {k: np.zeros((1400, *shape), dtype) for k, (dtype, shape) in fields(2, 1, 25).items()}
    m["t"][:] = np.arange(1400)
    m["node_id"][:102], m["node_id"][102:105], m["node_id"][105:] = 0, 1, 2
    m["goal_instance_id"][:110], m["goal_instance_id"][110:] = 1, 2
    m["planner_ids"][:] = -1
    m["planner_ids"][:, :3] = [0, 1, 2]
    m["planner_feats"][:] = 4
    m["planner_adj"][:, 0, 1] = 1
    m["flags"][:] = 0.25
    m["tgt_feat"][:] = 2
    m["tfeats"][:] = 3
    m["tgt_mask"][:] = 1
    m["c"][:, 0] = np.arange(1400) / 1000
    goals = np.zeros(3, GOAL)
    goals["valid"], goals["target_node"] = 1, -1
    goals["encoder_inputs"] = np.random.default_rng(4).normal(size=(3, 945))
    replay = Replay(m, goals)
    views = np.eye(256, dtype=np.float16)[:3, None]
    snap = Snapshot(
        dict(
            next_id=3,
            t=1400,
            tau_loc=0.7,
            tau_merge=0.8,
            views=views,
            view_count=np.ones(3, np.int32),
            merged_into=np.full(3, -1),
            created_t=np.array([0, 90, 105]),
            edge_ab=np.array([[0, 1], [1, 2]]),
            edge_first_t=np.array([95, 110]),
            edge_trav=np.ones(2, np.uint8),
        )
    )
    win = {k: v[None, 92:125].copy() for k, v in m.items()}
    lab = labels(win, snap, cfg)
    lab["ground_valid"][:] = True
    lab["tnode_valid"][:] = True
    lab["intent_valid"][:] = True
    lab["contract_valid"][:] = True
    lab["completion"][:, 2], lab["completion_paid"][:, 2] = 1, 1
    lab["r_root"][:, 12] = 1
    return cfg, replay, snap, win, lab


def run(data, **kwargs):
    cfg, replay, snap, win, lab = data
    return resolve(win, lab, replay, snap, cfg, np.random.default_rng(3), **kwargs)


def test_her_uses_future_node_and_exact_potential(data):
    cfg, replay, snap, win, lab = data
    original = deepcopy((win, lab, replay.goals))
    out = run(data)
    assert out["kind"].tolist() == [1]
    np.testing.assert_allclose(out["g"][0, :, :256], np.broadcast_to(place_e_g(snap.desc(2, 0)), (25, 256)), atol=1e-3)
    np.testing.assert_allclose(
        out["lab"]["phi"][0], np.exp(-np.array([2, 2, 1, 1, 1] + [0] * 20) / cfg["potential"]["hop_scale"])
    )
    assert np.flatnonzero(out["lab"]["completion"][0]).tolist() == [14]
    assert np.flatnonzero(out["valid"][0]).tolist() == list(range(15))
    assert (out["critic_weight"] == cfg["rewards"]["her"]["critic_weight"]).all()
    assert (out["instance"] == -1).all()
    assert out["wm_seg_id"].dtype == np.int64
    assert out["d"]["F"] is win["F"]
    assert out["local_valid"] is out["valid"]
    np.testing.assert_array_equal(out["d"]["goal_instance_id"][:, :8], win["goal_instance_id"][:, :8])
    np.testing.assert_array_equal(out["d"]["goal_instance_id"][:, 8:], out["instance"])
    np.testing.assert_array_equal(out["g_sem"], replay.goal_inputs(win["goal_instance_id"][:, 8:]))
    np.testing.assert_array_equal(
        out["wm_seg_id"][0],
        segments(win["goal_instance_id"][0, 8:], *(lab[k][0] for k in ("completion", "life_lost", "reset")))[0],
    )
    assert (out["flags"][..., 8:16] == 0).all()
    assert (out["flags"][..., FLAG["tracked"] : FLAG["hazards"] + 1] == 0).all()
    for key in (
        "ground_valid",
        "tnode_valid",
        "intent_valid",
        "contract_valid",
        "loc_target",
        "life_lost",
        "reset",
        "r_root",
    ):
        np.testing.assert_array_equal(out["lab"][key], lab[key])
    for before, after in zip(original[:2], (win, lab), strict=True):
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
    np.testing.assert_array_equal(original[2], replay.goals)


def test_her_planner_inputs_causal(data):
    cfg, _, snap, _, _ = data
    ids, feats, adj = neighborhood(snap, 0, 2, 100, cfg)
    assert ids.tolist() == [0, 1]
    assert adj.tolist() == [[0, 1], [0, 0]]
    assert (feats[:, [0, 3, 4]] == 0).all()
    assert (feats[:, 2] == -1).all()
    ids2, _, adj2 = neighborhood(snap, 0, 2, 106, cfg)
    assert 2 in ids2
    assert not adj2[ids2.tolist().index(1), ids2.tolist().index(2)]
    ids3, _, adj3 = neighborhood(snap, 0, 2, 110, cfg)
    assert adj3[ids3.tolist().index(1), ids3.tolist().index(2)]
    out = run(data)
    assert not out["plan"]["stats_valid"].any()
    assert not np.any(np.all(out["plan"]["node_desc"][0, 0] == snap.desc(2, 0), axis=-1))
    np.testing.assert_array_equal(out["plan"]["desc_goal"][0, 0], snap.desc(2, 0))


@pytest.mark.parametrize("before,after", [(False, True), (True, False)])
def test_her_later_edge_state_cannot_rewrite_historical_planner(data, before, after):
    cfg, replay, snap, _, _ = data
    snap.edge_first_t[1] = 105
    replay.m["planner_adj"][:, 1, 2] = before
    replay.m["planner_adj"][120:, 1, 2] = after
    history = historical_edges(replay, snap, [115, 125])
    assert history[115][1] == before and history[125][1] == after
    snap.edge_trav[1] = after
    ids, _, adj = neighborhood(snap, 1, 2, 115, cfg, history[115])
    a, b = ids.tolist().index(1), ids.tolist().index(2)
    assert adj[a, b] == before
    snap.edge_trav[1] = before
    ids2, _, adj2 = neighborhood(snap, 1, 2, 115, cfg, history[115])
    np.testing.assert_array_equal(ids, ids2)
    np.testing.assert_array_equal(adj, adj2)


def test_her_resolve_uses_recorded_edge_state_before_teleport_healing(data):
    _, replay, snap, _, _ = data
    snap.edge_first_t[1] = 105
    replay.m["planner_adj"][120:, 1, 2] = 1
    out = run(data)
    assert out["kind"].tolist() == [1]
    for tick in (115, 120):
        j = tick - 100
        pl = out["plan"]
        ids = pl["node_desc"][0, j, pl["nmask"][0, j].astype(bool)].argmax(-1).tolist()
        if tick < 120:
            assert 1 not in ids
        else:
            assert pl["adj"][0, j, ids.index(1), ids.index(2)]


def test_her_edge_history_retains_unobserved_pairs_and_appends_cache(data):
    _, replay, snap, _, _ = data
    replay.m["planner_adj"][:, 1, 2] = 1
    replay.m["planner_ids"][120:, 1] = -1
    replay.m["planner_adj"][120:, 1, 2] = 0
    history = historical_edges(replay, snap, [125])
    assert history[125][1]
    replay.m = {k: np.concatenate([v, v[-1:]], axis=0) for k, v in replay.m.items()}
    replay.m["t"][-1] = 1400
    replay.m["planner_ids"][-1, 1] = 1
    history = historical_edges(replay, snap, [125, 1400])
    assert history[125][1] and not history[1400][1]
    assert replay._her_planner_events[0] == 1401
    assert replay._her_planner_events[1].tolist() == [0, 120, 1400]
    snap.edge_ab = snap.edge_ab[::-1].copy()
    reordered = historical_edges(replay, snap, [-1, 125, 1400, 1400, 2000])
    assert not reordered[-1].any()
    np.testing.assert_array_equal(reordered[125], history[125][::-1])
    np.testing.assert_array_equal(reordered[2000], history[1400][::-1])
    snap.merged_into[1] = 0
    assert not historical_edges(replay, snap, [125])[125].any()
    snap.edge_ab = np.empty((0, 2), np.int64)
    assert historical_edges(replay, snap, [125])[125].shape == (0,)
    assert historical_edges(replay, snap, []) == {}


def test_her_unknown_breaks_completion_and_zeroes_unresolvable_shaping(data):
    data[3]["node_id"][0, 18] = -1
    out = run(data)
    assert not out["valid"][0, 10]
    assert not out["lab"]["phi"].any()
    assert np.flatnonzero(out["lab"]["completion"][0]).tolist() == [20]
    data[3]["node_id"][0, 8:22] = -1
    assert run(data) is None


def test_her_unknown_after_completion_cannot_erase_earned_progress(data):
    data[3]["node_id"][0, 28:] = -1
    out = run(data)
    assert np.flatnonzero(out["lab"]["completion"][0]).tolist() == [14]
    assert out["lab"]["phi"][0, 14] == 1
    assert 0 < out["lab"]["phi"][0, 0] < 1


@pytest.mark.parametrize("terminal", ["life_lost", "reset"])
def test_her_stops_at_first_physical_terminal(data, terminal):
    data[4][terminal][0, 9] = 1
    out = run(data)
    assert not out["lab"]["completion"].any()
    assert out["valid"][0, 9] and not out["valid"][0, 10:].any()
    assert out["lab"]["phi_next"][0, 9] == 0
    assert out["lab"][terminal][0, 9] == 1


def test_her_respects_future_holdout_and_branch_draw(data):
    cfg, replay, _, _, _ = data
    replay.m = {k: v[:1364] for k, v in replay.m.items()}
    assert run(data) is None
    cfg["rewards"]["her"]["node_frac"] = 0
    assert run(data) is None


def test_her_keeps_ineligible_rows_original(data):
    cfg, replay, snap, win, lab = data
    win, lab = ({k: np.repeat(v, 2, axis=0) for k, v in row.items()} for row in (win, lab))
    win["view_idx"][1] = 1
    out = resolve(win, lab, replay, snap, cfg, np.random.default_rng(3))
    assert out["kind"].tolist() == [1, 0]
    np.testing.assert_array_equal(out["g"][1], replay.goal_inputs(win["goal_instance_id"][1, 8:]))
    np.testing.assert_array_equal(out["instance"][1], win["goal_instance_id"][1, 8:])
    np.testing.assert_array_equal(out["flags"][1], win["flags"][1, 8:])
    np.testing.assert_array_equal(out["plan"]["node_feats"][1], win["planner_feats"][1, 8:])
    np.testing.assert_array_equal(out["plan"]["stats_valid"][1], lab["nmask"][1])
    assert (out["critic_weight"][1] == 1).all()
    for key in lab:
        np.testing.assert_array_equal(out["lab"][key][1], lab[key][1])


def test_her_planner_missing_stats_distinct_from_observed_zero():
    torch.manual_seed(7)
    planner = Planner(d=16, layers=1, heads=2, biased_heads=1).eval()
    inputs = dict(
        desc=torch.zeros(1, 2, 256),
        feats=torch.zeros(1, 2, 6),
        adj=torch.zeros(1, 2, 2),
        nmask=torch.ones(1, 2),
        desc_cur=torch.zeros(1, 256),
        desc_goal=torch.zeros(1, 256),
        gctx=torch.zeros(1, 256),
        is_place=torch.ones(1, dtype=torch.bool),
        u=torch.zeros(1, 5632),
        n_loop=1,
    )
    states = []
    hook = planner.blocks[0].register_forward_pre_hook(lambda _, args: states.append(args[0].detach().clone()))
    with torch.no_grad():
        original = planner(**inputs)
        observed = planner(**inputs, stats_valid=torch.ones(1, 2, dtype=torch.bool))
        missing = planner(**inputs, stats_valid=torch.zeros(1, 2, dtype=torch.bool))
    hook.remove()
    assert all(torch.equal(a, b) for a, b in zip(original, observed, strict=True))
    torch.testing.assert_close(states[0][:, 3:] - states[2][:, 3:], planner.node.bias[None, None].expand(1, 2, -1))
    assert not torch.equal(observed[1], missing[1])


class Psi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(()))

    def psi(self, f, g):
        assert not f[..., 192:328].any()
        assert not g[..., 284:940].any()
        return f[:, -1, 0]


def test_her_caption_is_pure_psi_with_zero_targets_and_real_embedding(data):
    cfg, _, _, _, _ = data
    cfg["rewards"]["her"]["node_frac"] = 0
    clips = np.zeros(3, np.dtype(TABLES["clip_labels"]))
    clips["t_end"], clips["query_t"] = 110, [251, 261, 271]
    clips["caption"] = [b"held out", b"walked onto the bridge", b""]
    seen = []

    def embed(texts):
        seen.extend(texts)
        return np.eye(256, dtype=np.float32)[[7]]

    out = run(data, clips=clips, embed=embed, version=SimpleNamespace(net=Psi(), w=1))
    assert seen == ["walked onto the bridge"]
    assert out["kind"].tolist() == [2]
    goal = out["g"][0, 0]
    assert goal[7] == 1 and goal[:256].sum() == 1
    assert goal[256 + FAMILY.index("text")] == 1
    assert goal[259 + TYPE.index("other")] == 1
    assert goal[267 + SUCCESS.index("teacher_verify")] == 1
    assert goal[940 + SOURCE.index("self")] == 1
    np.testing.assert_allclose(out["lab"]["phi"][0], np.arange(100, 125) / 1000, atol=1e-4)
    assert np.flatnonzero(out["lab"]["completion"][0]).tolist() == [10]
    assert not out["valid"][0, 11:].any()
    assert not out["plan"]["goal_is_place"].any()
