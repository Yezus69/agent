from copy import deepcopy

import numpy as np
import pytest

from couch.configs import load
from couch.learn.grounding import box_target, labels
from couch.memory.replay import TABLES, fields


@pytest.fixture
def scene():
    cfg, R, C, W = load("sm64"), 8, 12, 48
    cfg["adapter"]["framebuffer"] = [C * 16, R * 16]
    win = {k: np.zeros((1, W, *shape), dtype) for k, (dtype, shape) in fields(R * C, 15, 67).items()}
    win["t"][0] = np.arange(100, 100 + W)
    win["goal_instance_id"].fill(91)
    win["tgt_mask"][..., 0] = 1
    win["tgt_feat"][..., 0, 1] = 1
    win["tfeats"][..., 0, :3] = [(2.5 / C), (4.5 / R), 1 / (R * C)]
    win["F"][..., 0] = 1
    for t in range(W):
        for row, col, feature in ((4, 2, 1), (4, 7 + min(max(t - 5, 0) // 4, 3), 2), (1, 9, 3)):
            win["F"][0, t, row * C + col] = np.eye(128, dtype=np.float16)[feature]
    rows = np.zeros(1, dtype=np.dtype(TABLES["contracts"]))
    rows["proposal_id"], rows["sent_frame_t"], rows["issued_t"] = 10, 105, 170
    rows["type"], rows["e_g"][:, 2] = 2, 1
    rows["boxes"][:, 0] = [500, 584, 625, 667]
    rows["tgt_valid"][:, 0] = 1
    rows["tgt_feats"][:, 0, 1] = 1
    return win, rows, cfg, 8


def test_grounding_tracks_the_proposal_through_burnin_not_the_active_target(scene):
    win, rows, cfg, burnin = scene
    out = labels(win, rows, cfg, burnin)
    valid = out["ground_valid"][0]
    assert valid[:28].all() and not valid[28:].any()
    assert np.all(out["ground_id"][0, valid] == 10)
    assert np.all(out["ground_e_g"][0, valid] == rows["e_g"][0])
    assert np.all(out["ground_type"][0, valid] == np.eye(8)[2])
    assert np.all(out["visible"][0, valid] == 1)
    targets = out["patch_target"][0, valid].reshape(-1, 8, 12)
    np.testing.assert_allclose(targets.sum((1, 2)), 1)
    assert not targets[:, :, :5].any()
    for j, target in enumerate(targets):
        col = 7 + min((j + burnin - 5) // 4, 3)
        assert target[4, col] > 0
        assert abs((target.sum(0) * (np.arange(12) + 0.5)).sum() - col - 0.5) < 0.01
    win["goal_instance_id"].fill(123)
    win["tgt_mask"].fill(0)
    win["tgt_feat"].fill(17)
    win["tfeats"].fill(1)
    changed = labels(win, rows, cfg, burnin)
    for key in out:
        np.testing.assert_array_equal(changed[key], out[key])


def test_grounding_source_and_propagation_deadline_are_exact(scene):
    win, rows, cfg, _ = scene
    out = labels(win, rows, cfg, 0)
    expected = box_target(rows["boxes"][0, 0], 8, 12)
    np.testing.assert_array_equal(out["patch_target"][0, 5], expected / expected.sum())
    assert not out["ground_valid"][0, :5].any()
    assert out["ground_valid"][0, 35] and not out["ground_valid"][0, 36:].any()
    cfg["student"]["grounder"]["propagate_labels_s"] = 1
    out = labels(win, rows, cfg, 0)
    assert out["ground_valid"][0, 15] and not out["ground_valid"][0, 16:].any()


def test_rgb_grounding_uses_source_boxes_without_dino_propagation(scene, monkeypatch):
    from couch.learn import grounding

    win, rows, cfg, burnin = scene
    cache = {}
    default = labels(win, rows, cfg, 0, cache=cache)
    assert default["ground_valid"].sum() > 1
    cfg["perception"]["tracker"]["rgb"] = dict(enabled=True)

    def no_update(*args, **kwargs):
        pytest.fail("RGB experiment must not propagate DINO grounding labels")

    monkeypatch.setattr(grounding.Tracker, "update", no_update)
    for trace in (None, cache):
        out = labels(win, rows, cfg, 0, cache=trace)
        np.testing.assert_array_equal(np.flatnonzero(out["ground_valid"][0]), [5])
        expected = box_target(rows["boxes"][0, 0], 8, 12)
        np.testing.assert_array_equal(out["patch_target"][0, 5], expected / expected.sum())
        np.testing.assert_array_equal(out["ground_e_g"][0, 5], rows["e_g"][0])
        assert out["visible"][0, 5] == 1
        assert not labels(win, rows, cfg, burnin, cache=trace)["ground_valid"].any()


@pytest.mark.parametrize("fault", ["missing_source", "source_pre_pca", "pre_pca", "gap", "reset"])
def test_grounding_never_propagates_across_missing_or_invalid_history(scene, fault):
    win, rows, cfg, burnin = scene
    reset_ticks = ()
    boundary = 12
    if fault == "missing_source":
        rows["sent_frame_t"] = 99
    elif fault == "source_pre_pca":
        win["pre_pca"][0, 5] = 1
    elif fault == "pre_pca":
        win["pre_pca"][0, boundary] = 1
    elif fault == "gap":
        win["t"][0, boundary:] += 1
    else:
        reset_ticks = (int(win["t"][0, boundary]),)
    out = labels(win, rows, cfg, burnin, reset_ticks=reset_ticks)
    if fault in ("missing_source", "source_pre_pca"):
        assert not out["ground_valid"].any()
    else:
        assert out["ground_valid"][0, : boundary - burnin].all()
        assert not out["ground_valid"][0, boundary - burnin :].any()


def test_grounding_track_loss_does_not_become_a_negative_visibility_label(scene):
    win, rows, cfg, burnin = scene
    win["F"][0, 6:] = np.eye(128, dtype=np.float16)[0]
    out = labels(win, rows, cfg, burnin)
    lost = 5 + cfg["perception"]["tracker"]["lost_ticks"] - burnin
    assert out["ground_valid"][0, :lost].all()
    assert not out["ground_valid"][0, lost:].any()
    assert np.all(out["visible"][out["ground_valid"]] == 1)


def test_grounding_overlapping_sources_have_order_independent_provenance(scene):
    win, rows, cfg, burnin = scene
    rows = np.repeat(rows, 3)
    rows["proposal_id"], rows["sent_frame_t"] = [10, 12, 11], [105, 109, 109]
    rows["boxes"][1, 0] = [125, 750, 250, 834]
    rows["e_g"][1], rows["type"][1] = np.eye(256)[3], 6
    rows["issued_t"] = [190, 180, 200]
    out = labels(win, rows, cfg, burnin)
    other = labels(win, rows[[2, 0, 1, 1]], cfg, burnin)
    for key in out:
        np.testing.assert_array_equal(other[key], out[key])
    assert out["ground_id"][0, 0] == 10
    assert np.all(out["ground_id"][0, 1:32] == 12)
    np.testing.assert_array_equal(out["ground_e_g"][0, 1], np.eye(256)[3])
    np.testing.assert_array_equal(out["ground_type"][0, 1], np.eye(8)[6])
    assert out["patch_target"][0, 1, 1 * 12 + 9] == 1
    assert not out["ground_valid"][0, 32:].any()


def test_box_target_uses_half_open_patch_center_boundaries():
    target = box_target([250, 250, 750, 750], 2, 2)
    np.testing.assert_array_equal(target, [1, 0, 0, 0])
    assert not box_target([0, 0, 200, 200], 2, 2).any()


def test_keep_boxes_resolve_immutable_goal_and_keep_stable_disjoint_ids(scene):
    from couch.learn.grounding import sources
    from couch.memory.replay import GOAL

    win, contracts, cfg, burnin = scene
    contracts["proposal_id"] = 1
    goals = np.zeros(4, GOAL)
    goals[1]["valid"], goals[1]["type"], goals[1]["encoder_inputs"][3] = 1, 6, 1
    macros = np.zeros(6, np.dtype(TABLES["macros"]))
    macros["instance"] = [0, 7, 2, 1, 1, 1]
    macros["sent_frame_t"], macros["boxes"], macros["tgt_valid"] = 105, contracts["boxes"][0], contracts["tgt_valid"][0]
    rows = sources(contracts, macros, goals)
    np.testing.assert_array_equal(rows["proposal_id"], [1, -5, -6, -7])
    np.testing.assert_array_equal(rows["e_g"][1:, 3], 1)
    np.testing.assert_array_equal(rows["type"][1:], 6)
    prior = sources(contracts, macros[:4], goals)
    np.testing.assert_array_equal(prior, rows[:2])
    out = labels(win, rows[1:2], cfg, burnin)
    valid = out["ground_valid"]
    assert valid.any() and (out["ground_id"][valid] == -5).all()
    np.testing.assert_array_equal(
        out["ground_e_g"][valid], np.broadcast_to(rows[1]["e_g"], out["ground_e_g"][valid].shape)
    )
    assert (out["ground_type"][valid, 6] == 1).all()
    np.testing.assert_array_equal(sources(None, None, goals).shape, (0,))


def test_runtime_masks_selected_source_and_evaluates_heldout_keep_boxes(scene, tmp_path):
    from couch.memory.replay import Replay, Table
    from couch.runtime.learner import providers

    win, contracts, cfg, burnin = scene
    replay = Replay(tmp_path / "replay", 96, 15, 67, 200)
    replay.n = 148
    replay.m["t"][:148] = np.arange(148)
    replay.m["F"][100:148] = win["F"][0]
    goal = np.zeros(945, np.float16)
    goal[3], goal[259 + 6] = 1, 1
    replay.add_goal(1, goal, 90, 60, 0, 0, 6, -1, 0)
    Table.open(replay.root, "ledger", "w")
    ct, mt = Table.open(replay.root, "contracts", "w"), Table.open(replay.root, "macros", "w")
    contracts["proposal_id"] = 1
    ct.append(**{k: contracts[0][k] for k in contracts.dtype.names})
    for i in range(4):
        mt.append(
            instance=1,
            sent_frame_t=110 if i == 3 else 0,
            boxes=contracts["boxes"][0],
            tgt_valid=[i == 3, 0, 0, 0, 0, 0],
        )
    win["goal_instance_id"].fill(1)
    cfg["learn"]["burnin"] = burnin
    pv = providers(tmp_path, cfg, replay, np.random.default_rng(0))
    out = pv["labels"](win, None)
    kept = out["ground_id"] == -5
    assert kept.any() and not out["ground_valid"][kept].any()
    assert out["ground_valid"][out["ground_id"] == 1].all()
    np.testing.assert_array_equal(out["ground_e_g"][kept, 3], 1)
    held = pv["ground_holdout"]()
    assert held["F"].shape == (1, 96, 128)
    np.testing.assert_array_equal(held["F"][0], replay.m["F"][110])
    np.testing.assert_array_equal(held["e_g"][0], goal[:256])
    assert held["type"].tolist() == [6]
    latest = contracts[0].copy()
    latest["proposal_id"], latest["sent_frame_t"] = 2, 115
    ct.append(**{k: latest[k] for k in contracts.dtype.names})
    out = pv["labels"](win, None)
    assert (out["ground_valid"][out["ground_id"] == 2]).all()
    assert out["ground_id"][0, 115 - 100 - burnin] == 2


def cached_equal(win, rows, cfg, bi, cache, resets=()):
    expected, actual = labels(win, rows, cfg, bi, resets), labels(win, rows, cfg, bi, resets, cache)
    for key in expected:
        np.testing.assert_array_equal(expected[key], actual[key])
    return actual


def test_cached_overlapping_windows_extend_prefix_and_use_current_provenance(scene):
    win, rows, cfg, bi = scene
    cache = {}
    for lo, hi, burnin in ((0, 18, 8), (2, 30, 4), (0, 48, 8), (6, 48, 2), (0, 48, 0)):
        cached_equal({k: v[:, lo:hi] for k, v in win.items()}, rows, cfg, burnin, cache)
    assert len(cache["tracks"]) == 1
    revised = np.repeat(rows, 3)
    revised["proposal_id"], revised["sent_frame_t"] = [10, -6, 12], [105, 109, 109]
    revised["e_g"][1:], revised["type"][1:] = np.eye(256)[3], 6
    revised["boxes"][1:, 0] = [125, 750, 250, 834]
    cached_equal(win, revised, cfg, bi, cache)
    cached_equal(win, revised[[2, 0, 1, 1]], cfg, bi, cache)
    revised["e_g"][2], revised["type"][2] = np.eye(256)[4], 7
    out = cached_equal(win, revised, cfg, bi, cache)
    hit = out["ground_id"] == 12
    assert out["ground_e_g"][hit, 4].all() and out["ground_type"][hit, 7].all()


@pytest.mark.parametrize("fault", ["reset", "pre_pca", "gap"])
@pytest.mark.parametrize("boundary", [6, 12])
def test_cached_trace_obeys_new_history_cuts(scene, fault, boundary):
    win, rows, cfg, bi = scene
    cache = {}
    cached_equal(win, rows, cfg, bi, cache)
    changed, resets = deepcopy(win), ()
    if fault == "reset":
        resets = (int(changed["t"][0, boundary]),)
    elif fault == "pre_pca":
        changed["pre_pca"][0, boundary] = 1
    else:
        changed["t"][0, boundary:] += 1
    cached_equal(changed, rows, cfg, bi, cache, resets)
    empty = {}
    cached_equal(changed, rows, cfg, bi, empty, resets)
    cached_equal(win, rows, cfg, bi, empty)


def test_cached_trace_configuration_grid_and_eviction_are_exact(scene, monkeypatch):
    from couch.learn import grounding

    win, rows, cfg, bi = scene
    cache = {}
    before = cached_equal(win, rows, cfg, bi, cache)
    cfg["perception"]["tracker"]["lost_thresh"] = 1.1
    cfg["perception"]["tracker"]["reacquire"]["min_sim"] = 1.1
    after = cached_equal(win, rows, cfg, bi, cache)
    assert not np.array_equal(before["ground_valid"], after["ground_valid"])
    for seconds in (1, 4, 2):
        cfg["student"]["grounder"]["propagate_labels_s"] = seconds
        cached_equal(win, rows, cfg, bi, cache)
    cfg["perception"]["tracker"]["matching_scale"] = np.linspace(0.5, 2, 128).tolist()
    cached_equal(win, rows, cfg, bi, cache)
    cfg["adapter"]["framebuffer"] = cfg["adapter"]["framebuffer"][::-1]
    cached_equal(win, rows, cfg, bi, cache)
    cfg["adapter"]["framebuffer"] = cfg["adapter"]["framebuffer"][::-1]
    monkeypatch.setattr(grounding, "CACHE_SIZE", 3)
    for sent in (105, 106, 107, 108, 105):
        rows["sent_frame_t"] = sent
        cached_equal(win, rows, cfg, bi, cache)
        assert len(cache["tracks"]) <= 3


def test_runtime_ground_cache_isolated_by_replay_owner_and_thread(scene, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident

    from couch.learn import rewards
    from couch.memory.replay import Replay, Table
    from couch.runtime.learner import providers

    win, rows, cfg, bi = scene
    cfg["learn"]["burnin"] = bi
    rows["proposal_id"], win["goal_instance_id"][:] = 1, 1
    calls, results, caches = [], [], []

    def traced(*args):
        caches.append((get_ident(), args[-1]))
        return labels(*args)

    monkeypatch.setattr(rewards, "ground_labels", traced)
    for owner in range(2):
        part = deepcopy(win)
        if owner:
            part["F"][0, 6:] = np.eye(128, dtype=np.float16)[0]
        root = tmp_path / str(owner)
        replay = Replay(root / "replay", 96, 15, 67, 160)
        replay.n, replay.m["t"][:148], replay.m["F"][100:148] = 148, np.arange(148), part["F"][0]
        replay.add_goal(1, np.zeros(945), 90, 60, 0, 0, 2, -1, 0)
        Table.open(replay.root, "ledger", "w")
        table = Table.open(replay.root, "contracts", "w")
        table.append(**{k: rows[0][k] for k in rows.dtype.names})
        provide = providers(root, cfg, replay, np.random.default_rng(0))["labels"]
        results.append(provide(part, None))
        expected = labels(part, rows, cfg, bi)
        for key in expected:
            np.testing.assert_array_equal(results[-1][key], expected[key])
        calls.append((provide, part))
    assert caches[0][1] is not caches[1][1]
    assert not np.array_equal(results[0]["ground_valid"], results[1]["ground_valid"])
    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(calls[0][0], calls[0][1], None).result()
    assert caches[-1][0] != caches[0][0] and caches[-1][1] is not caches[0][1]
    for key in labels(win, rows, cfg, bi):
        np.testing.assert_array_equal(other[key], results[0][key])


def test_grounder_learns_two_teacher_queries_for_the_same_frame(scene):
    import torch

    from couch.learn.losses import ground_loss
    from couch.student.grounder import Grounder

    torch.set_num_threads(1)
    torch.manual_seed(0)
    win, rows, cfg, _ = scene
    win["F"][:] = win["F"][0, 5]
    rows = np.repeat(rows, 2)
    rows["proposal_id"], rows["sent_frame_t"] = [10, 11], [105, 106]
    rows["boxes"][1, 0] = [125, 750, 250, 834]
    rows["e_g"][1], rows["type"][1] = np.eye(256)[3], 6
    lab = {k: torch.tensor(v[0, 5:7]) for k, v in labels(win, rows, cfg, 0).items()}
    frames = torch.tensor(win["F"][0, 5:7]).float()
    assert torch.equal(frames[0], frames[1]) and lab["ground_valid"].all()
    assert lab["patch_target"].argmax(-1).tolist() == [55, 21]
    net = Grounder(96, 8, 12, d=32, blocks=1, heads=4)
    opt_cfg = cfg["learn"]["opt"]
    opt = torch.optim.AdamW(net.parameters(), lr=opt_cfg["lr_sem"], weight_decay=opt_cfg["wd"])
    for _ in range(500):
        logits, visible = net(frames, lab["ground_e_g"], lab["ground_type"])
        loss = ground_loss(logits, lab["patch_target"], visible, lab["visible"], lab["ground_valid"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits, _ = net(frames, lab["ground_e_g"], lab["ground_type"])
        assert ((logits.softmax(-1) * lab["patch_target"]).sum(-1) > 0.8).all()
        assert torch.equal(logits.argmax(-1), lab["patch_target"].argmax(-1))
        old_goal = torch.eye(256)[1].expand(2, -1)
        old_type = torch.eye(8)[0].expand(2, -1)
        wrong, _ = net(frames, old_goal, old_type)
        torch.testing.assert_close(wrong[0], wrong[1], rtol=0, atol=0)
        assert (wrong.argmax(-1) == lab["patch_target"].argmax(-1)).sum() <= 1
