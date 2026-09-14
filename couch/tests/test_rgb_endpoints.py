import copy

import numpy as np

from couch.assessor.versions import phi_target
from couch.learn import rewards
from couch.memory.replay import Replay
from couch.perception import tracker
from couch.tests.test_rewards import BURNIN, CFG, chain_map, fill, window


def test_rgb_prior_is_exact_old_goal_potential_and_bootstrap_geometry(tmp_path, monkeypatch):
    replay, snap = fill(tmp_path / "replay"), chain_map()
    cfg = copy.deepcopy(CFG)
    cfg["perception"]["tracker"]["rgb"] = {"enabled": True}
    cfg["potential"]["area_weighted"], cfg["learn"]["burnin"] = True, BURNIN
    prior = np.array([0.3, 0.7, 0.36, 0, 1, 0, 0, 1], np.float32)
    replay.m["tgt_mask"][150:250, 0] = 1
    replay.m["tfeats"][150:250, 0, 2] = 0.09
    replay.m["rgb_prior"][250] = prior
    replay.m["rgb_prior_active"][250] = 1

    def fail(*args, **kwargs):
        raise AssertionError("primary RGB endpoint must not reconstruct DINO tracking")

    monkeypatch.setattr(tracker, "Tracker", fail)
    rows = dict(keep=np.array([[5]]), nxt=np.array([[6]]), valid=np.ones((1, 1), bool), cont=np.ones((1, 1)))
    for active in (1, 0):
        replay.m["rgb_prior_active"][250] = active
        win = window(replay, [240], BURNIN + 20)
        labels = rewards.labels(win, snap, cfg, BURNIN, goals=replay.goals)
        expected = phi_target(active, *prior[:3], True)
        assert np.isclose(labels["phi_next"][0, 5], expected)
        boot = rewards.bootstrap_inputs(win, labels, rows, replay, snap, cfg)
        assert np.allclose(boot["flags"][0, 0, 8:16], prior * active, atol=1e-3)
        assert np.isclose(boot["flags"][0, 0, 23], active / 3, atol=1e-3)


def test_rgb_endpoint_keeps_secondary_dino_and_default_path(tmp_path):
    replay = fill(tmp_path / "replay")
    win = window(replay, [170], BURNIN + 20)
    win["tgt_mask"][:, :, 1] = 1
    win["rgb_prior"][0, 10] = [0.1, 0.2, 0.3, 0, 0, 1, 0, 0]
    win["rgb_prior_active"][0, 10] = 1
    default, mask = rewards.endpoint_targets(win, 0, 10, CFG)
    cfg = copy.deepcopy(CFG)
    cfg["perception"]["tracker"]["rgb"] = {"enabled": True}
    enabled, rgb_mask = rewards.endpoint_targets(win, 0, 10, cfg)
    assert np.array_equal(enabled[0], win["rgb_prior"][0, 10])
    assert not np.array_equal(enabled[0], default[0])
    assert np.array_equal(enabled[1:], default[1:]) and np.array_equal(rgb_mask, mask)
    cfg["perception"]["tracker"]["rgb"]["enabled"] = False
    disabled, disabled_mask = rewards.endpoint_targets(win, 0, 10, cfg)
    assert np.array_equal(default, disabled) and np.array_equal(mask, disabled_mask)


def test_replay_rgb_fields_preserve_legacy_read_and_default_append(tmp_path):
    replay = Replay(tmp_path / "replay", 12, 15, 67, 32)
    step = {k: np.zeros(v.shape[1:], v.dtype) for k, v in replay.m.items() if not k.startswith("rgb_prior")}
    replay.append(**step)
    loaded = Replay.open(tmp_path / "replay")
    assert not loaded.m["rgb_prior"][0].any() and loaded.m["rgb_prior_active"][0] == 0
    for name in ("rgb_prior", "rgb_prior_active"):
        replay.m.pop(name)._mmap.close()
        loaded.m.pop(name)._mmap.close()
        (tmp_path / "replay" / f"{name}.bin").unlink()
    legacy = Replay.open(tmp_path / "replay")
    assert len(legacy) == 1 and "rgb_prior" not in legacy.m and "rgb_prior_active" not in legacy.m
