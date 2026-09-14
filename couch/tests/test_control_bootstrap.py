import numpy as np
import pytest
import torch

from couch.assessor.versions import phi_target
from couch.configs import load
from couch.learn.losses import held_gain


def test_area_weighted_potential_is_continuous_and_telescopes():
    for cx, cy in ((0.5, 0.5), (0.1, 0.9)):
        assert phi_target(1, cx, cy, 0, True) == 0
        assert phi_target(1, cx, cy, 1e-12, True) <= 1e-6
    rng = np.random.default_rng(0)
    area = rng.uniform(0, 1, 100)
    tracked = rng.integers(0, 2, 100)
    p = phi_target(tracked, rng.random(100), rng.random(100), area, True)
    gamma = 0.997
    for terminal in (False, True):
        q = p.copy()
        if terminal:
            q[-1] = 0
        reward = gamma * q[1:] - q[:-1]
        assert np.dot(gamma ** np.arange(99), reward) == pytest.approx(gamma**99 * q[-1] - q[0])


def interval(n=6):
    tf = torch.zeros(1, n, 6, 8)
    tf[:, :, 0, :2] = 0.5
    tf[:, :, 0, 2] = torch.linspace(0.01, 0.04, n)
    return dict(
        phi=phi_target(1, tf[:, :, 0, 0], tf[:, :, 0, 1], tf[:, :, 0, 2], True),
        goal_instance_id=torch.ones(1, n, dtype=torch.int64),
        a=torch.zeros(1, n, 3, dtype=torch.int64),
        tfeats=tf,
        tgt_feat=torch.ones(1, n, 6, 128),
        tgt_mask=torch.ones(1, n, 6),
        local_valid=torch.ones(1, n, dtype=torch.bool),
        ambiguous=torch.zeros(1, n, dtype=torch.bool),
        flags=torch.zeros(1, n, 32),
        override_mask=torch.ones(1, n, 3, dtype=torch.bool),
    )


def test_control_credit_requires_one_observed_held_approach():
    d = interval()
    assert held_gain(d, 5, 0.005, 1.05).tolist() == [[True] * 5 + [False]]
    for key, index, value in (
        ("tfeats", (0, 2, 0, 2), 0),
        ("tfeats", (0, 2, 0, 3), 1),
        ("tgt_feat", (0, 2, 0, 0), 0),
        ("tgt_mask", (0, 2, 0), 0),
        ("a", (0, 2, 1), 1),
        ("ambiguous", (0, 2), True),
        ("flags", (0, 2, 25), 1),
        ("flags", (0, 2, 26), 1),
        ("goal_instance_id", (0, 2), 2),
        ("goal_instance_id", (0, slice(None)), -1),
        ("local_valid", (0, 2), False),
    ):
        broken = {k: v.clone() for k, v in d.items()}
        broken[key][index] = value
        assert not held_gain(broken, 5, 0.005, 1.05).any(), (key, index)
    d["tfeats"][:, -1, 0, 2] = d["tfeats"][:, 0, 0, 2]
    assert not held_gain(d, 5, 0.005, 1.05).any()


@pytest.mark.parametrize("end_area", [0.02, 0.0192])
def test_centering_credit_with_nearly_constant_extent_keeps_validity_guards(end_area):
    d = interval(11)
    tf = d["tfeats"][:, :, 0]
    tf[:, :, 1], tf[:, :, 2] = torch.linspace(0.2, 0.45, 11), torch.linspace(0.02, end_area, 11)
    d["phi"] = phi_target(1, tf[:, :, 0], tf[:, :, 1], tf[:, :, 2], True)
    d["a"][:, :, 0] = 17
    assert held_gain(d, 10, 0.002, 0.95).tolist() == [[True] * 10 + [False]]
    assert not held_gain(d, 5, 0.005, 1.05).any()
    for key, index, value in (
        ("tfeats", (0, 5, 0, 2), 0),
        ("tfeats", (0, 5, 0, 3), 1),
        ("tgt_feat", (0, 5, 0, 0), 0),
        ("tgt_mask", (0, 5, 0), 0),
        ("a", (0, 5, 1), 1),
        ("ambiguous", (0, 5), True),
        ("flags", (0, 5, 25), 1),
        ("flags", (0, 5, 26), 1),
        ("goal_instance_id", (0, 5), 2),
        ("local_valid", (0, 5), False),
        ("override_mask", (0, 5), False),
    ):
        broken = {k: v.clone() for k, v in d.items()}
        broken[key][index] = value
        assert not held_gain(broken, 10, 0.002, 0.95).any(), (key, index)


def test_run_config_reaches_each_process_without_changing_defaults(tmp_path):
    (tmp_path / "config.yaml").write_text("potential:\n  area_weighted: true\nlearn:\n  B: 12\n")
    cfg = load("sm64", tmp_path)
    assert cfg["potential"]["area_weighted"] and cfg["learn"]["B"] == 12
    assert cfg["learn"]["T"] == load("sm64")["learn"]["T"]
    assert "area_weighted" not in load("sm64")["potential"]
