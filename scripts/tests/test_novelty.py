import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from one import Novelty


def unit(x):
    return F.normalize(torch.as_tensor(x, dtype=torch.float32), dim=-1)


def fill(nov, home, ticks=400, explorer=None):
    rng = np.random.default_rng(0)
    lit = np.ones(nov.n, bool)
    pays = []
    for t in range(0, ticks):
        e = home.repeat(nov.n, 1) + 0.02 * torch.as_tensor(rng.standard_normal((nov.n, home.shape[1])), dtype=torch.float32)
        if explorer is not None:
            e[explorer] = torch.as_tensor(rng.standard_normal(home.shape[1]), dtype=torch.float32)
        v = nov(unit(e), lit, t)
        pays.append(nov.reward(v, lit, 0.001, warm=100))
    return np.array(pays)


def test_a_view_never_seen_scores_the_top_of_the_range_and_a_familiar_one_low():
    nov = Novelty(4, "cpu", cap=256, k=4, seed=1)
    home = unit(np.r_[1.0, np.zeros(15)])[None]
    fill(nov, home)
    lit = np.ones(4, bool)
    new = nov(unit(np.c_[np.zeros((4, 1)), np.eye(4, 15)]), lit, 401)
    old = nov(unit(home.repeat(4, 1)), lit, 402)
    assert (new == 10.0).all()
    assert (old < 2.0).all()


def test_dark_bodies_score_zero_and_are_not_remembered():
    nov = Novelty(2, "cpu", cap=64, k=2, seed=1)
    e = unit(np.eye(2, 8))
    m0 = nov.m
    out = nov(e, np.array([False, False]), 0)
    assert (out == 0).all() and nov.m == m0


def test_the_pay_rewards_the_body_that_keeps_reaching_new_states_and_charges_the_ones_at_home():
    nov = Novelty(4, "cpu", cap=256, k=4, seed=1)
    home = unit(np.r_[1.0, np.zeros(15)])[None]
    pays = fill(nov, home, ticks=600, explorer=0)[300:]
    assert pays[:, 0].mean() > 0 > pays[:, 1:].mean()


def test_the_yoked_control_pays_each_body_another_bodys_rarity():
    nov = Novelty(4, "cpu", cap=64, k=2, seed=3, yoke=1)
    assert sorted(nov.perm.tolist()) == [0, 1, 2, 3] and (nov.perm != np.arange(4)).all()
