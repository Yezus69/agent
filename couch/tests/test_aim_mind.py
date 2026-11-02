import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import aim as driver
from couch.agent.aim import L, NEUTRAL, Library


def mind_with(repeat, n=2):
    a = SimpleNamespace(go=0, gate=0, practice_ticks=10 * L, practice_repeat=repeat, practice_stick=1, practice_commit=0, p_target=0.0, hit=10.0, engage=300.0, stay=25.0)
    m = driver.Mind(a, n, torch.device("cpu"), driver.Targets("/nonexistent/targets.pt"), "/tmp", np.random.default_rng(0))
    pads = np.zeros((6, L, 8), np.uint8)
    for k in range(6):
        pads[k, :, 0] = NEUTRAL if k % 2 else 7
        pads[k, k, 1] = 1
        pads[k, (k + 3) % L, 1 + (k % 3)] = 1
    m.lib = Library(pads)
    m.ids, m.zt, m.th_eng = [0], torch.zeros(1, 256), np.array([1e9])
    m.allow = [np.ones(6, bool)]
    m.z = torch.zeros(n, 256)
    return m


@torch.no_grad()
def chunks_played(m, ticks, lit):
    seen = []
    for t in range(ticks):
        out = m.practise(t, lit)
        if out and m.pos[0] == 1:
            seen.append(int(m.last[0]))
    return seen


def test_each_practice_draw_is_played_the_set_number_of_times_in_a_row():
    m = mind_with(3)
    seen = chunks_played(m, 9 * L, np.array([True, False]))
    assert len(seen) >= 6
    assert seen[0] == seen[1] == seen[2] and seen[3] == seen[4] == seen[5]
    assert m.acc["practice_chunks"] == len(seen)


def test_without_repeat_every_chunk_is_a_fresh_draw():
    m = mind_with(1)
    seen = chunks_played(m, 9 * L, np.array([True, True]))
    assert len(set(seen)) > 2 and m.reps[0] == 0


@torch.no_grad()
def test_a_moving_chunk_keeps_the_habits_stick_and_a_still_chunk_does_not():
    m = mind_with(1)
    for t in range(3 * L):
        out = m.practise(t, np.array([True, False]))
        if 0 in out:
            pad, md, keep = out[0]
            assert md == 2 and keep == bool(m.plan[0][0, 0] != NEUTRAL)
            assert 1 not in out


@torch.no_grad()
def test_a_closed_gate_keeps_a_body_out_of_practice():
    m = mind_with(1)
    m.a.gate = 1
    m.z = torch.zeros(2, 256)
    m.z[0, 0], m.z[1, 0] = 1.0, -1.0
    w = np.zeros(257)
    w[0], w[-1] = 10.0, 30.0
    m.gate = (w, 35.0)
    for t in range(4 * L):
        out = m.practise(t, np.array([True, True]))
        assert 1 not in out
    assert m.state[0] == 2 and m.state[1] == 0


@torch.no_grad()
def test_buttons_only_practice_never_takes_the_stick():
    m = mind_with(1)
    m.a.practice_stick = 0
    kept = []
    for t in range(6 * L):
        out = m.practise(t, np.array([True, False]))
        if 0 in out:
            kept.append(out[0][2])
    assert kept and all(kept)


@torch.no_grad()
def test_a_committed_practice_period_keeps_its_first_chunks_stick_mode():
    for seed in range(6):
        m = mind_with(1)
        m.rng = np.random.default_rng(seed)
        m.a.practice_commit = 1
        modes = []
        for t in range(9 * L):
            out = m.practise(t, np.array([True, False]))
            if 0 in out and m.pos[0] == 1:
                modes.append(int(m.plan[0][0, 0] == NEUTRAL))
        assert len(modes) >= 6 and len(set(modes)) == 1


@torch.no_grad()
def test_without_commit_a_period_mixes_standing_and_moving_chunks():
    m = mind_with(1)
    modes = []
    for t in range(9 * L):
        out = m.practise(t, np.array([True, False]))
        if 0 in out and m.pos[0] == 1:
            modes.append(int(m.plan[0][0, 0] == NEUTRAL))
    assert len(set(modes)) == 2
