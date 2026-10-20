import numpy as np
import torch

from couch.agent.sense import DEATH, ENTRY, EXIT, FADE, HIT, WET, Sense, outcome


class Head:
    def __init__(self, n):
        self.out_features = 8
        self.z = torch.full((n, 8), -9.0)

    def __getitem__(self, k):
        return self

    def __call__(self, f):
        return self.z


class Hurt:
    def __init__(self, n, wetok=1.0):
        self.state, self.wetok, self.dp = Head(n), torch.tensor(wetok), torch.zeros(n)

    def feat(self, frames):
        return torch.zeros(len(frames), 4)

    def drop(self, fa, fb):
        return self.dp


def sense(n=2, wetok=1.0):
    return Sense(Hurt(n, wetok), lambda tok, foot: torch.zeros(len(tok), 3), n, "cpu")


def run(s, band, lum=120, wet=False, drop=0.0, ticks=1):
    n = len(s.meter)
    out = []
    for _ in range(ticks):
        s.hurt.state.z = torch.full((n, 8), -9.0)
        s.hurt.state.z[:, band] = 9.0
        s.hurt.state.z[:, 7] = 9.0 if wet else -9.0
        s.hurt.dp = torch.full((n,), drop)
        out.append(s.step(torch.full((n, 240, 320, 3), lum, dtype=torch.uint8), torch.zeros(n, 3, 1), torch.zeros(n, 3, 5), torch.zeros(n, dtype=torch.bool)))
    return out


def test_critical_then_fade_is_death():
    s = sense()
    run(s, 5, ticks=10)
    run(s, 0, ticks=20)
    run(s, 0, lum=0, ticks=8)
    assert s.died(0)
    assert outcome("fade", s.died(0)) == DEATH | FADE


def test_old_critical_is_not_death():
    s = sense()
    run(s, 5, ticks=10)
    run(s, 2, ticks=40)
    run(s, 0, lum=0, ticks=8)
    assert not s.died(0)
    assert outcome("fade", s.died(0)) == FADE


def test_restart_full_band_is_exit():
    s = sense()
    run(s, 1, ticks=40)
    run(s, 0, lum=0, ticks=8)
    assert outcome("exit", s.died(0)) == EXIT | FADE


def test_restart_after_critical_is_death():
    s = sense()
    run(s, 6, ticks=20)
    run(s, 0, lum=0, ticks=8)
    assert outcome("exit", s.died(0)) & DEATH and not outcome("exit", s.died(0)) & EXIT


def test_spawn_view_is_entry():
    s = sense()
    run(s, 6, ticks=20)
    run(s, 0, lum=0, ticks=8)
    assert outcome("enter", s.died(0)) == ENTRY


def test_old_head_keeps_death_v0():
    assert outcome("fade", None) == DEATH | FADE and outcome("exit", None) == EXIT | FADE


def test_wet_suppresses_hit():
    s = sense()
    bits = run(s, 1, wet=True, ticks=20)
    assert bits[-1][0][0] & WET
    bits = run(s, 3, drop=0.9, ticks=5)
    assert not any(b[0][0] & HIT for b in bits)
    bits = run(s, 3, drop=0.0, ticks=30) + run(s, 3, drop=0.9, ticks=1)
    assert bits[-1][0][0] & HIT


def test_meter_rule_when_wet_logit_untrained():
    s = sense(wetok=0.0)
    bits = run(s, 1, ticks=4)
    assert bits[-1][0][0] & WET and bits[-1][1][0] == 1
    bits = run(s, 3, drop=0.9, ticks=1)
    assert not bits[-1][0][0] & HIT


def test_dark_frame_has_no_hit_and_unknown_meter():
    s = sense()
    run(s, 3, ticks=30)
    bits, meter = run(s, 3, lum=0, drop=0.9)[-1]
    assert not bits[0] & HIT and meter[0] == 255
