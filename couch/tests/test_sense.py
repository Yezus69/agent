import numpy as np
import torch

from couch.agent.sense import DEATH, ENTRY, EXIT, FADE, HIT, PAIR, WET, Hits, Sense, outcome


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
    bits = run(s, 2, ticks=10) + run(s, 3, ticks=10)
    assert not any(b[0][0] & HIT for b in bits)
    bits = run(s, 3, ticks=60) + run(s, 4, ticks=10)
    assert sum(bool(b[0][0] & HIT) for b in bits) == 1


def flicker(seq, **kw):
    d = Hits(1, **kw)
    return [int(d.step(np.array([b]), np.array([False]), np.array([p]), np.array([dk]))[0]) for b, p, dk in seq]


def test_decoder_ignores_flicker_and_counts_each_drop_once():
    seq = [(0, 0.0, False)] * 30 + [(2, 0.0, False)] * 4
    seq += [(1 if i % 3 == 0 else 2, 0.0, False) for i in range(56)]
    seq += [(3, 0.0, False) if i % 7 else (4, 0.0, False) for i in range(60)]
    seq += [(4, 0.0, False)] * 40 + [(5, 0.0, False), (4, 0.0, False)] * 10 + [(4, 0.0, False)] * 20
    hit = flicker(seq, k=3, m=5, alone=False, refr=15)
    assert sum(hit) == 3
    assert hit[30:40].count(1) == 1 and hit[90:100].count(1) == 1 and hit[150:160].count(1) == 1


def test_decoder_hidden_to_full_is_not_a_hit_and_fade_resets():
    seq = [(0, 0.0, False)] * 20 + [(1, 0.0, False)] * 20 + [(0, 0.0, False)] * 20 + [(3, 0.0, False)] * 20
    seq += [(0, 0.0, True)] * 10 + [(5, 0.0, False)] * 20
    hit = flicker(seq, k=3, m=5, alone=False)
    assert sum(hit) == 1 and hit[60:70].count(1) == 1


def test_decoder_pair_agreement_and_pair_alone():
    seq = [(2, 0.0, False)] * 30 + [(3, 0.0, False)] * 30 + [(3, 0.9, False)] * 3 + [(4, 0.0, False)] * 20 + [(4, 0.9, False)] * 3 + [(4, 0.0, False)] * 20
    hit = flicker(seq, k=3, m=5, w=10, alone=False, refr=15, back=0)
    assert sum(hit) == 1 and hit[63:66].count(1) == 1
    assert sum(flicker(seq, k=3, m=5, alone=True, j=3, refr=15, back=0)) == 3
    assert sum(flicker(seq, **PAIR)) == 2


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


def test_decoder_ping_pong_between_neighbour_bands_is_not_a_hit():
    seq = [(4, 0.0, False)] * 40 + ([(3, 0.0, False)] * 12 + [(4, 0.0, False)] * 12) * 3
    assert sum(flicker(seq, k=6, m=10, back=100)) == 0
    assert sum(flicker(seq, k=6, m=10, back=0, refr=5)) == 3


def test_support_needs_the_avatar_near_the_named_object_and_holds_three_ticks():
    from couch.agent.sense import Relate, Support
    torch.manual_seed(0)
    m = Support(m=2).eval()
    for r in m.members:
        torch.nn.init.zeros_(r.head[-1].weight)
        torch.nn.init.constant_(r.head[-1].bias, 3.0)
    ent = torch.zeros(2, 3, 8, 11)
    ent[:, :, 0, :] = torch.tensor([1, 1, 160, 100, 20, 30, 0, 0, 5, 0.9, 1])
    ent[:, :, 2, :] = torch.tensor([3, 3, 160, 140, 30, 50, 0, 0, 5, 0.3, 1])
    ent[1, :, 2, 2] = 20
    tok = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8)
    p = m(tok, ent, 3)
    assert p.shape == (2, 2) and (p[0] > 0.9).all() and (p[1] == 0).all()
    m.near.fill_(0.0)
    assert (m(tok, ent, 3)[1] > 0.9).all() and (m(tok, ent, 4) == m(tok, ent, 4)).all()
    m.near.fill_(1.0)
    assert (m(tok, ent, 4) == 0).all()
    rel = Relate(m, 2, "cpu")
    d = torch.zeros(2, dtype=torch.bool)
    held = [rel.step(tok[:, 1], ent[:, 1], 3, d) for _ in range(3)]
    assert [h.tolist() for h in held] == [[False, False], [False, False], [True, False]]


def test_support_ignores_a_target_box_drawn_on_the_avatar():
    from couch.agent.sense import Support
    m = Support(m=1).eval()
    torch.nn.init.constant_(m.members[0].head[-1].bias, 3.0)
    ent = torch.zeros(1, 3, 8, 11)
    ent[:, :, 0, :] = torch.tensor([1, 1, 160, 100, 20, 30, 0, 0, 5, 0.9, 1])
    ent[:, :, 2, :] = torch.tensor([3, 3, 160, 100, 16, 24, 0, 0, 5, 0.3, 1])
    assert (m(torch.zeros(1, 3, 15, 20, 64, dtype=torch.int8), ent, 3) == 0).all()
