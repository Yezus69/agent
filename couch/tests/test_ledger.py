import numpy as np
import torch

from couch.agent.learn import GAMMA, LAM, NSTEP, Agent, ends, evbits, vtarget
from couch.agent.ledger import COIN_DOWN, COIN_UP, DONE, GOAL, LIFE_DOWN, MASKED, PARAMS, RATE, Ledger, label, readings


def feed(led, rows, dark=None, flags=None):
    out = []
    for t, v in enumerate(rows):
        out += led.step(t, np.array([v]), np.array([bool(dark[t]) if dark is not None else False]), np.array([flags[t] if flags is not None else 0]))
    return out


def seq(*parts):
    rows = []
    for v, k in parts:
        rows += [v] * k
    return rows


def test_vtarget_index_is_exact_and_a_shift_fails():
    L, x = 40, 25
    r = torch.zeros(1, L)
    r[0, x] = 1.0
    v = torch.zeros(1, L)
    g = vtarget(r, torch.zeros(1, L, dtype=torch.bool), v)
    for t in range(L - NSTEP):
        want = GAMMA ** (x - t - 1) if 1 <= x - t <= NSTEP else 0.0
        assert abs(float(g[0, t]) - want) < 1e-6, (t, float(g[0, t]), want)
    shifted = torch.zeros(1, L)
    shifted[0, x + 1] = 1.0
    gs = vtarget(shifted, torch.zeros(1, L, dtype=torch.bool), v)
    assert not torch.allclose(g, gs)


def test_vtarget_bootstraps_n_ahead_and_stops_at_a_death():
    L = 40
    v = torch.arange(L, dtype=torch.float32)[None]
    g = vtarget(torch.zeros(1, L), torch.zeros(1, L, dtype=torch.bool), v)
    assert torch.allclose(g[0], (GAMMA ** NSTEP) * v[0, NSTEP:])
    r, end = torch.zeros(1, L), torch.zeros(1, L, dtype=torch.bool)
    r[0, 20], end[0, 20] = -RATE["lives"], True
    r[0, 22] = 7.0
    g = vtarget(r, end, torch.ones(1, L))
    assert abs(float(g[0, 15]) + RATE["lives"] * GAMMA ** 4) < 1e-6
    assert abs(float(g[0, 19]) + RATE["lives"]) < 1e-6
    assert abs(float(g[0, 20]) - (7.0 * GAMMA + GAMMA ** NSTEP)) < 1e-5


def test_toy_chain_value_converges_to_known_return():
    L, x = 60, 50
    r = torch.zeros(1, L)
    r[0, x] = 1.0
    v = torch.zeros(1, L)
    for _ in range(10):
        g = vtarget(r, torch.zeros(1, L, dtype=torch.bool), v)
        v = torch.cat([g, torch.zeros(1, NSTEP)], 1)
    for t in range(x):
        assert abs(float(v[0, t]) - GAMMA ** (x - t - 1)) < 1e-5


def test_ends_and_event_bits_follow_the_ledger_sources():
    src = torch.tensor([[0, LIFE_DOWN, COIN_UP, 0, GOAL]], dtype=torch.uint8)
    flag = torch.tensor([[0, 0, 0, DONE, 0]], dtype=torch.uint8)
    assert ends(src, flag).tolist() == [[False, True, False, True, False]]
    e, term = evbits(src, flag)
    assert e.tolist() == [[0, 1, 2, 0, 0]]
    assert term.tolist() == [[True, False, True, False, False]]


def test_death_charged_once_with_the_coin_reset_and_no_double_charge():
    k, n = PARAMS["k"], 400
    lives = seq((4, 200), (3, 100), (2, 100))
    dark = [180 <= t < 190 or 290 <= t < 295 for t in range(n)]
    led = Ledger(1)
    ev = feed(led, [[0, v, -1, 0] for v in lives], dark)
    d = [e for e in ev if e["field"] == "lives"]
    assert [e["tick"] for e in d] == [200, 300]
    assert d[0]["r"] == -RATE["lives"] and d[0]["src"] == LIFE_DOWN
    assert d[1]["r"] == 0.0 and d[1]["src"] == MASKED
    coins = seq((7, 150), (-1, 50), (0, 200))
    led = Ledger(1)
    ev = feed(led, [[0, 4, c, 0] for c in coins], [140 <= t < 150 for t in range(n)])
    c = [e for e in ev if e["field"] == "coins"]
    assert len(c) == 1 and c[0]["src"] == COIN_DOWN and abs(c[0]["r"] + 7 * RATE["coins"]) < 1e-9


def test_lives_flicker_without_a_transition_pays_nothing():
    led = Ledger(1)
    ev = feed(led, [[0, v, -1, 0] for v in seq((4, 100), (3, 60), (4, 100), (5, 40), (4, 100))])
    assert [e for e in ev if e["field"] == "lives"] == []


def test_windows_after_a_respawn_or_level_change_pay_nothing():
    rows = [[0, 4, c, 0] for c in seq((0, 100), (1, 100))]
    dark = [80 <= t < 90 for t in range(200)]
    led = Ledger(1)
    ev = feed(led, rows, dark)
    assert len(ev) == 1 and ev[0]["r"] == 0.0 and ev[0]["src"] == MASKED
    led = Ledger(1)
    ev = feed(led, [[0, 4, c, 0] for c in seq((0, 300), (1, 100))], [80 <= t < 90 for t in range(400)])
    assert len(ev) == 1 and ev[0]["r"] == RATE["coins"] and ev[0]["src"] == COIN_UP
    led = Ledger(1)
    ev = feed(led, [[0, 4, c, 0] for c in seq((0, 100), (1, 100))], None, [DONE if t == 95 else 0 for t in range(200)])
    assert ev[0]["r"] == 0.0


def test_goal_pays_once_per_id_per_body_and_survives_a_restart():
    led = Ledger(2)
    assert led.pay(0, "door") == RATE["goal"]
    assert led.pay(0, "door") == 0.0
    assert led.pay(1, "door") == RATE["goal"]
    again = Ledger(2)
    again.load(led.state())
    assert again.pay(0, "door") == 0.0 and again.pay(0, "castle") == RATE["goal"]
    assert led.pay(0, None) == 0.0


def test_coin_counter_must_be_on_screen_and_rises_are_capped():
    led = Ledger(1)
    ev = feed(led, [[0, 4, c, 0] for c in seq((-1, 300), (4, 60), (-1, 100))])
    assert [e for e in ev if e["r"] > 0] == []
    led = Ledger(1)
    ev = feed(led, [[0, 4, c, 0] for c in seq((1, 200), (7, 60), (1, 100))])
    assert [e for e in ev if e["r"] != 0] == []


def test_stars_need_the_hold_and_only_move_by_one():
    led = Ledger(1)
    ev = feed(led, [[0, 4, -1, s] for s in seq((0, 100), (6, 400), (0, 100), (1, 100), (0, 100))])
    assert [e for e in ev if e["field"] == "stars"] == []
    led = Ledger(1)
    ev = feed(led, [[0, 4, -1, s] for s in seq((0, 100), (1, 400))])
    st = [e for e in ev if e["field"] == "stars"]
    assert len(st) == 1 and st[0]["r"] == RATE["stars"] and st[0]["tick"] == 100


def test_readings_map_dark_and_absent_counters():
    cnt = np.array([[[-1, -1, -1, -1], [-1, 0, 4, 8], [3, 0, 4, 8]]], np.int16)
    val, dark = readings(cnt)
    assert dark.tolist() == [[True, False, False]]
    assert val[0, 1].tolist() == [-1, 4, -1, 0] and val[0, 2].tolist() == [-1, 4, 3, 0]


def test_label_on_a_store_writes_events_at_the_change_row(tmp_path):
    import json
    n, R = 1, 600
    (tmp_path / "meta.json").write_text(json.dumps({"n": n, "factors": [25] + [2] * 8}))
    cnt = np.zeros((R, n, 4), np.int16)
    cnt[:, 0, 2] = 4
    cnt[300:, 0, 2] = 3
    cnt[290:295] = -1
    cnt[:, 0, 0] = -1
    cnt.tofile(tmp_path / "count.bin")
    np.zeros((R, n), np.uint8).tofile(tmp_path / "flag.bin")
    np.arange(R, dtype=np.int64)[:, None].tofile(tmp_path / "tick.bin")
    r, src, evs, _ = label(tmp_path)
    assert r[300, 0] == -RATE["lives"] and src[300, 0] == LIFE_DOWN and (r != 0).sum() == 1


def test_objective_term_scale_is_fixed_and_death_outweighs_any_coin():
    from couch.agent.wm import EV, Model
    from couch.agent.learn import Value
    md = Model(d=32, depth=1, heads=2, dh=8, hid=32, span=40, ctx=20, view=8)
    ag = type("A", (), {})()
    ag.pmodel, ag.pvalue, ag.horizon, ag.unit = md.eval(), Value(24, 24).eval(), 20, 2.0
    f = Agent.objfn(ag, torch.zeros(1, 24), torch.zeros(1, dtype=torch.bool), torch.zeros(1, 6), torch.ones(1, dtype=torch.bool))
    zs = torch.randn(1, 3, 20, 32)
    gcost = torch.tensor([[1.0, 2.0, 100.0]])
    _, parts = f(zs, gcost)
    assert torch.allclose(parts[0, :, 0], LAM * gcost[0] / 2.0)
    _, parts2 = f(zs, gcost + 50.0)
    assert torch.allclose(parts2[0, :2, 0] - parts[0, :2, 0], torch.full((2,), LAM * 50.0 / 2.0))
    with torch.no_grad():
        md.ep[-1].weight.zero_()
        md.ep[-1].bias.fill_(-30.0)
        b = md.ep[-1].bias.view(len(EV), 2)
        b[EV.index("lives"), 1] = 30.0
        b[EV.index("coins"), 1] = 30.0
    s, parts = f(zs, gcost)
    assert (parts[0, :, 1] < 0).all() and abs(float(parts[0, 0, 1].detach()) - (RATE["coins"] - RATE["lives"])) < 1e-4
