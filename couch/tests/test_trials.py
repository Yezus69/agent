import numpy as np
import torch

from couch.agent.trials import ENOUGH, HORIZON, Ledger, Trials, arm_z, compile_moves, trial_loss

BTN = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START", "R"]
MOVES = [{"name": "stop", "stick": "center", "ticks": 4}, {"name": "long jump", "press": [["Z", 0, 2], ["A", 1, 2]], "ticks": 4}, {"name": "side", "stick": "reverse", "press": [["A", 1, 1]], "ticks": 3}]


class FakeTape:
    def __init__(self, rung, opt):
        self.c = len(rung)
        self.d = {"rung": rung[:, None], "opt": opt[:, None], "first": np.zeros((len(rung), 1), bool), "lit": np.ones((len(rung), 1), bool)}

    def read(self, k, rows, body):
        return self.d[k][rows, body]


def test_a_move_plays_its_program_and_marks_every_tick():
    tr = Trials(MOVES, BTN, 2, 41, 0, 1.0, 8)
    tr.pick = lambda place: 1
    prev = np.zeros((2, 10), np.uint8)
    prev[:, 0] = 22
    seen = []
    for t in range(5):
        pad, fresh, mu = prev.copy(), np.zeros(2, bool), np.full((2, 51), 0.5, np.float32)
        pad, fresh, mu, opt = tr.step(np.array([True, False]), np.array([3, 3]), prev, pad, fresh, mu, 50, 0.995, 0.005)
        seen.append((int(opt[0]), int(pad[0, 0]), int(pad[0, 1]), int(pad[0, 3]), bool(fresh[0]), round(float(mu[0, 50]), 3)))
        assert opt[1] == 0 and mu[1, 50] == 0.5 and mu[1, 0] == 0.5
        if opt[0]:
            assert mu[0, pad[0, 0]] > 0.99 and abs(mu[0, :41].sum() - 1) < 1e-5 and (mu[0, 41:50] > 0.5).tolist() == (pad[0, 1:] > 0).tolist()
        prev = pad
    assert [s[0] for s in seen] == [2, -2, -2, -2, 2]
    assert [s[1] for s in seen[:4]] == [22] * 4
    assert [(s[2], s[3]) for s in seen[:4]] == [(0, 1), (1, 1), (1, 0), (0, 0)]
    assert [s[4] for s in seen[:4]] == [True, True, True, True] and seen[0][5] == 0.995


def test_reverse_points_the_stick_back_and_centre_stays():
    tr = Trials(MOVES, BTN, 1, 41, 0, 1.0, 8)
    assert tr.back[22] == 2 and tr.back[10] == 14 and tr.back[12] == 12
    assert compile_moves(MOVES, BTN)[0][2] == 12


def test_a_move_never_tried_is_tried_and_one_known_to_lose_is_not():
    tr = Trials(MOVES, BTN, 1, 41, 0, 1.0, 8)
    tr.table = {"n": np.full((8, 3), 1e6), "gain": np.full((8, 3), -1.0), "sd": np.ones(8)}
    assert all(tr.pick(3) == -1 for _ in range(50))
    tr.table["gain"][3, 1] = 1.0
    assert all(tr.pick(3) == 1 for _ in range(50))
    tr.table["n"][:], tr.table["gain"][:] = 0, 0.0
    assert {tr.pick(3) for _ in range(200)} >= {0, 1, 2}
    assert all(Trials(MOVES, BTN, 1, 41, 0, 1.0, 8).pick(3) == -1 for _ in range(50))


def test_ordinary_play_is_a_window_with_no_move_tried_in_it():
    n = 600
    rung, opt = np.full(n, 5, np.int8), np.zeros(n, np.int8)
    opt[300], opt[301:304] = 1, -1
    led = Ledger(16, 3)
    led.scan(FakeTape(rung, opt), 0, n, 0)
    clean = [t for t in range(0, n - HORIZON - 1, 8) if not (opt[t:t + HORIZON + 1] != 0).any()]
    assert led.s["n0"][5] == len(clean) < len(range(0, n - HORIZON - 1, 8))


def test_a_move_that_only_ties_ordinary_play_is_not_worth_its_time():
    tr = Trials(MOVES, BTN, 1, 41, 0, 1.0, 8)
    tr.table = {"n": np.full((8, 3), 1e6), "gain": np.zeros((8, 3)), "sd": np.ones(8)}
    assert all(tr.pick(3) == -1 for _ in range(200))
    tr.table["gain"][3, 0] = 0.05
    assert all(tr.pick(3) == 0 for _ in range(50))


def test_the_ledger_counts_a_trial_once_against_ordinary_play_at_its_place():
    n = 400
    rung, opt = np.full(n, 5, np.int8), np.zeros(n, np.int8)
    rung[150:] = 9
    opt[120], opt[121:124] = 2, -2
    opt[300], opt[301:304] = 1, -1
    led = Ledger(16, 3)
    lo, won = led.scan(FakeTape(rung, opt), 0, 250, 0)
    assert lo == 250 - HORIZON - 1 and won == [(120, 5, 1)]
    lo, won = led.scan(FakeTape(rung, opt), lo, 400, 0)
    assert lo == 400 - HORIZON - 1 and won == []
    t = led.table()
    assert t["n"][5, 1] == 1 and t["n"].sum() == 1
    assert t["gain"][5, 1] > 0 and arm_z(t)[5, 1] == 0 and arm_z(t)[9, 0] == 0
    t["n"][5, 1], t["n0"][5] = 40.0, 400.0
    assert arm_z(t)[5, 1] > 3.0


def test_a_place_seen_a_few_times_cannot_make_a_move_sure():
    led = Ledger(16, 3)
    led.s["na"][5], led.s["suma"][5], led.s["sqa"][5] = 2000.0, 0.0, 2000.0 * 4.0
    led.s["na"][9], led.s["suma"][9], led.s["sqa"][9] = 3.0, -30.0, 300.0
    led.s["n"][9, 1], led.s["sum"][9, 1] = 1.0, 0.0
    t = led.table()
    assert t["sd"][9] >= 2.0 and t["gain"][9, 1] == 10.0 and arm_z(t)[9, 1] == 0.0
    led.s["n0"][5], led.s["sum0"][5], led.s["sq0"][5] = float(ENOUGH), float(ENOUGH), float(ENOUGH) * 2.0
    assert led.baseline()[0][5] == 1.0
    assert abs(led.reach()[5] - 1.0) < 1e-9 and abs(led.reach()[9] - 3.0 / 2003.0) < 1e-9


def test_only_trials_of_a_move_known_to_pay_that_paid_themselves_are_imitated():
    torch.manual_seed(0)
    P, T, B = 4, HORIZON + 40, 2
    L = P + T + 1
    bt = {"opt": torch.zeros(B, L, dtype=torch.int8), "rung": torch.full((B, L), 5, dtype=torch.int8), "first": torch.zeros(B, L, dtype=torch.bool), "lit": torch.ones(B, L, dtype=torch.bool),
          "pad": torch.zeros(B, L, 10, dtype=torch.uint8), "fresh": torch.zeros(B, L, dtype=torch.bool)}
    for b in range(B):
        bt["opt"][b, P + 10], bt["opt"][b, P + 11:P + 14] = 2, -2
        bt["pad"][b, P + 10:P + 14, 1], bt["fresh"][b, P + 10] = 1, True
    bt["rung"][0, P + 30:] = 9
    table = {"n": np.zeros((16, 3)), "gain": np.zeros((16, 3)), "sd": np.ones(16), "mean0": np.zeros(16), "n0": np.full(16, 1e6)}
    lg = torch.zeros(B, T, 51, requires_grad=True)
    loss, st = trial_loss(lg, bt, P, table, 41, 9)
    assert float(loss) == 0.0 and st["trial_paid"] == 0 and st["trial_ticks"] == 8
    table["n"][5, 1], table["gain"][5, 1] = 4.0, 3.0
    assert trial_loss(lg, bt, P, table, 41, 9)[1]["trial_paid"] == 0
    table["n"][5, 1], table["gain"][5, 1] = 25.0, 1.0
    loss, st = trial_loss(lg, bt, P, table, 41, 9)
    loss.backward()
    assert st["trial_paid"] == 4 and st["trial_w"] == 4.0
    g = lg.grad
    assert float(g[1].abs().sum()) == 0.0 and float(g[0, 10, 41]) < 0 and float(g[0, 10, 50]) < 0 and float(g[0, 11, 50]) > 0
    assert float(g[0, :10].abs().sum()) == 0.0 and float(g[0, 14:].abs().sum()) == 0.0
