import numpy as np
import torch

from couch.agent.one import EFF, NA, Net, Tape, TwoHot, Vault, logp, logp_probs, probs, returns, rl_batch, rl_loss, rl_parts, sample, tape_windows, vtrace


def filled(n=2, d=16, cap=2048, rows=1200, lid_at=None):
    tp = Tape(None, n, d, cap)
    rng = np.random.default_rng(0)
    for t in range(rows):
        tp.open(t)
        lid = np.zeros(n, np.int32) if lid_at is None else (t >= np.asarray(lid_at)).astype(np.int32)
        pad = np.zeros((n, 8), np.uint8)
        pad[:, 0] = rng.integers(25, size=n)
        tp.fill(t, rng.normal(size=(n, d)).astype(np.float16), pad, np.full((n, NA), 0.04, np.float16), np.ones(n, bool), np.ones(n, bool), lid, np.zeros(n, np.float32))
    return tp


def window(tp, b, s, T, P=EFF):
    rows = np.arange(s - P, s + T + 1) % tp.c
    return {k: getattr(tp, k)[rows, b][None] for k in ("h", "pad", "mu", "rew", "lid", "fresh", "lit", "cut", "ok", "best")}


class Controller:
    steer_task_edges = ()

    def say(self, word):
        return word[:, :3]

    def act(self, state, history):
        return torch.zeros(*state.shape[:2], NA)

    def critic(self, state, best, th):
        return state, torch.zeros_like(best)


def targets(bt, gamma=0.99, P=EFF):
    q = rl_parts(Controller(), None, rl_batch(bt, "cpu"), P, gamma)
    vs, _ = vtrace(q["v"], q["r"], q["disc"], q["valid"].float(), lam=1.0)
    return vs[0], q["valid"][0]


def test_late_star_reaches_earlier_rows():
    tp = filled(rows=1000, lid_at=[400, 1000])
    assert tp.pay(380, 0, 50.0)
    assert tp.end(380, 730, 0, won=True)
    assert tp.won[380, 0] and not tp.ok[381:400, 0].any() and tp.ok[400:731, 0].all()
    vs, valid = targets(window(tp, 0, 300, 200))
    assert float(vs[379 - 300]) > 49.0
    assert abs(float(vs[379 - 300 - 10]) - 50.0 * 0.99 ** 10) < 1e-2
    assert float(vs[390 - 300]) == 0.0


def test_death_cuts_at_its_row_and_masks_the_dark_rows():
    tp = filled(rows=700)
    assert tp.pay(600, 1, -1.0)
    assert tp.end(600, 699, 1)
    vs, valid = targets(window(tp, 1, 500, 150))
    assert abs(float(vs[599 - 500]) + 1.0) < 1e-5
    assert abs(float(vs[590 - 500]) + 0.99 ** 9) < 1e-4
    assert not bool(valid[600 - 500])
    assert not valid[601 - 500:].any()
    assert valid[:600 - 500].all()
    assert not tp.ok[698, 1] and tp.ok[699, 1]


def test_no_bootstrap_across_a_life_change():
    tp = filled(rows=700, lid_at=[650, 10 ** 9])
    tp.pay(651, 0, 7.0)
    vs, valid = targets(window(tp, 0, 600, 80))
    assert float(vs[649 - 600]) == 0.0
    assert not bool(valid[649 - 600])


def test_ignoring_the_cut_would_leak_the_next_life():
    tp = filled(rows=700)
    tp.pay(600, 1, -1.0)
    tp.end(600, 600, 1)
    tp.pay(640, 1, 5.0)
    bt = window(tp, 1, 500, 150)
    vs, _ = targets(bt)
    assert float(vs[599 - 500]) < 0
    bt["cut"][:] = False
    leak, _ = targets(bt)
    assert float(leak[599 - 500]) > 0


def test_windows_wait_for_the_lag():
    tp = filled(cap=1024, rows=1200)
    tp.h[np.arange(tp.t) % tp.c, :, 0] = np.arange(tp.t)[:, None]
    rng = np.random.default_rng(1)
    rows = tape_windows([tp], rng, 64, 80, lag=400)["h"][:, :, 0]
    assert rows.min() >= tp.t - tp.c and rows.max() < tp.t - 400
    assert np.all(np.diff(rows, axis=1) == 1)


def test_screen_tape_aligns_outgoing_actions_through_wrap_and_masks_gaps(tmp_path):
    t = Tape(tmp_path, 3, 2, 17, True, screen={"basis": "example", "span": 3})
    body = np.arange(3)
    for tick in range(21):
        t.open(tick)
        screen = np.column_stack([np.full(3, tick), body])
        pad = np.zeros((3, 8), np.uint8)
        pad[:, 0] = tick
        t.fill(tick, screen, pad, 0, False, (tick != 16) | (body != 0), (tick > 10) & (body == 1), 0,
               observed=screen if tick % 3 == 0 else None, received=(tick != 13) | (body != 2))
    reader = Tape(tmp_path)
    assert t.screen == reader.screen
    cursor, (h, start, end, pads) = reader.screen_windows(0, 0, 100)
    assert cursor == 18 and np.array_equal(start, h)
    assert np.array_equal(start + [3, 0], end)
    assert np.array_equal(pads[:, :, 0], start[:, :1] + np.arange(3))
    expected = {(k, i) for k in (6, 9, 12, 15) for i in range(3)} - {(9, 1), (12, 2), (15, 0)}
    assert set(map(tuple, start.tolist())) == expected
    assert reader.screen_windows(cursor, 0, 100) == (cursor, None)
    assert reader.screen_windows(0, 4, 100)[0] == 15


def test_screen_receipt_rejects_final_pad_match_with_mixed_execution():
    from scripts.one import screen_receipts

    class Receipts:
        def live(self):
            return np.ones(4, bool)

        def dones(self):
            return np.zeros(4, bool)

        def late_actions(self):
            return np.array([False, False, False, True])

        def submitted_sequences(self):
            return [4] * 4

        def action_intervals(self):
            old = {"iterations": 1, "seq": 3, "pad": [12, 0]}
            tried = {"iterations": 1, "seq": 4, "pad": [2, 0]}
            return [{"complete": True, "segments": steps} for steps in ([tried], [old, tried], [dict(tried, seq=3)], [tried])]

    assert screen_receipts(Receipts(), np.array([[2, 0]] * 4)).tolist() == [True, False, False, False]
    assert screen_receipts(Receipts(), np.array([[2, 0]] * 4), whole_interval=False).tolist() == [True, True, False, False]


def test_policy_replay_uses_the_goal_assigned_to_each_body(tmp_path):
    from couch.agent.one import WORDS

    words = np.eye(2, WORDS, dtype=np.float32)
    language = {"bodies": ["a", "b"], "embeddings": dict(zip(("a", "b"), words.tolist()))}
    tp = Tape(tmp_path, 2, 3, 64, True, language=language)
    for t in range(40):
        tp.open(t)
        tp.fill(t, [[0, 1, 2], [3, 4, 5]], 0, 0, False, True, [0, 1], 0, received=[True, False])
    bt = rl_batch(tape_windows([Tape(tmp_path)], np.random.default_rng(22), 8, 4, lag=0), "cpu")
    body = bt["lid"][:, EFF].long()
    assert body.unique().numel() == 2 and torch.equal(bt["word"], torch.from_numpy(words)[body])
    assert torch.equal(bt["ok"][:, EFF], body == 0) and not bt["cut"].any()

    out = rl_parts(Controller(), None, bt, EFF, 0.9)
    expected = bt["h"][:, EFF:].float() + bt["word"][:, None, :3]
    assert torch.equal(out["hs"], expected[:, :-1]) and torch.equal(out["vlg"], expected)
    controller = Controller()
    controller.say = torch.nn.Linear(WORDS, 3, bias=False)
    bt["unbound"][:] = (body == 0)[:, None]
    rl_parts(controller, None, bt, EFF, 0.9)["hs"].sum().backward()
    assert not controller.say.weight.grad[:, 0].any() and (controller.say.weight.grad[:, 1] > 0).all()


def test_returns_and_vault_match_vtrace_on_policy():
    rew = np.zeros(50, np.float32)
    rew[30] = 2.0
    cut = np.zeros(50, bool)
    cut[40] = True
    rew[40] = -1.0
    lid = np.zeros(50, np.int32)
    R = returns(rew, cut, lid, 0.9)
    assert abs(R[29] - (2.0 - 0.9 ** 10)) < 1e-5 and abs(R[39] + 1.0) < 1e-6 and R[40] == 0.0 and abs(R[20] - (2.0 * 0.9 ** 9 - 0.9 ** 19)) < 1e-5
    v = Vault(k=2, longest=5)
    assert v.offer(1.0, {"h": np.zeros(10)}) and v.offer(3.0, {"h": np.zeros(10)}) and v.offer(2.0, {"h": np.zeros(10)})
    assert [s for s, _ in v.lives] == [3.0, 2.0] and not v.offer(0.5, {"h": np.zeros(10)})
    assert v.offer(4.0, {"h": np.arange(100), "word": np.arange(3)[None]}, peak=20)
    assert v.lives[0][1]["h"].tolist() == [18, 19, 20, 21, 22] and v.lives[0][1]["word"].tolist() == [[0, 1, 2]]


def test_unnamed_award_dependency_survives_a_vault_crop_and_stops_at_an_unreceived_action():
    from couch.agent.one import TAPE_KEYS, WORDS, award_credit
    tp = filled(n=1, rows=100)
    tp.ok[41, 0] = False
    tp.pay(70, 0, 5.25)
    tp.end(70, 70, 0, won=True)
    life = {k: getattr(tp, k)[:100, 0].copy() for k in TAPE_KEYS}
    life["word"], life["won"] = np.ones((1, WORDS), np.float32), tp.won[:100, 0].copy()
    life["ret"] = returns(life["rew"], life["cut"], life["lid"], 1, life["ok"])
    vault = Vault(1, longest=18, gamma=1)
    assert vault.offer(5, life, peak=49, award_pay=5)
    kept = vault.lives[0][1]
    assert not kept["won"].any() and not kept["cut"].any()
    assert kept["unbound"].tolist() == [False, False] + [True] * 16
    assert kept["ordinary_ret"].tolist() == [0, 0] + [0.25] * 16
    batch = vault.windows(np.random.default_rng(1), 2, 5, P=2)
    assert batch["unbound"].any() and np.all(batch["ordinary_ret"][batch["unbound"]] == 0.25)
    for field in ("unbound", "ordinary_ret"):
        del kept[field]
    old = vault.windows(np.random.default_rng(1), 2, 5, P=2)
    assert np.array_equal(batch["unbound"], old["unbound"]) and not old["ordinary_ret"].any()
    assert award_credit(life["rew"], life["cut"], life["lid"], life["ok"], life["won"])[1][70] == 0
    life["rew"][70] = 0.1
    assert award_credit(life["rew"], life["cut"], life["lid"], life["ok"], life["won"], 0.1)[1][70] == 0


def test_stored_probs_reproduce_the_logp():
    torch.manual_seed(0)
    lg = torch.randn(5, NA)
    a = sample(lg)
    pp = probs(lg).half()
    assert torch.allclose(logp(lg, a), logp_probs(pp, a), atol=2e-2)


def test_unconfirmed_outgoing_pad_stops_the_trace_without_ending_the_life():
    net, th = Net("S"), TwoHot()
    tape = filled(1, net.d, rows=80)
    tape.fresh[:] = False
    tape.ok[43, 0] = False
    batch = rl_batch(window(tape, 0, 40, 12), "cpu")
    before = rl_loss(net, net, th, batch, EFF, lam=1.0)[2]
    tape.pay(44, 0, 5.)
    batch = rl_batch(window(tape, 0, 40, 12), "cpu")
    after = rl_loss(net, net, th, batch, EFF, lam=1.0)[2]
    assert torch.equal(before[:, :4], after[:, :4])
    tape.ok[43, 0] = True
    batch = rl_batch(window(tape, 0, 40, 12), "cpu")
    confirmed = rl_loss(net, net, th, batch, EFF, lam=1.0)[2]
    batch["rew"].zero_()
    unpaid = rl_loss(net, net, th, batch, EFF, lam=1.0)[2]
    assert torch.isclose(confirmed[0, 2] - unpaid[0, 2], torch.tensor(5 * .995), atol=1e-4)


def test_tape_reward_recipe_tracks_live_teacher_source_independently_of_return_discount(tmp_path):
    from scripts.one import play_args, rl_reward
    args = ["--run", "run", "--ckpt", "one.pt"]
    teacher = tmp_path / "teacher.pt"
    native = rl_reward(play_args(args))
    taught = rl_reward(play_args(args + ["--read", str(teacher)]))
    assert native != taught
    assert native == rl_reward(play_args(args + ["--read", str(teacher), "--rl-w", "0", "--rl-gamma", ".8"]))
    assert native != rl_reward(play_args(args + ["--reader", ""]))
    assert native != rl_reward(play_args(args + ["--rl-pain", ".1"]))
    teacher.write_bytes(b"new teacher publication")
    assert taught == rl_reward(play_args(args + ["--read", str(teacher)]))
    Tape(tmp_path / "tape", 1, 2, 8, True, reward=taught)
    assert Tape(tmp_path / "tape").reward == taught
    vault = Vault(1, longest=4)
    assert vault.offer(1, {"h": np.arange(12), "reward": taught, "gamma": .8}, peak=5)
    assert vault.lives[0][1]["reward"] == taught and vault.lives[0][1]["gamma"] == .8
