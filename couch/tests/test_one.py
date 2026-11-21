import numpy as np
import torch

from couch.agent.one import EFF, NA, NB, SCREEN_FIELDS, Net, Reach, Tape, TwoHot, parts, reach_path, vtrace


def test_continuation_history_cannot_alias_an_overwritten_or_replaced_recording(tmp_path):
    from scripts.one_prefer import ReplayOverwritten, read_states

    tp = Tape(str(tmp_path), 1, 2, EFF * 2, create=True)
    tp.head[:] = tp.c + 4
    t = tp.t - tp.c + 1 + EFF
    row = np.array([[0, t, 0]])
    tp.h[t % tp.c, 0] = [10, 20]
    assert read_states([tp], row, "cpu")[0].tolist() == [[10, 20]]
    tp.head[:] += 1
    with np.testing.assert_raises_regex(ReplayOverwritten, "overwritten"):
        read_states([tp], row, "cpu")
    row[0, 1] += 1
    tp.meta["trunk_changed_at"] = int(row[0, 1])
    tp.write_meta()
    with np.testing.assert_raises_regex(ValueError, "encoder changed"):
        read_states([tp], row, "cpu")
    Tape(str(tmp_path), 1, 2, tp.c, create=True).head[:] = t + 2
    with np.testing.assert_raises_regex(ValueError, "recording identity"):
        read_states([tp], row, "cpu")


def test_continuation_rebuild_requires_matching_eyes_real_inputs_and_burn_in(tmp_path):
    from couch.agent.one import EYES, weights_hash
    from scripts.one_prefer import read_states

    net = torch.nn.Module()
    net.enc = torch.nn.Linear(2, 2)
    net.ctx = 8
    tp = Tape(str(tmp_path), 1, 2, 32, create=True, meta={"eyes": "different", "trunk": "older", "brain": True})
    tp.head[:] = 20
    rows = np.array([[0, 10, 0]])
    with np.testing.assert_raises_regex(ValueError, "different eyes"):
        read_states([tp], rows, "cpu", net)
    tp.meta["eyes"] = weights_hash(net.state_dict(), EYES)[:12]
    tp.write_meta()
    with np.testing.assert_raises_regex(ValueError, "insufficient settled history"):
        read_states([tp], rows, "cpu", net)
    tp.sc = np.asarray(tp.sc)
    with np.testing.assert_raises_regex(ValueError, "missing recorded inputs"):
        read_states([tp], rows, "cpu", net)


def test_independent_awards_at_the_same_count_survive_resume(tmp_path):
    from couch.agent.one import Vault

    vault = Vault(k=1, directory=tmp_path / "awards")
    life = dict(h=np.zeros((3, 1), np.float16), pad=np.zeros((3, NB + 1), np.uint8), objective_count=2)
    for body in (0, 1):
        assert vault.offer(150., life | {"event": ("tape", body, 3)})
    path = tmp_path / "vault.pt"
    vault.save(path)
    resumed = Vault(k=1, directory=tmp_path / "continued")
    assert list(resumed.restore(path)) == [] and len(resumed) == 2
    assert not resumed.offer(150., life | {"event": ("tape", 0, 3)})


def test_vtrace_on_policy_equals_lambda_return_and_stops_at_terminal():
    r = torch.tensor([[1.0, 0.0, 2.0, 0.0]])
    v = torch.tensor([[0.5, 0.4, 0.3, 0.2, 9.0]])
    disc = torch.tensor([[0.9, 0.9, 0.0, 0.9]])
    vs, _ = vtrace(v, r, disc, torch.ones_like(r), lam=1.0)
    g2 = 2.0
    g1 = 0.0 + 0.9 * g2
    g0 = 1.0 + 0.9 * g1
    g3 = 0.0 + 0.9 * 9.0
    assert torch.allclose(vs, torch.tensor([[g0, g1, g2, g3]]))


def test_pay_at_a_row_credits_the_pad_before_it(tmp_path):
    n, d, T = 1, 384, 6
    tp = Tape(str(tmp_path / "t"), n, d, 64, create=True, meta={"screen_fields": SCREEN_FIELDS})
    for t in range(EFF + T + 1):
        tp.open(t)
        tp.fill(t, np.zeros((n, d), np.float16), np.array([[12] + [0] * NB], np.uint8), np.full((n, NA + 1), 0.5, np.float16), np.ones(n, bool), np.ones(n, bool),
                np.zeros(n, np.int32), np.ones(n, bool), np.zeros((n, 2), np.float16))
    hit = EFF + 3
    tp.pay(hit, 0, 1.0, objective=2, progress=1)
    rows = np.arange(EFF + T + 1)
    outcome = tp.outcomes(rows, 0)
    assert (outcome[:hit] == 1).all() and np.isnan(outcome[hit:]).all()
    bt = {k: torch.as_tensor(np.asarray(getattr(tp, k))[rows][None, :, 0]) for k in ("h", "pad", "mu", "rew", "lid", "fresh", "lit", "cut", "ok", "rs")}
    q = parts(Net("S"), TwoHot(), bt, EFF, 0.99)
    assert q["r"][0].nonzero().flatten().tolist() == [hit - EFF - 1]


def test_end_cuts_the_death_row_and_drops_the_rest_of_that_life(tmp_path):
    tp = Tape(str(tmp_path / "t"), 1, 8, 64, create=True)
    for t in range(10):
        tp.open(t)
        tp.fill(t, np.zeros((1, 8), np.float16), np.zeros((1, 1 + NB), np.uint8), np.zeros((1, NA + 1), np.float16), np.ones(1, bool), np.ones(1, bool),
                np.full(1, 0 if t < 9 else 1, np.int32), np.ones(1, bool), np.zeros((1, 2), np.float16))
    tp.end(4, 9, 0)
    assert np.asarray(tp.cut)[:, 0].nonzero()[0].tolist() == [4]
    assert np.asarray(tp.ok)[:10, 0].tolist() == [True] * 5 + [False] * 4 + [True]
    outcome = tp.outcomes(np.arange(10), 0)
    assert (outcome[:4] == 0).all() and np.isnan(outcome[4:]).all()


def test_reach_pays_only_new_ground_and_refit_keeps_the_best():
    torch.manual_seed(0)
    net = Net("S").eval()
    H = torch.randn(40, net.d)
    path = torch.cat([H[:20], H[:20].flip(0)])
    rc = Reach(1, torch.device("cpu"))
    gains = [float(rc.step(net, path[t:t + 1], np.ones(1, bool))[0]) for t in range(len(path))]
    d = reach_path(net.reach(path).detach())
    assert abs(sum(gains) - float(d.max())) < 1e-4
    assert abs(float(rc.best[0]) - float(d.max())) < 1e-4
    best = float(rc.best[0])
    rc.refit(net)
    assert abs(float(rc.best[0]) - best) < 1e-4


def test_reach_pairs_skip_dark_frames_but_not_life_changes():
    from couch.agent.one import next_lit
    lit = torch.tensor([[1, 0, 0, 1, 1, 0, 1]], dtype=torch.bool)
    lid = torch.tensor([[0, 0, 0, 0, 1, 1, 1]])
    nxt, near = next_lit(lit, lid)
    assert near[0].tolist() == [True, False, False, False, True, False, False]
    assert nxt[0, 0] == 3 and nxt[0, 4] == 6


def test_switch_choice_matches_its_recorded_probabilities_and_starts_at_a_quarter():
    from couch.agent.one import logp, logp_probs, probs, sample
    torch.manual_seed(1)
    net = Net("S").eval()
    h, e = torch.randn(4000, net.d), torch.zeros(4000, EFF * NB)
    with torch.no_grad():
        lg = net.act(h, e)
        pad, sw = sample(lg)
        assert abs(float(sw.float().mean()) - 0.25) < 0.03
        assert torch.allclose(logp(lg, pad, sw), logp_probs(probs(lg), pad, sw), atol=1e-4)
        assert torch.allclose(logp(lg[:1], pad[:1], torch.tensor([False])), torch.log(torch.tensor([0.75])), atol=1e-3)


def test_repeated_pad_sums_the_two_physical_choices_for_both_policies():
    from couch.agent.one import STICK, logp, logp_probs, probs
    pad = torch.tensor([[2, 0, 1, 0, 0, 1, 0, 0]])
    draw, hold = torch.tensor([True]), torch.tensor([False])
    lg = torch.linspace(-1.0, 1.0, NA + 1)[None].requires_grad_()
    pp = probs(lg)
    joint = torch.stack([logp(lg, pad, hold), logp(lg, pad, draw)])
    expected = joint.exp().sum(0)
    for flag in (draw, hold):
        assert torch.allclose(logp(lg, pad, flag, repeat=draw).exp(), expected)
        assert torch.allclose(logp_probs(pp, pad, flag, repeat=draw).exp(), expected)
    g, = torch.autograd.grad(logp(lg, pad, hold, repeat=draw).sum(), lg, retain_graph=True)
    ref, = torch.autograd.grad(expected.log().sum(), lg)
    assert torch.allclose(g, ref, atol=1e-7)
    assert g[0, :STICK].abs().sum() > 0
    assert torch.allclose(logp(lg, pad, draw, repeat=hold), joint[1])


def test_executed_credit_needs_a_known_previous_pad_and_a_free_switch():
    T = 8
    L = EFF + T + 1
    bt = dict(h=torch.zeros(1, L, 384), pad=torch.zeros(1, L, 1 + NB, dtype=torch.uint8), lid=torch.zeros(1, L, dtype=torch.long),
              fresh=torch.zeros(1, L, dtype=torch.bool), cut=torch.zeros(1, L, dtype=torch.bool), ok=torch.ones(1, L, dtype=torch.bool),
              mu=torch.full((1, L, NA + 1), .25), rew=torch.zeros(1, L), lit=torch.ones(1, L, dtype=torch.bool))
    bt["pad"][:, EFF + 1:, 1] = 1
    bt["ok"][:, EFF + 1] = False
    bt["cut"][:, EFF + 2] = True
    bt["lid"][:, EFF + 4:] = 1
    bt["mu"][:, EFF + 5, NA] = 0
    bt["mu"][:, EFF + 6, NA] = 1
    net, th = Net("S"), TwoHot()
    q = parts(net, th, bt, EFF, .99, executed_credit=True)
    assert q["repeat"].tolist() == [[True, False, False, False, False, False, False, True]]
    old = parts(net, th, bt, EFF, .99)["lp"]
    assert (q["lp"][q["repeat"]] > old[q["repeat"]]).all()
    assert torch.equal(q["lp"][~q["repeat"]], old[~q["repeat"]])

    net.cfg["onpolicy"] = True
    bt["since"] = torch.ones(1, L)
    bt["mu"][:, EFF, NA] = .005
    committed = parts(net, th, bt, EFF, .99)
    assert committed["lp"][0, 0] == 0
    clock, = torch.autograd.grad(committed["lp_net"][0, 0], net.hold_b)
    assert clock[0] < 0
    from couch.agent.one import pack_proposal, rl_loss
    bt["sug"] = pack_proposal(torch.tensor([13] + [0] * NB)).expand(1, L)
    bt["wmix"] = torch.zeros(1, L)
    bt["wbab"] = torch.zeros(1, L)
    bt["wmix"][0, EFF + 1] = 1.
    bt["fresh"][0, EFF + 1] = bt["ok"][0, EFF + 1] = True
    loss, _, _, valid, _ = rl_loss(net, th, bt, EFF)
    assert not valid[0, 1] and loss.isfinite()
    grad, = torch.autograd.grad(loss, net.fast_b)
    assert grad.isfinite().all()


def test_reach_restarts_after_a_dark_run_and_rare_places_pay_more():
    torch.manual_seed(0)
    net = Net("S").eval()
    H = torch.randn(30, net.d)
    rc = Reach(1, torch.device("cpu"), gap=3)
    lit = [True] * 10 + [False] * 3 + [True] * 17
    for t in range(30):
        rc.step(net, H[t:t + 1], np.array([lit[t]]))
    seg = reach_path(net.reach(H[13:]).detach())
    assert abs(float(rc.best[0]) - float(seg.max())) < 1e-4
    rr = Reach(1, torch.device("cpu"), rare=5000)
    rr.remember(net.reach(H[:1].repeat(2000, 1) + 0.01 * torch.randn(2000, net.d)).detach())
    assert float(rr.rarity(net.reach(H[:1]).detach())[0]) < float(rr.rarity(net.reach(H[5:6]).detach())[0])


def test_new_places_pay_once_and_not_on_the_way_back():
    torch.manual_seed(0)
    net = Net("S").eval()
    H = torch.randn(20, net.d) * 3
    rc = Reach(1, torch.device("cpu"), tau=1e-3, smooth=1)
    gains = [float(rc.step(net, H[t:t + 1], np.ones(1, bool), [t])[0]) for t in range(20)]
    back = [float(rc.step(net, -H[t:t + 1], np.ones(1, bool), [t])[0]) for t in range(19, -1, -1)]
    assert sum(gains) == 19 and sum(back) == 0


def test_rarity_stays_finite_when_the_screen_freezes():
    torch.manual_seed(0)
    net = Net("S").eval()
    rr = Reach(1, torch.device("cpu"), rare=5000, sub=1.0)
    still = net.reach(torch.randn(1, net.d)).detach()
    rr.remember(net.reach(torch.randn(1200, net.d)).detach())
    for _ in range(300):
        rr.remember(still.repeat(8, 1))
    assert rr.med > 0 and torch.isfinite(rr.rarity(still)).all() and torch.isfinite(rr.rarity(net.reach(torch.randn(4, net.d)).detach())).all()


def test_delayed_counter_credit_keeps_play_between_award_and_confirmation(tmp_path):
    from couch.agent.hud import Ledger
    from couch.agent.one import returns
    from scripts.one import Keep, record_pay

    tape = Tape(str(tmp_path / "t"), 1, 1, 64, create=True)
    keep = Keep(tmp_path, 1, 32)
    hud = Ledger(1, star_hold=2, star_sure=12)
    received = np.ones(1, bool)
    pad = np.zeros((1, NB + 1), np.uint8)
    first = np.zeros(1, bool)
    amounts, receipts, readiness = [], [], []
    for t in range(26):
        tape.open(t)
        first[0] = t == 12
        lid = np.array([int(t >= 12)], np.int32)
        total = int(t >= 3) + int(t >= 7)
        dark = 10 <= t < 12
        for i, row, kind, amount in hud.step(t, [0], [total], [False], [dark]):
            assert kind == "star"
            amounts.append((row, amount))
            receipts.append(record_pay(tape, keep, row, i, 50.0, objective=True))
        if t == 9:
            pad[0, 1] = 1
        elif t == 10:
            pad[0, 1] = 0
        keep.add(t, np.zeros_like(keep.tok[0]), pad, np.zeros_like(keep.sc[0]), first, ~np.array([dark]), lid)
        tape.fill(t, np.zeros((1, 1)), pad, np.zeros((1, NA + 1)), received, ~np.array([dark]), lid, received,
                  np.zeros((1, 2)), settled=hud.settled(t, 0))
        readiness.append(tape.ready(0))
    assert amounts == [(3, 1), (7, 1)]
    assert receipts == [{"clip_queued": True, "taped": True, "source_life": 0}] * 2
    assert readiness[18] == 3 and readiness[-1] > 12
    assert tape.ok[:tape.t, 0].all() and not tape.cut[:tape.t, 0].any()
    assert tape.pad[9, 0, 1] and tape.lid[9, 0] == 0
    assert tape.lid[12, 0] == 1 and tape.rew[12:tape.t, 0].sum() == 0
    r = returns(tape.rew[:tape.t, 0], tape.cut[:tape.t, 0], tape.lid[:tape.t, 0], 1.0, tape.ok[:tape.t, 0])
    assert r[2] == 100 and r[6] == 50 and r[7] == 0
    keep.close()
    for award in (3, 7):
        with np.load(next(keep.dir.glob(f"*_award{award}.npz"))) as clip:
            assert int(clip["end"]) == 12
            assert clip["star"] and clip["rew"][award - int(clip["start"])] == 50
    reopened = Tape(str(tmp_path / "t"))
    assert reopened.ready(0) == readiness[-1]
    np.save(tmp_path / "t" / "head.npy", np.array([tape.t], np.int64))
    assert Tape(str(tmp_path / "t")).ready(5) == tape.t - 5


def test_objective_rebound_needs_a_new_session_record():
    from couch.agent.hud import Ledger

    hud = Ledger(1, star_hold=2, star_sure=4)
    awards = []
    for t, count in enumerate(np.repeat([1, 0, 1, 2, 0, 1], 6)):
        if t in (0, 24):
            hud.reset([True])
        awards.extend(hud.step(t, [0], [count], [False], [False], with_levels=True))
        if t == 11:
            assert hud.star_ref[0] == 0
        if t == 15:
            assert hud.settled(t, 0) == [14]
    assert awards == [(0, 18, "star", 2), (0, 30, "star", 1)]


def test_legacy_rebound_preserves_raw_evidence_and_independent_progress(tmp_path):
    from couch.agent.one import OBJECTIVE_SC, SCREEN_FIELDS

    prices = dict(coin=.1, star=50., pain=0., death=0.)
    tape = Tape(str(tmp_path), 1, 1, 501, create=True, meta=dict(brain=True, reward=prices, screen_fields=SCREEN_FIELDS))
    tape.head[:] = 500
    tape.first[0] = True
    tape.sc[:, 0, OBJECTIVE_SC] = .25
    tape.sc[310:330, 0, OBJECTIVE_SC] = 0.
    tape.sc[405:, 0, OBJECTIVE_SC] = .5
    rows = np.array([325, 400])
    tape.won[rows, 0], tape.rew[rows, 0], tape.screen[325, 0, 4] = [1, 2], [50.2, 50.], 2
    assert tape.use_reward(prices, events=True)
    assert tape.awards(rows, 0, 50.).tolist() == [False, True]
    assert tape.read("won", rows, 0).tolist() == [0, 2] and tape.won[325, 0] == 1
    np.testing.assert_allclose(tape.read("rew", rows, 0), [.2, 50.])


def test_move_forecast_target_is_pay_to_the_next_decision_plus_the_value_there():
    import torch
    from types import SimpleNamespace
    from couch.agent.memory import ACTIONS, CELLS
    from couch.agent.one import NB, q_loss

    B, N, d, g = 1, 7, 4, .9
    q = torch.nn.Linear(d + 3, ACTIONS)
    torch.nn.init.zeros_(q.weight)
    torch.nn.init.zeros_(q.bias)
    z = lambda *shape, dtype=torch.float32: torch.zeros(B, N, *shape, dtype=dtype)
    bt = dict(h=z(d), pad=z(1 + NB, dtype=torch.uint8), deep=z(), rec=z(), fresh=z(dtype=torch.bool), ok=torch.ones(B, N, dtype=torch.bool), cut=z(dtype=torch.bool),
              lid=z(dtype=torch.int32), lit=torch.ones(B, N, dtype=torch.bool), rew=z())
    bt["pad"][..., 0] = int(CELLS[3])
    bt["fresh"][0, [0, 3, 5]] = True
    bt["rew"][0, 2], bt["rew"][0, 4] = 1., 2.
    bt["cut"][0, 6] = True
    ahead = torch.tensor([[0., 0., 0., 10., 0., 20., 0.]])
    loss, st = q_loss(SimpleNamespace(q=q), bt, 0, g, ahead)
    want = [g * 1. + g ** 3 * 10., 2. + g ** 2 * 20., 0.]
    assert st["q_rows"] == 3 and abs(st["q_target"] - sum(want) / 3) < 1e-5 and abs(st["q_hold"] - (3 + 2 + 1) / 3) < 1e-6
    loss.backward()
    assert q.bias.grad[3] != 0 and q.bias.grad[4] == 0
    bt["e"] = torch.arange(N, dtype=torch.float16)[None, :, None].repeat(B, 1, d)
    bt["e"][0, 4] = bt["e"][0, 3]
    assert abs(q_loss(SimpleNamespace(q=q), bt, 0, g, ahead, still=.5)[1]["q_target"] - (sum(want) - .5) / 3) < 1e-5
    bt["lit"][0, 4] = False
    assert abs(q_loss(SimpleNamespace(q=q), bt, 0, g, ahead, still=.5)[1]["q_target"] - sum(want) / 3) < 1e-5
    bt["pad"][0, 3:5, 0] = 13
    _, st = q_loss(SimpleNamespace(q=q), bt, 0, g, ahead)
    assert st["q_rows"] == 2 and abs(st["q_target"] - (want[0] + want[2]) / 2) < 1e-5
    bt["pad"][0, 3:5, 0] = int(CELLS[3])
    bt["ok"][0, 1] = False
    bt["lid"][0, 6] = 1
    bt["rew"][0, 6] = 50.
    _, st = q_loss(SimpleNamespace(q=q), bt, 0, g, ahead)
    assert st["q_rows"] == 1 and abs(st["q_target"] - want[1]) < 1e-5
    assert q_loss(SimpleNamespace(q=q), bt, 0, 0., ahead)[1]["q_target"] == 2.


def test_a_life_is_charged_for_buttons_and_for_pictures_that_did_not_change():
    from couch.agent.one import spent

    pad = np.zeros((5, 1 + NB), np.uint8)
    pad[1, 1], pad[1, 3], pad[2, 2], pad[3, 4] = 1, 1, 255, 1
    e = np.arange(5, dtype=np.float16)[:, None].repeat(3, 1)
    e[3] = e[2]
    e[4] = e[2]
    life = dict(pad=pad, e=e, lit=np.array([True, True, True, True, False]))
    np.testing.assert_allclose(spent(life, .1, 1.), [0., 0., .2, 1., .1])


def test_bootstrap_credits_the_button_and_its_next_picture_when_tape_wraps(tmp_path):
    from couch.agent.one import bootstrap_panel

    tape = Tape(str(tmp_path), 2, 1, 10, create=True)
    for t in range(17):
        row = t % tape.c
        tape.h[row, :, 0] = t
        tape.pad[row] = 0
        tape.pad[row, 0, 1] = t % 2
        tape.pad[row, 1, 1] = 255
        tape.e[row, :, 0] = t // 3
        tape.lit[row] = tape.ok[row] = True
        tape.head[:] = t + 1
        if t in (6, 16):
            h, _, y = bootstrap_panel([tape], 0., 0, .25, 1.)
            ticks = h[:, 0].astype(int).reshape(2, -1)
            repeat = (ticks + 1) // 3 == ticks // 3
            expected = -repeat.astype(float)
            expected[0] -= .25 * (ticks[0] % 2)
            np.testing.assert_array_equal(y.reshape(2, -1), expected)


def test_new_event_prices_keep_recorded_depth_pay(tmp_path):
    from couch.agent.one import SCREEN_FIELDS

    old = dict(coin=.1, star=50., pain=.2, death=1., reach=0., deep=.1)
    tape = Tape(str(tmp_path), 1, 1, 64, create=True, meta=dict(reward=old, screen_fields=SCREEN_FIELDS))
    tape.head[:] = 40
    for t in range(40):
        tape.open(t)
    tape.pay(3, 0, .2, progress=2)
    tape.pay(3, 0, .3)
    tape.pay(5, 0, -.4, lost=2)
    tape.pay(7, 0, -1.)
    tape.end(7, 9, 0)
    tape.pay(11, 0, .7)
    rows = np.array([3, 5, 7, 11, 12])
    assert tape.use_reward(old) and tape.native_prices is None
    assert tape.use_reward(old | dict(coin=1.))
    np.testing.assert_allclose(tape.read("rew", rows, 0), [2.3, -.4, -1., .7, 0.], atol=1e-6)
    assert tape.use_reward(old | dict(coin=1., pain=.5, death=3.))
    np.testing.assert_allclose(tape.read("rew", rows, 0), [2.3, -1., -3., .7, 0.], atol=1e-6)
    assert not tape.use_reward(old | dict(coin=1., deep=.2))
    assert not Tape(str(tmp_path / "r"), 1, 1, 8, create=True, meta=dict(reward=old | dict(reach=.5), screen_fields=SCREEN_FIELDS)).use_reward(old | dict(coin=1.))


def test_first_pass_covers_each_settled_transition_once_and_resumes(tmp_path):
    from couch.agent.one import first_windows

    tape = Tape(str(tmp_path), 2, 1, 40, create=True)
    tape.h[:, :, 0] = np.arange(40)[:, None]
    tape.head[:] = [33, 33, 27]
    tape.first[0] = True
    cursor, rng = {}, np.random.default_rng(1)
    while batch := first_windows([tape], cursor, rng, 2, 11, 16, 400, True):
        rows, burn, left, updates = batch
        for i, (key, body, start, end) in enumerate(updates):
            assert cursor[key][body] == start
            np.testing.assert_array_equal(rows["h"][i, burn:-1, 0], np.arange(start, end))
            if start == 0:
                assert left == EFF and not rows["lit"][i, :left].any()
            cursor[key][body] = end
    np.testing.assert_array_equal(cursor[tape.key], [32, 26])
    tape.head[:] = [35, 35, 27]
    assert first_windows([tape], cursor, rng, 2, 11, 16, 400, True)[-1] == [(tape.key, 0, 32, 34)]


def test_a_count_read_before_the_session_settled_is_not_a_gain_later():
    from couch.agent.hud import Ledger

    hud = Ledger(1, star_hold=2, star_sure=8)
    hud.reset([True])
    awards = []
    for t, count in enumerate(np.r_[np.repeat(1, 5), np.repeat(0, 20), np.repeat(1, 20), np.repeat(2, 20)]):
        awards.extend(hud.step(t, [0], [count], [False], [False], with_levels=True))
    assert awards == [(0, 45, "star", 2)]


def test_unconfirmed_counter_only_holds_its_own_replay_until_wrap(tmp_path):
    from couch.agent.hud import Ledger
    from couch.agent.one import tape_windows

    hud = Ledger(2, star_hold=2, star_sure=300)
    tape = Tape(str(tmp_path), 2, 1, 64, create=True)
    for t in range(50):
        tape.open(t)
        hud.step(t, [0, 0], [int(t >= 4), 0], [True, True], [False, False])
        tape.fill(t, [[0], [1]], np.zeros((2, NB + 1)), np.zeros((2, NA + 1)), [True, True], [True, True],
                  [0, 0], [True, True], [[0, 0], [0, 0]], settled=hud.settled(t, t - tape.c + 1))
    assert np.array_equal(tape.ready(0), [4, 48])
    batch = tape_windows([tape], np.random.default_rng(41), 32, 8, lag=0)
    assert (batch["h"] == 1).all()
    assert hud.settled(69, 6) == [68, 68]


def test_incomplete_clip_is_never_published(tmp_path, monkeypatch):
    import pytest
    from scripts.one import Keep, record_pay

    def fail(file, **data):
        file.write(b"partial")
        raise OSError("out of space")

    monkeypatch.setattr(np, "savez", fail)
    keep = Keep(tmp_path, 1, 1)
    keep.t = 60
    assert keep.save(0, 99, 0, 10) is None and keep.record == 0
    keep.add(0, keep.tok[0], keep.pad[0], keep.sc[0], [True], [True], [2])
    assert record_pay(None, keep, 0, 0, 50, objective=True) == {"clip_queued": True, "taped": None, "source_life": 2}
    with pytest.raises(OSError, match="out of space"):
        keep.close()
    assert not list(keep.dir.glob("*.npz"))


def test_counter_and_death_sources_stay_unsettled_across_darkness():
    from couch.agent.climb import Sense
    from couch.agent.hud import Ledger

    hud, death = Ledger(1, star_hold=3, star_sure=6), Sense(1, 0.1)
    events, awards = [], []
    for t in range(85):
        dark = 10 <= t < 22
        events.extend(death.step(t, [dark], [4 if t < 10 else 3], np.ones((1, 2)), [t == 0]))
        awards.extend(hud.step(t, [0], [int(t >= 7)], [False], [dark]))
        if 7 <= t < 27:
            assert hud.settled(t, 0)[0] <= 7 or bool(awards)
        if 10 <= t < 82:
            assert death.sure(0, t) == 10 and death.sure(0, t, oldest=11) == t + 1
    assert awards == [(0, 7, "star", 1)]
    assert [(e["kind"], e["a"]) for e in events] == [("death", 10)]
    assert death.sure(0, 84) == 85


def all_pads():
    from couch.agent.one import STICK
    grid = torch.cartesian_prod(torch.arange(STICK), *[torch.arange(2)] * NB)
    return grid.to(torch.uint8)


def test_mixture_of_net_babble_and_memory_is_a_distribution_that_favours_the_suggestion():
    from couch.agent.memory import ACTIONS, WILD, pads_of
    from couch.agent.one import mix_logp, pad_logp, policy
    torch.manual_seed(0)
    pads = all_pads()
    lg = torch.randn(NA + 1)
    p, b, _ = policy(lg)
    lp = pad_logp(p.expand(len(pads), -1), b.expand(len(pads), -1), pads)
    assert abs(float(lp.logsumexp(0))) < 1e-4
    for sug in (0, 7, 13, ACTIONS - 1):
        for wm, wb in ((0.475, 0.05), (0.0, 0.05), (0.0, 0.0)):
            n = len(pads)
            mix = (torch.full((n,), sug), torch.full((n,), wm), torch.full((n,), wb))
            m = mix_logp(lp, pads, mix)
            assert abs(float(m.logsumexp(0))) < 1e-4
            target = torch.as_tensor(pads_of(np.array([sug]), NB)[0])
            hit = (pads == target).all(-1)
            assert float(m[hit].exp()) >= wm * (1 - WILD) - 1e-6
            if wm == wb == 0:
                assert torch.allclose(m, lp)


def test_full_pad_probabilities_match_actor_draws_and_marginalize_unobserved_buttons(tmp_path):
    from couch.agent.memory import ACTIONS, WILD, pads_of
    from couch.agent.one import BABBLE_CELLS, BABBLE_PRESS, STICK, mix_logp, pack_proposal, pad_logp, policy, unpack_proposal

    pads = all_pads()
    codes = pack_proposal(pads)
    assert codes.unique().numel() == STICK * 2 ** NB and torch.equal(unpack_proposal(codes), pads)
    proposal = torch.tensor([13, 1, 1, 1, 0, 0, 0, 0, 0, 1], dtype=torch.uint8)
    tag = pack_proposal(proposal)
    lp_params = policy(torch.linspace(-1., 1., NA + 1))[:2]
    def likelihood(a, code, wm, wb):
        lp = pad_logp(*[x.expand(len(a), -1) for x in lp_params], a)
        return mix_logp(lp, a, (torch.full_like(lp, int(code), dtype=torch.long), lp.new_tensor(wm), lp.new_tensor(wb))).exp()

    base = likelihood(pads, -1, 0., 0.)
    pressed = pads[:, 1:].bool()
    babble = torch.where(pressed, torch.tensor(BABBLE_PRESS), 1 - torch.tensor(BABBLE_PRESS)).prod(-1)
    babble *= torch.isin(pads[:, 0].long(), torch.tensor(BABBLE_CELLS)) / len(BABBLE_CELLS)
    for code in (tag, ACTIONS - 1):
        if code == tag:
            component = (pads == proposal).all(-1).float()
        else:
            memory = torch.as_tensor(pads_of(np.arange(ACTIONS), NB))
            component = ((pads[:, None] == memory).all(-1).sum(-1) * (WILD / ACTIONS)
                         + (pads == memory[code]).all(-1) * (1 - WILD))
        for wm, wb in ((1., 0.), (.45, .1)):
            prob = likelihood(pads, code, wm, wb)
            expected = (1 - wm - wb) * base + wb * babble + wm * component
            torch.testing.assert_close(prob, expected, atol=2e-7, rtol=1e-5)
            torch.testing.assert_close(prob.sum(), torch.tensor(1.))
            partial = proposal.clone()
            partial[[1, 2, NB]] = 255
            compatible = ((pads == partial) | (partial == 255)).all(-1)
            torch.testing.assert_close(likelihood(partial[None], code, wm, wb)[0], expected[compatible].sum())
            by_stick = expected.reshape(STICK, -1).sum(-1)
            torch.testing.assert_close(likelihood(torch.arange(STICK)[:, None], code, wm, wb), by_stick)

    rng = np.random.default_rng(3782)
    n = 60000
    u = rng.random(n)
    chosen = torch.from_numpy(rng.choice(len(pads), size=n, p=(base.double() / base.double().sum()).numpy()))
    draw = pads[chosen].clone()
    count = int((u < .1).sum())
    draw[u < .1, 0] = torch.as_tensor(rng.choice(BABBLE_CELLS, count), dtype=draw.dtype)
    draw[u < .1, 1:] = torch.as_tensor(rng.random((count, NB)) < BABBLE_PRESS, dtype=draw.dtype)
    draw[(u >= .1) & (u < .55)] = unpack_proposal(tag)
    expected = likelihood(pads, tag, .45, .1)
    assert abs((draw == proposal).all(-1).float().mean() - expected[(pads == proposal).all(-1)][0]) < .007
    torch.testing.assert_close(draw[:, 1:].float().mean(0), (expected[:, None] * pressed).sum(0), atol=.008, rtol=0)
    net_lp = torch.tensor([-70.], requires_grad=True)
    impossible = mix_logp(net_lp, pads[:1], (tag, torch.tensor(1.), torch.tensor(0.)))
    assert impossible.isneginf().all()
    impossible.exp().sum().backward()
    assert net_lp.grad.item() == 0.

    tape = Tape(str(tmp_path), 1, 8, 3, create=True)
    tape.sug[0, 0] = int(tag)
    assert int(Tape(str(tmp_path)).sug[0, 0]) == tag
    np.save(tmp_path / "sug.npy", np.array([[ACTIONS - 1], [-1], [0]], np.int8))
    assert Tape(str(tmp_path)).sug[:, 0].tolist() == [ACTIONS - 1, -1, 0]


def test_importance_ratio_is_one_on_every_source_when_learner_equals_actor():
    from couch.agent.one import logp, logp_probs, probs, sample
    torch.manual_seed(1)
    net = Net("S")
    with torch.no_grad():
        net.hold_b.copy_(torch.tensor([-8.0] * 3 + [8.0] * 29))
    B, T = 4, 24
    h = torch.randn(B, T, net.d)
    since = torch.randint(1, 9, (B, T))
    ef = torch.zeros(B, T, EFF * NB)
    lg = net.act(h, ef, None, since)
    pad, sw = sample(lg)
    sug = torch.randint(-1, 18, (B, T))
    wm = torch.where(sug >= 0, 0.475, 0.0)
    wb = torch.full((B, T), 0.05)
    from couch.agent.memory import pads_of
    take = torch.rand(B, T) < 0.5
    mem_pad = torch.as_tensor(pads_of(sug.clamp(min=0).flatten().numpy(), NB)).view(B, T, -1)
    pad = torch.where((take & (sug >= 0))[..., None], mem_pad, pad)
    mix = (sug, wm, wb)
    lp = logp(lg, pad, sw, None, mix)
    lmu = logp_probs(probs(lg), pad, sw, None, mix)
    assert torch.allclose(lp, lmu, atol=1e-3)
    assert ((lp - logp_probs(probs(lg), pad, sw)).abs() > 1e-2).any()


def test_hold_bias_reproduces_the_four_tick_clock_and_ignores_unknown_holds():
    from couch.agent.one import policy
    net = Net("S")
    with torch.no_grad():
        net.hold_b.copy_(torch.tensor([-8.0] * 3 + [8.0] * 29))
        net.sw.weight.zero_()
        net.sw.bias.zero_()
    h = torch.randn(6, net.d)
    s = policy(net.act(h, torch.zeros(6, EFF * NB), None, torch.tensor([1, 2, 3, 4, 9, 0])))[2]
    assert (s[:3] < 0.011).all() and (s[3:5] > 0.989).all() and abs(float(s[5]) - 0.5) < 1e-3


def test_load_keeps_the_decision_rule_and_floor_of_the_checkpoint(tmp_path):
    from couch.agent import one
    net = Net("S")
    net.cfg.update(onpolicy=True, button_floor=0.002)
    torch.save({"cfg": net.cfg, "net": net.state_dict()}, tmp_path / "c.pt")
    try:
        loaded, _, _ = one.load_net(tmp_path / "c.pt", "cpu")
        assert loaded.cfg.get("onpolicy") is True and one.BUTTON_FLOOR[0] == 0.002
    finally:
        one.set_button_floor(0.01)
    torch.save({"cfg": {"size": "S", "ctx": 256}, "net": net.state_dict()}, tmp_path / "d.pt")
    loaded, _, _ = one.load_net(tmp_path / "d.pt", "cpu")
    assert not loaded.cfg.get("onpolicy") and one.BUTTON_FLOOR[0] == 0.01


def test_discovery_ignores_views_from_the_last_seconds_and_old_lives_and_waits_after_camera_presses():
    from couch.agent.one import Seen
    torch.manual_seed(2)
    seen = Seen(2, "cpu", ring=8, every=1, recent=3, quiet=2)
    a, b = torch.nn.functional.normalize(torch.randn(2, 256), dim=-1)
    place = torch.stack([a, a])
    lit = np.array([True, True])
    still = np.array([[12] + [0] * NB] * 2, np.uint8)
    cam = still.copy()
    cam[1, 4] = 1
    bank = np.zeros(2, np.float32)
    nov, quiet = seen.step(0, place, lit, still, bank)
    assert np.allclose(nov, 1.0) and quiet.all()
    for t in range(1, 3):
        nov, quiet = seen.step(t, place, lit, still, bank)
    assert np.allclose(nov, 1.0)
    nov, quiet = seen.step(4, place, lit, cam, bank)
    assert np.allclose(nov, 0.0, atol=1e-3) and quiet.tolist() == [True, False]
    seen.reset(0)
    nov, _ = seen.step(5, torch.stack([a, b]), lit, still, bank)
    assert abs(nov[0] - 1.0) < 1e-3 and abs(nov[1] - (1 - float(a @ b))) < 1e-2
    nov, _ = seen.step(6, place, lit, still, np.array([0.9, 0.0], np.float32))
    assert abs(nov[0] - 0.1) < 1e-3


def test_half_precision_memory_picks_and_nearest_match_full_precision():
    from couch.agent.memory import Memory
    torch.manual_seed(3)
    keys = torch.nn.functional.normalize(torch.randn(4000, 256), dim=-1)
    m = Memory("cpu", k=32)
    m.load({"keys": keys.half(), "act": torch.randint(0, 18, (4000,)), "ret": torch.rand(4000)})
    place = torch.nn.functional.normalize(keys[:16] + 0.05 * torch.randn(16, 256), dim=-1)
    near = m.nearest(place, np.arange(16))
    full = (place @ keys.T).max(-1).values.numpy()
    assert np.abs(near - full).max() < 5e-3 and m.keys.dtype == torch.float16
    assert (m.choose(place, np.ones(16, bool)) >= 0).all()
    base = torch.nn.functional.normalize(torch.randn(50, 256), dim=-1)
    dup = torch.nn.functional.normalize(base.repeat_interleave(80, 0) + 2e-4 * torch.randn(4000, 256), dim=-1).half()
    act, ret = torch.randint(0, 18, (4000,)), torch.rand(4000)
    m.load({"keys": dup, "act": act, "ret": ret})
    q = torch.nn.functional.normalize(base[:8] + 0.01 * torch.randn(8, 256), dim=-1)
    ref = Memory("cpu", k=32)
    ref.keys, ref.act, ref.ret = dup.float(), act, ret
    assert (m.choose(q, np.ones(8, bool)) == ref.choose(q, np.ones(8, bool))).all()


def test_memory_keeps_the_last_ticks_of_lives_that_ended_and_drops_only_open_ones(tmp_path):
    from couch.agent.memory import build
    n, T, horizon = 2, 40, 10
    tp = Tape(str(tmp_path / "t"), n, 8, 64, create=True, meta={"screen_fields": SCREEN_FIELDS})
    for t in range(T):
        tp.open(t)
        lid = np.array([0 if t < 35 else 1, 0], np.int32)
        tp.fill(t, np.zeros((n, 8), np.float16), np.array([[22] + [0] * NB] * n, np.uint8), np.full((n, NA + 1), 0.5, np.float16), np.ones(n, bool), np.ones(n, bool),
                lid, np.ones(n, bool), np.zeros((n, 2), np.float16), place=np.ones((n, 256), np.float16), course=np.full(n, 2, np.uint8))
    tp.pay(20, 0, 1.0)
    mem = build(None, [tp], {"discovery": "retrieval", "mean": None}, "cpu", horizon=horizon)
    assert len(mem["keys"]) == 35 + 30
