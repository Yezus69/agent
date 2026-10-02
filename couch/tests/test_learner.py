import copy

import numpy as np
import pytest
import torch

from couch.agent.policy import Policy
from couch.agent.ppo import PPO, future, logp, unroll

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(7)


def policy(goal=16):
    return Policy(BUTTONS, torch.zeros(48), torch.randn(48, 8), goal=goal, emb=16, hid=32).eval()


def inputs(net, T=7, B=3):
    tok = torch.randn(T, B, 15, 20, net.W.shape[1]).half()
    prev = torch.cat([torch.randint(25, (T, B, 1)), torch.randint(2, (T, B, len(BUTTONS)))], -1)
    goal = torch.randn(T, B, net.cfg["goal"])
    h = torch.randn(1, B, net.cfg["hid"])
    first = torch.rand(T, B) < 0.3
    return tok, prev, goal, h, first


def old_unroll(net, tok, prev, h, first, goal):
    out = []
    for t in range(len(tok)):
        h = h * (1 - first[t].float())[None, :, None]
        s, b, v, h = net(tok[t:t + 1], prev[t:t + 1], None if goal is None else goal[t:t + 1], h)
        out.append((s[0], b[0], v[0]))
    return [torch.stack(x) for x in zip(*out)]


def old_save(net, path):
    torch.save({"cfg": net.cfg, "net": {k: v for k, v in net.state_dict().items() if not k.startswith("ahead.")}}, path)


def test_upgrade_exact(tmp_path):
    parent = policy()
    path = tmp_path / "parent.pt"
    old_save(parent, path)
    upgraded = Policy.upgrade(path, goal=64, device="cpu")
    tok, prev, _, h, _ = inputs(parent)
    with torch.no_grad():
        before = parent(tok, prev, h=h)
        after = upgraded(tok, prev, torch.randn(*tok.shape[:2], 64), h)
    assert upgraded.cfg == {**parent.cfg, "goal": 64}
    assert torch.count_nonzero(upgraded.goal_in.weight) == 0
    for a, b in zip(before, after):
        assert (a - b).abs().max().item() == 0
    for k, v in parent.state_dict().items():
        if k != "goal_in.weight" and not k.startswith("ahead."):
            assert torch.equal(v, upgraded.state_dict()[k])


def test_checkpoint_load(tmp_path):
    net = policy(64)
    path = tmp_path / "policy.pt"
    with torch.no_grad():
        net.ahead.weight.fill_(3)
    net.save(path)
    loaded = Policy.load(path)
    for k, v in net.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])
    old = policy()
    old_save(old, path)
    loaded = Policy.load(path)
    assert loaded.cfg["goal"] == 16 and loaded.ahead.out_features == 3
    for k, v in old.state_dict().items():
        if not k.startswith("ahead."):
            assert torch.equal(v, loaded.state_dict()[k])
    c = torch.load(path, weights_only=False)
    del c["net"]["gru.weight_ih_l0"]
    torch.save(c, path)
    with pytest.raises(RuntimeError):
        Policy.load(path)


def test_aux_and_step_api():
    net = policy()
    tok, prev, goal, h, _ = inputs(net)
    out = net(tok, prev, goal, h)
    aux = net(tok, prev, goal, h, aux=True)
    assert len(out) == 4 and len(aux) == 5 and aux[-1].shape == (*tok.shape[:2], 3)
    for a, b in zip(out, aux):
        assert torch.equal(a, b)
    step = net.step(tok[0], prev[0], goal[0], h)
    single = net(tok[:1], prev[:1], goal[:1], h)
    assert len(step) == 4
    for a, b in zip(step[:3], single[:3]):
        assert torch.equal(a, b[0])
    assert torch.equal(step[3], single[3])


@pytest.mark.parametrize("resets", ["none", "random", "all"])
@pytest.mark.parametrize("goals", [False, True])
def test_unroll_equivalent(resets, goals):
    net = policy()
    tok, prev, goal, h, first = inputs(net)
    if resets != "random":
        first.fill_(resets == "all")
    goal = goal if goals else None
    calls = []
    with torch.no_grad():
        expected = old_unroll(net, tok, prev, h, first, goal)
        hook = net.eye.register_forward_hook(lambda *args: calls.append(1))
        actual = unroll(net, tok, prev, h, first, goal)
        hook.remove()
    assert len(calls) == 1
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=0)


def test_unroll_gradients_and_resets():
    net = policy()
    other = copy.deepcopy(net)
    tok, prev, goal, h, first = inputs(net)
    first[0] = True
    h.requires_grad_()
    expected = old_unroll(net, tok, prev, h, first, goal)
    actual = unroll(other, tok, prev, h, first, goal)
    sum(x.square().sum() for x in expected).backward()
    sum(x.square().sum() for x in actual).backward()
    assert torch.count_nonzero(h.grad) == 0
    for a, b in zip(net.parameters(), other.parameters()):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=1e-4, rtol=1e-4)


def test_future_windows():
    T, B = 170, 4
    event = torch.zeros(T, B, dtype=torch.bool)
    done = torch.zeros_like(event)
    event[14, 0], event[49, 0], event[149, 0], event[169, 1], event[40, 2], event[70, 3] = True, True, True, True, True, True
    done[35, 2], done[70, 3] = True, True
    target, valid = future(event, done)
    for t in range(T):
        for b in range(B):
            for j, horizon in enumerate((15, 50, 150)):
                hit, ended = False, False
                end = min(t + horizon, T)
                for k in range(t, end):
                    hit |= bool(event[k, b])
                    if done[k, b]:
                        ended = True
                        break
                assert bool(target[t, b, j]) == hit
                assert bool(valid[t, b, j]) == (hit or ended or t + horizon <= T)
    assert not target[0, 2].any()
    assert target[70, 3].all() and valid[70, 3].all()
    assert target[-1, 1].all() and valid[-1, 1].all()
    assert not valid[-1, 0].any()


def rollout(ppo, T=6, B=2, explicit_h=True, on=True, far=None):
    net = ppo.net
    tok, prev, goal, h, first = inputs(net, T, B)
    ppo.start(h, h + 1)
    rows = []
    with torch.no_grad():
        for t in range(T):
            before = h.clone()
            h = h * (~first[t])[None, :, None]
            s, b, v, h = net.step(tok[t], prev[t], goal[t], h)
            act = net.sample(s, b)
            r = torch.arange(B).float() + t
            done = torch.full((B,), t == T // 2, dtype=torch.bool)
            event = torch.full((B,), t == T - 1, dtype=torch.bool)
            ppo.add(tok[t], prev[t], act, logp(s, b, act), v, r, done, first[t], torch.full((B,), on), goal[t], event=event, h=before if explicit_h else None, far=None if far is None else torch.full((B,), far))
            rows.append((before, r, done, act))
    return rows


def test_ppo_defaults():
    ppo = PPO(policy())
    assert (ppo.gamma, ppo.lam, ppo.T, ppo.epochs, ppo.ent, ppo.clip, ppo.beta_on, ppo.beta_off, ppo.warm, ppo.aux_w, ppo.sil_w, ppo.H, ppo.prior_every) == (0.998, 0.97, 128, 3, 0.003, 0.2, 0.02, 1.0, 3, 0.1, 0.2, 600, 50)
    assert ppo.opt.param_groups[0]["lr"] == 1e-4
    assert all(not p.requires_grad for p in ppo.prior.parameters())


@pytest.mark.parametrize("explicit_h", [True, False])
def test_history_hidden_returns_and_copy(explicit_h):
    ppo = PPO(policy(), T=6, H=5)
    rows = rollout(ppo, explicit_h=explicit_h)
    ppo.keep(1, 5)
    seg = ppo.sil[0]
    assert len(ppo.history) == 5 and seg["tok"].dtype == torch.float16 and seg["tok"].device.type == "cpu"
    torch.testing.assert_close(seg["h"], torch.cat([row[0][:, 1] for row in rows[1:]]), atol=1e-4, rtol=0)
    expected = []
    for t in range(1, 6):
        total, discount = 0.0, 1.0
        for k in range(t, 6):
            total += discount * rows[k][1][1].item()
            if rows[k][2][1]:
                break
            discount *= ppo.gamma
        expected.append(total)
    torch.testing.assert_close(seg["ret"], torch.tensor(expected))
    saved = seg["tok"].clone()
    for row in ppo.history:
        row["tok"].zero_()
    assert torch.equal(saved, seg["tok"])
    assert ppo.history_bytes + ppo.sil_bytes < 3_000_000_000
    with pytest.raises(ValueError):
        ppo.keep(0, 6)


def test_history_survives_start_and_caps():
    ppo = PPO(policy(), T=3, H=5)
    rollout(ppo, T=3, explicit_h=False)
    rollout(ppo, T=3)
    ppo.keep(0, 5)
    assert len(ppo.sil[0]["r"]) == 5
    ppo.sil_cap = 2
    for i in range(4):
        ppo.keep(i % 2, 1)
    assert len(ppo.sil) == 2
    size = ppo._bytes(ppo.sil[-1])
    ppo.sil_limit = ppo.history_bytes + size
    ppo._trim()
    assert len(ppo.sil) == 1 and ppo.sil_bytes == size


def test_update_aux_sil_and_old_stats():
    ppo = PPO(policy(64), T=6, epochs=1, warm=0)
    rollout(ppo)
    ppo.keep(0, 6)
    before = ppo.net.ahead.weight.detach().clone()
    prior = copy.deepcopy(ppo.prior.state_dict())
    stats = ppo.update(torch.zeros(2))
    assert {"loss", "pg", "v", "kl_on", "kl_off", "on", "ret", "aux", "aux_n", "sil_n", "sil_adv", "sil_loss"} <= stats.keys()
    assert stats["sil_n"] == 1 and stats["sil_adv"] > 0 and stats["sil_loss"] > 0 and stats["aux_n"] > 0
    assert ppo.updates == 1 and not ppo.net.training
    assert not torch.equal(before, ppo.net.ahead.weight)
    assert ppo.opt.state[ppo.net.stick.weight]["step"] == 2
    for k, v in prior.items():
        assert torch.equal(v, ppo.prior.state_dict()[k])
    assert all(torch.isfinite(torch.tensor(x)) for x in stats.values())


def test_off_ticks_only_kl():
    ppo = PPO(policy(), T=6, epochs=1, warm=0, beta_off=0)
    rollout(ppo, on=False)
    before = copy.deepcopy(ppo.net.state_dict())
    stats = ppo.update(torch.zeros(2))
    assert stats["on"] == 0 and stats["aux_n"] == 0 and stats["sil_n"] == 0
    for k, v in before.items():
        assert torch.equal(v, ppo.net.state_dict()[k])


def test_off_ticks_prior_regularization():
    ppo = PPO(policy(), T=6, epochs=1, warm=0)
    rollout(ppo, on=False)
    with torch.no_grad():
        ppo.net.stick.bias[0] += 1
    before = ppo.net.stick.bias.detach().clone()
    stats = ppo.update(torch.zeros(2))
    assert stats["kl_off"] > 0 and stats["on"] == 0
    assert ppo.net.stick.bias[0] < before[0]


@pytest.mark.parametrize("far", [False, True])
def test_far_ticks_use_off_kl(far):
    ppo = PPO(policy(), T=6, epochs=1, warm=10, beta_on=0.0)
    rollout(ppo, far=far)
    with torch.no_grad():
        ppo.net.stick.bias[0] += 1
    before = ppo.net.stick.bias.detach().clone()
    stats = ppo.update(torch.zeros(2))
    assert stats["on"] == 12 and bool(ppo.net.stick.bias[0] < before[0]) == far


def test_sil_long_segment_start_and_on_mask(monkeypatch):
    ppo = PPO(policy(), T=140, epochs=1, sil_w=0.2)
    rollout(ppo, T=140, B=1)
    ppo.keep(0, 140)
    seg = ppo.sil[0]
    seg["on"].zero_()
    captured = []

    def capture(net, tok, prev, h, first, goal):
        captured.append((tok.clone(), h.clone(), goal.clone()))
        return unroll(net, tok, prev, h, first, goal)

    monkeypatch.setattr("couch.agent.ppo.unroll", capture)
    monkeypatch.setattr(torch, "randint", lambda high, size: torch.tensor(high - 1))
    before = copy.deepcopy(ppo.net.state_dict())
    stats = ppo._imitate()
    assert stats["sil_adv"] == 0 and stats["sil_loss"] == 0
    tok, h, goal = captured[0]
    assert tok.shape[:2] == (128, 8)
    for i in range(8):
        assert torch.equal(tok[:, i], seg["tok"][12:])
        assert torch.equal(goal[:, i], seg["goal"][12:])
        assert torch.equal(h[0, i], seg["h"][12])
    for k, v in before.items():
        assert torch.equal(v, ppo.net.state_dict()[k])


def test_add_legacy_goal_and_event_copy():
    ppo = PPO(policy(), T=1)
    tok, prev, goal, h, first = inputs(ppo.net, T=1, B=2)
    ppo.start(h, h)
    event = torch.tensor([True, False])
    ready = ppo.add(tok[0], prev[0], prev[0], torch.zeros(2), torch.zeros(2), [0, 0], [False, False], first[0], [True, True], goal[0], event=event, h=h)
    event.zero_()
    tok.zero_()
    assert ready and ppo.buf[0][-4].tolist() == [True, False] and ppo.buf[0][-1].tolist() == [False, False]
    assert torch.equal(ppo.buf[0][-5], goal[0]) and ppo.history[0]["tok"].abs().sum() > 0


def test_floor_sampling_matches_logp():
    import torch
    from couch.agent.policy import Policy
    from couch.agent.ppo import logp
    torch.manual_seed(0)
    stick, btn = torch.randn(1, 25) * 3, torch.tensor([[-12.0, 0.0, 9.0]])
    g = torch.Generator().manual_seed(1)
    acts = torch.cat([Policy.sample(stick, btn, 1.0, g, 0.02) for _ in range(20000)])
    assert abs(float((acts[:, 1] == 1).float().mean()) - 0.02) < 0.005 and abs(float((acts[:, 3] == 1).float().mean()) - 0.98) < 0.005
    lp = logp(stick.expand(3, -1), btn.expand(3, -1), torch.tensor([[0, 1, 0, 1], [3, 0, 1, 0], [7, 1, 1, 1]]), 0.02)
    ps = torch.softmax(stick, -1)[0] * 0.98 + 0.02 / 25
    q = 0.02 + 0.96 * torch.sigmoid(btn[0])
    want = torch.stack([ps[0].log() + q[0].log() + (1 - q[1]).log() + q[2].log(), ps[3].log() + (1 - q[0]).log() + q[1].log() + (1 - q[2]).log(), ps[7].log() + q.log().sum()])
    assert torch.allclose(lp, want, atol=1e-5)
    assert torch.allclose(logp(stick, btn, torch.tensor([[2, 1, 0, 1]]), 0.0), logp(stick, btn, torch.tensor([[2, 1, 0, 1]])))


def test_per_env_floor():
    import torch
    from couch.agent.policy import Policy
    from couch.agent.ppo import logp
    stick, btn = torch.zeros(2, 25), torch.full((2, 3), -20.0)
    fl = torch.tensor([0.0, 0.1])
    g = torch.Generator().manual_seed(3)
    acts = torch.stack([Policy.sample(stick, btn, 1.0, g, fl) for _ in range(4000)])
    assert (acts[:, 0, 1:] == 0).all() and abs(float(acts[:, 1, 1:].float().mean()) - 0.1) < 0.02
    a = torch.tensor([[3, 1, 0, 0], [3, 1, 0, 0]])
    lp = logp(stick, btn, a, fl)
    assert lp[0] < -15 and abs(float(lp[1]) - float(torch.log(torch.tensor(1 / 25)) + torch.log(torch.tensor(0.1)) + 2 * torch.log(torch.tensor(0.9)))) < 1e-4


def test_sticky_sampling_matches_logp():
    import torch
    from couch.agent.policy import Policy
    from couch.agent.ppo import logp
    stick, btn = torch.zeros(1, 25), torch.tensor([[-20.0, 20.0]])
    prev = torch.tensor([[7, 1, 0]])
    g = torch.Generator().manual_seed(5)
    acts = torch.cat([Policy.sample(stick, btn, 1.0, g, torch.tensor([0.05]), prev, torch.tensor([0.75])) for _ in range(20000)])
    ps = 0.75 + 0.25 / 25
    assert abs(float((acts[:, 0] == 7).float().mean()) - ps) < 0.01
    qa, qb = 0.75 + 0.25 * 0.05, 0.25 * 0.95
    assert abs(float(acts[:, 1].float().mean()) - qa) < 0.01 and abs(float(acts[:, 2].float().mean()) - qb) < 0.01
    lp = logp(stick, btn, torch.tensor([[7, 1, 1]]), torch.tensor([0.05]), prev, torch.tensor([0.75]))
    assert abs(float(lp) - float(torch.log(torch.tensor(ps * qa * qb)))) < 1e-4
    assert torch.allclose(logp(stick, btn, torch.tensor([[7, 1, 1]]), None, prev, torch.tensor([0.0])), logp(stick, btn, torch.tensor([[7, 1, 1]])))


@pytest.mark.parametrize("explicit_h", [True, False])
def test_lagged_update_equivalent(monkeypatch, explicit_h):
    net = policy()
    immediate = PPO(copy.deepcopy(net), T=6, epochs=2, warm=0)
    delayed = PPO(copy.deepcopy(net), T=6, epochs=2, warm=0, lag=1)
    torch.manual_seed(11)
    rollout(immediate, explicit_h=explicit_h)
    torch.manual_seed(11)
    rollout(delayed, explicit_h=explicit_h)
    h0, hp0 = delayed.h0.clone(), delayed.hp0.clone()
    lp = torch.stack([row[3] for row in delayed.buf])
    assert delayed.update(torch.full((2,), 999.0)) is None and delayed.updates == 0
    first = delayed.previous
    rollout(delayed, explicit_h=explicit_h)
    bootstrap = delayed.buf[0][4].clone()
    current = delayed.buf
    captured, update = [], delayed._update

    def spy(v, buf, h0, hp0, rows):
        captured.append((v.clone(), h0.clone(), hp0.clone(), torch.stack([row[3] for row in buf])))
        return update(v, buf, h0, hp0, rows)

    monkeypatch.setattr(delayed, "_update", spy)
    expected = immediate.update(bootstrap)
    actual = delayed.update(torch.full((2,), -999.0))
    assert expected == actual and delayed.updates == 1 and delayed.previous[0] is current
    for a, b in zip(captured[0], (bootstrap, h0, hp0, lp)):
        assert torch.equal(a, b)
    for k, v in immediate.net.state_dict().items():
        assert torch.equal(v, delayed.net.state_dict()[k])
    assert all(not missing for _, missing in first[3])


def test_late_rollout_rows_and_history():
    ppo = PPO(policy(), T=3, epochs=1, lag=1)
    rollout(ppo, T=3)
    old = ppo.buf
    assert ppo.update(torch.zeros(2)) is None
    assert ppo.late(0, 0, 1)
    rollout(ppo, T=3)
    current = ppo.buf
    assert ppo.late(1, 0, 10) and ppo.late(1, 2, 20)
    assert ppo.late(0, 3, 30) and ppo.late(0, 5, 40)
    assert not ppo.late(0, 6, 50) and not ppo.late(0, -1, 50) and not ppo.late(2, 0, 50)
    assert [row[5].tolist() for row in old] == [[40, 1], [1, 2], [33, 3]]
    assert [row[5].tolist() for row in current] == [[0, 21], [1, 2], [2, 13]]
    assert [row["r"].tolist() for row in ppo.history] == [row[5].tolist() for row in old + current]
    ppo.keep(0, 6)
    assert ppo.sil[0]["r"].tolist() == [40, 1, 33, 0, 1, 2]
    assert ppo.update(torch.zeros(2))["ret"] == 80
    assert ppo.late(0, 3, 100) == "history" and ppo.late(0, 2, 5)
    ppo.start(torch.zeros_like(ppo.h0), torch.zeros_like(ppo.hp0))
    assert ppo.late(0, 0, 7) and ppo.late(0, 3, 100) == "history"
    assert [row[5][0].item() for row in old] == [40, 1, 33]
    assert [row[5][0].item() for row in current] == [5, 1, 9]


def test_late_immediate_rollout_expiry():
    ppo = PPO(policy(), T=3, epochs=1)
    rollout(ppo, T=3)
    assert ppo.late(0, 0, 4) and ppo.late(1, 2, 8)
    assert ppo.update(torch.zeros(2))["ret"] == 21
    assert not ppo.late(0, 0, 1) and not ppo.late(0, 3, 1)


def test_keep_back_ends_at_event_and_tiers(tmp_path):
    ppo = PPO(policy(), T=8, H=8, memory=tmp_path / "memory", gold=8.0, gold_len=3)
    rows = rollout(ppo, T=8, B=2)
    assert ppo.late(0, 2, 50)
    ppo.keep(0, 4, 2, 50)
    assert len(ppo.sil) == 0 and len(ppo.gold) == 1
    seg = ppo.gold[0]
    assert float(seg["tier"]) == 50 and len(seg["r"]) == 3
    assert seg["r"][-1].item() == rows[5][1][0].item() + 50
    torch.testing.assert_close(seg["h"], torch.cat([row[0][:, 0] for row in rows[3:6]]), atol=1e-4, rtol=0)
    ppo.keep(1, 3, 0, 1.0)
    assert len(ppo.sil) == 1 and float(ppo.sil[0]["tier"]) == 1 and ppo.sil[0]["r"][-1].item() == rows[7][1][1].item()
    ppo.keep(1, 3, 7, 1.0)
    assert len(ppo.sil) == 2 and len(ppo.sil[1]["r"]) == 1
    ppo.keep(1, 3, 8, 1.0)
    assert len(ppo.sil) == 2
    with pytest.raises(ValueError):
        ppo.keep(0, 3, -1)
    ppo.saver.shutdown(wait=True)
    files = sorted((tmp_path / "memory").glob("*.npz"))
    assert len(files) == 1 and files[0].name.startswith("00050.0_000000")
    again = PPO(policy(), T=8, H=8, memory=tmp_path / "memory")
    assert len(again.gold) == 1 and float(again.gold[0]["tier"]) == 50 and again.serial == 1
    for k, v in seg.items():
        assert torch.equal(v, again.gold[0][k])


def test_gold_never_trimmed_and_capped():
    ppo = PPO(policy(), T=3, H=5, gold=8.0, gold_cap=2)
    rollout(ppo, T=3)
    for tier in (9.0, 32.0, 16.0):
        ppo.keep(0, 2, 0, tier)
    assert [float(s["tier"]) for s in ppo.gold] == [16.0, 32.0]
    ppo.keep(0, 2, 0, 1.0)
    ppo.sil_cap = 0
    ppo._trim()
    assert len(ppo.sil) == 0 and len(ppo.gold) == 2


def test_imitate_draws_by_pay(monkeypatch):
    ppo = PPO(policy(), T=140, epochs=1)
    rollout(ppo, T=140, B=1)
    ppo.keep(0, 140, 0, 1.0)
    ppo.keep(0, 140, 0, 100.0)
    weights = []
    real = torch.multinomial

    def spy(w, n, replacement=False):
        weights.append(w.clone())
        return real(w, n, replacement=replacement)

    monkeypatch.setattr(torch, "multinomial", spy)
    ppo._imitate()
    assert weights[0].tolist() == [1.0, 100.0]


def test_shuffled_memory_control_moves_off_the_event():
    ppo = PPO(policy(), T=8, H=8, gold=8.0, shuffle=True)
    rows = rollout(ppo, T=8, B=1)
    assert ppo.late(0, 1, 50)
    ppo.keep(0, 3, 1, 50)
    ppo.keep(0, 7, 1, 50)
    ppo.keep(0, 7, 9, 50)
    assert len(ppo.gold) == 1 and len(ppo.sil) == 0
    seg = ppo.gold[0]
    assert len(seg["r"]) == 3 and float(seg["tier"]) == 50 and (seg["r"] < 50).all()
    assert seg["r"][-1].item() in [row[1][0].item() for row in rows[2:4]]
    ppo.keep(0, 2, 0, 1.0)
    assert len(ppo.sil) == 1 and ppo.sil[0]["r"][-1].item() == rows[7][1][0].item()


def test_shuffle_fits_long_windows_and_zero_tier_is_safe(tmp_path):
    ppo = PPO(policy(), T=8, H=8, gold=8.0, gold_len=3, shuffle=True)
    rows = rollout(ppo, T=8, B=1)
    assert ppo.late(0, 6, 50)
    ppo.keep(0, 8, 6, 50)
    assert len(ppo.gold) == 1 and len(ppo.gold[0]["r"]) == 3 and (ppo.gold[0]["r"] < 50).all()
    assert ppo.gold[0]["r"][-1].item() in [row[1][0].item() for row in rows[4:8]]
    ppo.keep(0, 3, 0, 0.0)
    assert abs(float(ppo.sil[0]["tier"]) - 1e-3) < 1e-9
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "junk.npz").write_bytes(b"x")
    other = PPO(policy(), T=8, H=8, memory=tmp_path / "memory")
    ppo.saver = None
    assert other.gold == [] and other.serial == 0


def test_upgrade_adds_buttons_with_exact_old_outputs(tmp_path):
    parent = policy(64)
    path = tmp_path / "parent.pt"
    parent.save(path)
    wide = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
    up = Policy.upgrade(path, 64, wide, device="cpu")
    assert up.buttons == wide and up.cfg["buttons"] == list(wide) and up.cfg["goal"] == 64
    tok, prev, goal, h, _ = inputs(parent)
    wide_prev = torch.cat([prev, torch.zeros(*prev.shape[:2], 2, dtype=prev.dtype)], -1)
    with torch.no_grad():
        s0, b0, v0, h0 = parent(tok, prev, goal, h)
        s1, b1, v1, h1 = up(tok, wide_prev, goal, h)
    assert torch.equal(s0, s1) and torch.equal(v0, v1) and torch.equal(h0, h1) and torch.equal(b0, b1[..., :5])
    assert (torch.sigmoid(b1[..., 5:]) < 0.02).all()
    with pytest.raises(ValueError):
        Policy.upgrade(path, 64, ("A", "B"), device="cpu")
    both = Policy.upgrade(path, 16, wide, device="cpu")
    assert both.cfg["goal"] == 16 and torch.count_nonzero(both.goal_in.weight) == 0
    same = Policy.upgrade(path, device="cpu")
    for k, v in parent.state_dict().items():
        assert torch.equal(v, same.state_dict()[k])


def test_prior_snapshots_every_n_updates():
    ppo = PPO(policy(), T=6, epochs=1, warm=0, prior_every=2)
    rollout(ppo)
    ppo.update(torch.zeros(2))
    assert any(not torch.equal(a, b) for a, b in zip(ppo.net.state_dict().values(), ppo.prior.state_dict().values()))
    rollout(ppo)
    ppo.update(torch.zeros(2))
    for a, b in zip(ppo.net.state_dict().values(), ppo.prior.state_dict().values()):
        assert torch.equal(a, b)
    assert all(not p.requires_grad for p in ppo.prior.parameters())


def test_gold_files_pruned_to_cap(tmp_path):
    ppo = PPO(policy(), T=4, H=4, memory=tmp_path / "memory", gold=8.0, gold_cap=2, gold_len=2)
    rollout(ppo, T=4, B=1)
    for tier in (9.0, 30.0, 20.0, 40.0):
        ppo.keep(0, 2, 0, tier)
    ppo.saver.shutdown(wait=True)
    names = sorted(f.name for f in (tmp_path / "memory").glob("*.npz"))
    assert names == ["00030.0_000001.npz", "00040.0_000003.npz"] and [float(s["tier"]) for s in ppo.gold] == [30.0, 40.0]


def test_recorder_keeps_newest_and_can_stop(tmp_path):
    from couch.agent.play import Recorder

    rec = Recorder(tmp_path, 1, film=0, keep=2)
    for ep in range(4):
        rec.decision(0, 0, "net", "", np.zeros((4, 6, 3), np.uint8))
        rec.close(0, {})
    rec.saver.shutdown(wait=True)
    assert sorted(f.name for f in (tmp_path / "episodes").glob("*.npz")) == ["e00_00002.npz", "e00_00003.npz"]
    rec.off = True
    rec.decision(0, 0, "net", "", np.zeros((4, 6, 3), np.uint8))
    rec.frame(0, 0, np.zeros(3), np.zeros((4, 6, 3), np.uint8))
    assert rec.rows == [[]] and rec.frames == [[]]


def test_late_reaches_both_rollouts_only():
    ppo = PPO(policy(), T=2, epochs=1, lag=1)
    for _ in range(3):
        rollout(ppo, T=2)
        ppo.update(torch.zeros(2))
    assert len(ppo.history) == 6 and len(ppo.buf) == 2 and len(ppo.previous[0]) == 2
    assert ppo.late(0, 1, 7.0) is True and ppo.previous[0][0][5][0].item() == 7.0 and ppo.late(0, 2, 7.0) == "history" and ppo.history[3]["r"][0].item() == 1.0 + 7.0 and ppo.late(5, 0, 7.0) is False
    assert ppo.late(1, 0, 3.0) is True and ppo.previous[0][1][5][1].item() == 5.0
    before = ppo.history[-1]["r"][1].item()
    assert ppo.late(1, 0, 2.0, archive=False) is True and ppo.previous[0][1][5][1].item() == 7.0 and ppo.history[-1]["r"][1].item() == before
