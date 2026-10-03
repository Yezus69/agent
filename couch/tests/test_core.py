import itertools
import math

import numpy as np
import pytest
import torch

from couch.agent.novelty import Novelty
from couch.agent.policy import COUNTERS, Policy, counters
from couch.agent.ppo import PPO, future, gae
from couch.agent.reward import Reward


def small(factors=(5, 2, 2)):
    torch.manual_seed(0)
    return Policy(factors, grid=(2, 3), d=8, proj=4, emb=16, hid=16)


def test_sampling_matches_logp():
    net = small()
    lg, hd = torch.randn(1, 9) * 2, torch.randn(1, 3)
    prev = torch.tensor([[3, 1, 0]])
    gen = torch.Generator().manual_seed(1)
    a = net.sample(lg.expand(100000, -1), hd.expand(100000, -1), prev.expand(100000, -1), gen)
    for act in itertools.product(range(5), range(2), range(2)):
        emp = float((a == torch.tensor(act)).all(-1).float().mean())
        p = float(net.logp(lg, hd, torch.tensor([act]), prev).exp())
        assert abs(emp - p) < 4 * math.sqrt(p * (1 - p) / 100000) + 1e-3, (act, emp, p)


def test_support_bound():
    net = small()
    lg, hd = torch.tensor([[50.0, -50, -50, -50, -50, 50, -50, -50, 50]]), torch.tensor([[50.0, 50, 50]])
    prev = torch.tensor([[0, 0, 1]])
    worst = min(float(net.logp(lg, hd, torch.tensor([act]), prev)) for act in itertools.product(range(5), range(2), range(2)))
    assert worst >= 3 * math.log(0.02 * 0.004 / 5) - 1e-4
    total = sum(float(net.logp(lg, hd, torch.tensor([act]), prev).exp()) for act in itertools.product(range(5), range(2), range(2)))
    assert abs(total - 1) < 1e-5


def test_fresh_buttons_rarely_pressed_and_save_load(tmp_path):
    net = small((25, 2, 2))
    lg, hd, v, h = net.step(torch.randn(1, 6, 8), torch.tensor([[12, 0, 0]]), counters([[-1, 0, 4, 8]]))
    qs, keep = net.dist(lg, hd)
    assert 0.02 < float(qs[1][0, 1]) < 0.04 and abs(float(qs[0][0, 0]) - 1 / 25) < 1e-6 and 0.85 < float(keep[0, 0]) < 0.9 and float(v) == 0
    net.save(tmp_path / "p.pt")
    back = Policy.load(tmp_path / "p.pt")
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), back.state_dict().values()))


def test_first_resets_state():
    net = small()
    tok, prev, cnt = torch.randn(6, 2, 6, 8), torch.zeros(6, 2, 3, dtype=torch.long), torch.zeros(6, 2, 2 * len(COUNTERS))
    first = torch.zeros(6, 2, dtype=torch.bool)
    first[3, 1] = True
    y, _ = net.features(tok, prev, cnt, None, first)
    y2, _ = net.features(tok[3:, 1:], prev[3:, 1:], cnt[3:, 1:])
    assert torch.allclose(y[3:, 1:], y2, atol=1e-5)
    y3, _ = net.features(tok[:, :1], prev[:, :1], cnt[:, :1])
    assert torch.allclose(y[:, :1], y3, atol=1e-5)


def test_gae_matches_reference_and_cuts_only_at_wipes():
    rng = np.random.default_rng(0)
    r, v, cut = rng.normal(size=(7, 3)), rng.normal(size=(7, 3)), rng.random((7, 3)) < 0.3
    vn, g, l = rng.normal(size=3), 0.9, 0.8
    ref, a = np.zeros((7, 3)), np.zeros(3)
    for t in reversed(range(7)):
        nv = vn if t == 6 else v[t + 1]
        a = r[t] + g * nv * (1 - cut[t]) - v[t] + g * l * (1 - cut[t]) * a
        ref[t] = a
    out = gae(*(torch.tensor(x) for x in (r, v, vn, cut)), g, l)
    assert np.allclose(out.numpy(), ref)


def test_future_targets_masked_across_episodes():
    cls = torch.arange(200.0)[:, None, None].expand(200, 1, 2)
    first = torch.zeros(200, 1, dtype=torch.bool)
    first[100, 0] = True
    t, m = future(cls, first, (15,))
    assert m[84, 0, 0] and not m[85, 0, 0] and not m[99, 0, 0] and m[100, 0, 0] and not m[190, 0, 0]
    assert float(t[84, 0, 0, 0]) == 99.0


def test_ppo_update_runs():
    net = small()
    ppo = PPO(net, T=8, groups=2, epochs=1)
    h = torch.zeros(1, 4, 16)
    for t in range(8):
        tok, prev, cnt = torch.randn(4, 6, 8), torch.zeros(4, 3, dtype=torch.long), torch.zeros(4, 8)
        lg, hd, v, _ = net.step(tok, prev, cnt, h)
        act = net.sample(lg, hd, prev)
        full = ppo.add(h, tok, torch.randn(4, 8), prev, act, net.logp(lg, hd, act, prev), v, cnt, torch.zeros(4, dtype=torch.bool), torch.randn(4), torch.zeros(4, dtype=torch.bool))
    assert full
    stats = ppo.update(torch.zeros(4))
    assert stats["update"] == 1 and math.isfinite(stats["pg"]) and not ppo.rows


def test_novelty_pays_once_per_cell_per_episode_and_decays():
    nv = Novelty(1, d=4, tau=0.1, beta=1.0, cap=8, device="cpu")
    a, near, far = torch.tensor([[1.0, 0, 0, 0]]), torch.tensor([[1.0, 0.1, 0, 0]]), torch.tensor([[0, 1.0, 0, 0]])
    no, yes = np.zeros(1, bool), np.ones(1, bool)
    assert float(nv(a, no)[0]) == 1.0 and float(nv(near, no)[0]) == 0 and nv.size == 1
    assert float(nv(far, no)[0]) == 1.0 and nv.size == 2
    assert float(nv(a, no)[0]) == 0
    assert float(nv(a, yes)[0]) == 0
    assert float(nv(far, no)[0]) == pytest.approx(1 / math.sqrt(2))
    nv.seen[:] = False
    assert float(nv(a, no)[0]) == pytest.approx(1 / math.sqrt(3))


def test_novelty_shuffle_routes_another_envs_pay():
    a, b = (Novelty(2, d=4, tau=0.1, beta=1.0, cap=8, device="cpu", shuffle=s) for s in (False, True))
    x = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    a(x, np.zeros(2, bool)), b(x, np.zeros(2, bool))
    y = torch.tensor([[0, 0, 1.0, 0], [0, 1.0, 0, 0]])
    assert torch.allclose(a(y, np.zeros(2, bool)).flip(0), b(y, np.zeros(2, bool)))


class Fake:
    def __init__(self, n):
        self.v = {"coins": np.full(n, -1), "stars": np.full(n, -1), "lives": np.full(n, 4), "health": np.full(n, 8), "black": np.zeros(n, bool), "shown": np.ones((n, 4), bool)}

    def __call__(self, frames):
        return {k: v.copy() for k, v in self.v.items()}


def run(rw, fake, stars, ticks, boot=False, wiped=False, coins=None):
    total = 0.0
    for t in range(ticks):
        fake.v["stars"][:] = stars
        if coins is not None:
            fake.v["coins"][:] = coins[t % len(coins)]
        total += float(rw(None, np.array([boot and t == 0]), np.array([wiped and t == 0]))[0][0])
    return total


def test_star_ledger_pays_once_refunds_and_wipes(tmp_path):
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective", "coins": "progress"}, tmp_path / "l.json")
    assert run(rw, fake, 3, 40) == pytest.approx(3.0)
    assert run(rw, fake, 4, 40) == pytest.approx(1.0)
    assert run(rw, fake, 4, 40) == 0
    assert run(rw, fake, 40, 20) == 0
    assert run(rw, fake, 4, 40) == 0
    assert run(rw, fake, 3, 40, boot=True) == pytest.approx(-1.0)
    assert run(rw, fake, 0, 40, boot=True, wiped=True) == 0
    rw.save()
    assert Reward(1, fake, {"stars": "objective"}, tmp_path / "l.json").L[0] == 0


def test_coin_flicker_cannot_farm():
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective", "coins": "progress"}, gamma=0.999)
    run(rw, fake, 0, 40)
    total = run(rw, fake, 0, 600, coins=[6, 6, 6, 0, 0, 0])
    assert total <= 0.0


def test_wipe_deletes_both_copies_and_skips_sync(tmp_path):
    from couch.adapter.fleet import SAVE, quiet_close, sync_saves

    class Shut:
        n = 2

        def close(self):
            pass

        def _reset(self, j):
            raise AssertionError(j)

    for d in ("old", "new"):
        for j in range(2):
            (tmp_path / d / f"sim{j}").mkdir(parents=True)
    (tmp_path / "old" / "sim1" / SAVE).write_bytes(b"x" * 0x70)
    assert sync_saves(tmp_path / "old", tmp_path / "new", Shut(), skip=[1]) == []
    quiet_close(Shut(), [tmp_path / "old" / "sim1" / SAVE])
    assert not (tmp_path / "old" / "sim1" / SAVE).exists()
