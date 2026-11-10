import numpy as np
import torch

from couch.agent import far
from scripts.one import OwnRecord


def test_lambda_returns_with_lambda_one_are_the_discounted_sums_and_stop_at_a_lifes_end():
    rng = np.random.default_rng(0)
    T, n = 40, 3
    r = rng.random((T, n)).astype(np.float32)
    lid = np.zeros((T, n), np.int32)
    lid[25:, 1] = 1
    live = far.alive(lid)
    G = far.mc(r, live, far.HORIZONS)
    g = far.HORIZONS[-1]
    assert np.isclose(G[24, 1, -1], r[24, 1]), "the last tick of a life earns its own pay and nothing of the next life"
    assert np.isclose(G[20, 0, -1], sum(g ** k * r[20 + k, 0] for k in range(20)), rtol=1e-5)
    rt, lt = torch.as_tensor(r), torch.as_tensor(live)
    v = torch.zeros(T, n, len(far.HORIZONS))
    L = far.returns(rt, lt, v, far.HORIZONS, 1.0)
    assert np.isclose(float(L[20, 0, -1]), sum(g ** k * r[20 + k, 0] for k in range(19)), rtol=1e-5), "the window's last tick is the bootstrap, its pay is not counted"
    assert np.isclose(float(L[10, 1, -1]), float(G[10, 1, -1]), rtol=1e-5)
    v[-1] = 7.0
    B = far.returns(rt, lt, v, far.HORIZONS, 1.0)
    assert np.isclose(float(B[30, 0, -1] - L[30, 0, -1]), 7.0 * g ** 9, rtol=1e-5), "the window's end bootstraps from the value there, one discount per tick"
    assert float(B[10, 1, -1] - L[10, 1, -1]) == 0.0, "no bootstrap reaches back across a life's end"
    one = far.returns(rt, lt, torch.ones(T, n, len(far.HORIZONS)), far.HORIZONS, 0.0)
    assert np.isclose(float(one[5, 0, -1]), r[5, 0] + g, rtol=1e-6), "lambda zero is the one-step target"
    assert np.isclose(float(one[24, 1, -1]), r[24, 1], rtol=1e-6), "and it takes no value from the next life"


def test_offline_records_match_the_live_own_record_pay():
    rng = np.random.default_rng(1)
    T, n = 60, 4
    phi, lit = rng.random((T, n)).astype(np.float32), rng.random((T, n)) > 0.2
    lid = np.cumsum(rng.random((T, n)) > 0.9, 0).astype(np.int32)
    rec, peak = far.records(phi, lid, lit)
    o = OwnRecord(n)
    for t in range(T):
        born = (lid[t] != lid[t - 1]) if t else np.ones(n, bool)
        assert np.allclose(o(phi[t], lit[t], born), rec[t])
        assert np.allclose(o.state(), peak[t])


def test_the_critic_reads_zero_before_any_fit_and_its_loss_pulls_the_value_to_the_target():
    torch.manual_seed(0)
    net = far.Far(8, 1, w=32, layers=2)
    x = torch.randn(64, 9)
    assert float(net(x).abs().max()) < 1e-5
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    G = torch.stack([x[:, 0] * 0.5, x[:, 0] * 0.5 + 1.0, 3.0 * (x[:, -1] > 0).float()], -1)
    for _ in range(400):
        loss = net.loss(x, G).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float((net(x) - G).abs().mean()) < 0.1
    assert net(x[:1]).shape == (1, 3)


def test_pay_rows_put_a_late_pay_on_the_row_it_names():
    D = {"lid": np.zeros((5, 2), np.int32), "t0": 100, "pay": np.array([[102.0, 1, 0.5, 1], [99.0, 0, 9.0, 1], [104.0, 0, 0.25, 0], [102.0, 1, 0.5, 2]])}
    r = far.pay_rows(D)
    assert r[2, 1] == 1.0 and r[4, 0] == 0.25 and r.sum() == 1.25, "a pay for a row before the chunk is not this chunk's"
    assert far.pay_rows(D, kinds=(0,)).sum() == 0.25


def test_the_true_place_reads_near_ground_alike_far_ground_and_another_level_apart():
    p = torch.tensor([[0.0, 0, 0, 0], [100, 0, 0, 0], [400, 0, 0, 0], [1200, 0, 0, 0], [0, 0, 0, 9 * 20 * 400.0]])
    s = far.true_place(p, 400.0) @ far.true_place(p, 400.0).T
    assert s[0, 1] > 0.9 and 0.4 < s[0, 2] < 0.8 and abs(s[0, 3]) < 0.15 and abs(s[0, 4]) < 0.15
    assert torch.allclose(far.true_place(p, 400.0), far.true_place(p.clone(), 400.0)), "the same embedding in every process"


def test_the_trainer_reads_a_window_across_recorded_chunks_as_the_ticks_were_played(tmp_path):
    from scripts.far_train import Stream
    from scripts.one import NB, Dump
    d = Dump(tmp_path, stride=-1, every=5)
    rng = np.random.default_rng(0)
    n, T = 3, 20
    h = rng.standard_normal((T, n, 6)).astype(np.float32)
    lid = np.zeros((T, n), np.int64)
    lid[5:, 1], lid[12:, 2] = 1, 1
    pad = np.zeros((n, 1 + NB), np.uint8)
    for t in range(T):
        if t in (3, 9):
            d.pay(t, 0, 0.25, 0)
        d.add(t, None, h[t], pad, lid[t], np.ones(n, bool), np.zeros(n, bool), np.zeros((n, 8), np.float16), np.zeros(n, np.float32), np.full(n, t, np.float32), np.zeros(n, bool), np.full(n, 2.0 * t, np.float32))
    d.close()
    s = Stream(tmp_path, torch.device("cpu"), keep=36)
    assert s.poll() and s.T == 15, "a chunk is used once the chunk after it exists, so late pay can still reach it"
    x, r, live = s.window(2, 11, 0)
    assert torch.allclose(x[:, :6], torch.as_tensor(h[2:13, 0]).half().float()) and x[:, 6].tolist() == [2.0 * t for t in range(2, 13)] and x[:, 7].tolist() == list(range(2, 13))
    assert r.tolist() == [0.25 if t in (3, 9) else 0.0 for t in range(2, 13)]
    assert s.window(0, 15, 1)[2].tolist() == [0.0 if t == 4 else 1.0 for t in range(15)], "a life's last tick, on a chunk's last row, does not run into the next life"
    assert s.window(0, 15, 2)[2].tolist() == [0.0 if t == 11 else 1.0 for t in range(15)]
    assert not torch.allclose(s.window(3, 11, 0)[0], x), "a window one tick late is another window"
