import numpy as np
import pytest
import torch

from couch.agent.crl import Source
from couch.agent.wm import FACT, MOVE, WEIGHT, WM, Data, fetch, losses, prep, resume, stores
from couch.tests.test_wm import N, run


def walk(root):
    st = run(root)
    pad = np.fromfile(st / "pad.bin", np.int8).reshape(-1, N, len(FACT))
    R = len(pad)
    foot = np.memmap(st / "foot.bin", np.float16, "r+", shape=(R, N, 5))
    y = np.memmap(st / "y.bin", np.float16, "r+", shape=(R, N, 4, 2))
    p = pad[..., 0].astype(np.float32)
    v = np.stack([(p % 5 - 2) * 3, (p // 5 - 2) * 3], -1)
    xy = 160 + np.r_[np.zeros((1, N, 2), np.float32), np.cumsum(v, 0)[:-1]]
    foot[..., :2], foot[..., 2] = xy, 1
    foot[150, 3, 2] = 0
    for j, k in enumerate(MOVE):
        y[:R - k, :, j] = xy[k:] - xy[:-k]
        y[R - k:, :, j] = np.inf
    foot.flush()
    y.flush()
    fl = np.memmap(st / "flag.bin", np.uint8, "r+", shape=(R, N))
    fl[200, 1] = 1
    fl.flush()
    return st, xy


def small(move=0, seed=0, recur=0):
    torch.manual_seed(seed)
    return WM(d=32, slots=4, layers=1, heads=2, move=move, recur=recur)


def batch(s, pos=(40, 100, 149)):
    rows = [fetch(s, b, 20 + 3 * b, np.array(pos)) for b in range(3)]
    return {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}


def test_labels_are_the_store_flow_at_the_store_horizons(tmp_path):
    st, xy = walk(tmp_path / "r")
    s = prep(Source(st))
    assert MOVE == (5, 10, 15, 20)
    x = fetch(s, 2, 30, np.array([20, 70, 149]))
    for a, p in enumerate((20, 70, 149)):
        for j, k in enumerate(MOVE):
            assert np.allclose(x["move"][a, j], xy[30 + p + k, 2] - xy[30 + p, 2], atol=0.5)
    m = fetch(s, 1, 100, np.array([90, 95]))["move"]
    assert np.isfinite(m[0, 0]).all() and np.isnan(m[0, 1:]).all() and np.isnan(m[1]).all()
    assert np.isnan(fetch(s, 3, 100, np.array([50]))["move"]).all()


def test_off_by_default_and_unchanged(tmp_path):
    st, _ = walk(tmp_path / "r")
    bt = batch(prep(Source(st)))
    m0, m1 = small().eval(), small(move=1).eval()
    assert "move" not in m0.cfg and m1.cfg["move"] == 1 and WEIGHT["move"] == 1.0
    sd0 = m0.state_dict()
    assert all(torch.equal(v, m1.state_dict()[k]) for k, v in sd0.items()) and set(m1.state_dict()) - set(sd0) and all(k.startswith(("memb", "moveh")) for k in set(m1.state_dict()) - set(sd0))
    with torch.no_grad():
        o0, o1 = m0(bt), m1(bt)
    assert "move" not in o0 and all(torch.allclose(o0[k], o1[k], atol=1e-6) for k in o0)
    l0, l1 = losses(o0, bt), losses(o1, bt)
    assert list(l0) == ["grid", "foot", "vis", "sup", "out", "ent", "ent_vis"] and list(l1) == list(l0) + ["move"] and all(torch.allclose(l0[k], l1[k]) for k in l0)
    assert o1["move"].shape == (3, 3, 2, len(MOVE), 2) and (o1["move"] == 0).all()


def test_move_loss_finite_and_decreasing(tmp_path):
    walk(tmp_path / "r")
    bt = Data(stores(str(tmp_path)), A=4, threads=2, seed=0).batch(8)
    assert torch.isfinite(bt["move"]).any()
    m = small(move=1)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    with torch.no_grad():
        e0 = float(losses(m.eval()(bt), bt)["move"])
    for i in range(30):
        torch.manual_seed(i)
        l = losses(m.train()(bt), bt)
        assert all(torch.isfinite(v) for v in l.values())
        opt.zero_grad()
        sum(WEIGHT[k] * v for k, v in l.items()).backward()
        opt.step()
    with torch.no_grad():
        e1 = float(losses(m.eval()(bt), bt)["move"])
    assert e1 < 0.9 * e0


@pytest.mark.parametrize("recur", [0, 1])
def test_old_checkpoint_resumes_with_the_head_fresh(tmp_path, recur):
    st, _ = walk(tmp_path / "r")
    bt = batch(prep(Source(st)))
    m0 = small(recur=recur).train()
    opt0 = torch.optim.AdamW(m0.parameters(), lr=1e-3)
    sum(losses(m0(bt), bt).values()).backward()
    opt0.step()
    m0.save(tmp_path / "old.pt", opt=opt0.state_dict(), step=7)
    ck = torch.load(tmp_path / "old.pt", weights_only=False)
    m1 = small(move=1, seed=1, recur=recur)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    assert resume(m1, opt1, ck) == 7
    new = {n for n, _ in m1.named_parameters()} - {n for n, _ in m0.named_parameters()}
    assert new and all(n.startswith(("memb", "moveh")) for n in new)
    assert all(torch.equal(p, m1.state_dict()[n]) for n, p in m0.state_dict().items())
    p0 = dict(m0.named_parameters())
    for n, p in m1.named_parameters():
        if n in new:
            assert p not in opt1.state
        else:
            assert (p in opt1.state) == (p0[n] in opt0.state)
            assert p not in opt1.state or (torch.equal(opt1.state[p]["exp_avg"], opt0.state[p0[n]]["exp_avg"]) and opt1.state[p]["step"] == 1)
    with torch.no_grad():
        o0, o1 = m0.eval()(bt), m1.eval()(bt)
    assert all(torch.allclose(o0[k], o1[k], atol=1e-6) for k in o0) and o1["move"].shape == (3, 3, 2, len(MOVE), 2)
    l = losses(m1.train()(bt), bt)
    sum(WEIGHT[k] * v for k, v in l.items()).backward()
    opt1.step()
    assert all(p in opt1.state for n, p in m1.named_parameters() if n in new)
    a, b = WM.load(tmp_path / "old.pt"), WM.load(tmp_path / "old.pt", move=1)
    assert not a.move and a.step == 7 and b.move and b.cfg["move"] == 1
    m1.save(tmp_path / "new.pt", step=8)
    c = WM.load(tmp_path / "new.pt")
    assert c.move and all(torch.equal(v, m1.state_dict()[k]) for k, v in c.state_dict().items())
