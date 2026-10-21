import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import imagine as im
from couch.agent.crl import CRL
from couch.agent.motor import DEATH, H, Store
from couch.agent.scorer import ROW

N, R = 6, 420


def fixture(root):
    rng = np.random.default_rng(0)
    run = root / "r"
    st = Store(run / "store", N, im.F_)
    for t in range(R):
        ev = np.zeros(N, np.uint8)
        if t == 300:
            ev[1] |= DEATH
        if t == 350:
            ev[2] |= im.DEALT
        pad = np.stack([rng.integers(0, 25, N)] + [rng.random(N) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (N, 2)), rng.random((N, 3))], 1)
        st.add(tok=rng.integers(-60, 60, (N, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (N, 4, 2)), flag=np.zeros(N), count=np.zeros((N, 4)), tick=np.full(N, t), ev=ev)
    st.close()
    s = np.zeros((R + 20, N, 2), np.uint8)
    s[220, 0, 0] = s[260, 5, 0] = 255
    s.tofile(run / "sense.bin")
    pl = np.zeros((R + 20, N), ROW)
    pl["tick"], pl["i"], pl["gx"], pl["gy"] = np.arange(R + 20)[:, None], 0, 160, 120
    pl["i"][:, 3] = -1
    pl.tofile(run / "plan.bin")
    with open(run / "experiments.jsonl", "w") as fh:
        for env, t in ((5, 200), (5, 250), (1, 210), (5, 30), (0, 240)):
            fh.write(json.dumps({"kind": "forced", "env": env, "tick": t, "rank": 0}) + "\n")
        fh.write(json.dumps({"kind": "experiment", "env": 4, "tick": 230, "id": "h1"}) + "\n")
    torch.manual_seed(0)
    m = CRL(im.F_)
    m.p_dh = 0.05
    m.save(root / "crl.pt")
    return run


def test_moments_lie_before_own_events_on_training_bodies_with_a_goal(tmp_path):
    mem = im.Mem(fixture(tmp_path) / "store")
    k = mem.moments(np.random.default_rng(0))
    assert len(k) and set(k[:, 1]) <= {0, 1, 2, 4}
    assert (k[:, 0] >= im.CTX - 1).all() and (k[:, 0] + H < R).all()
    ev = {(220, 0), (300, 1), (350, 2)}
    for t, b in k:
        assert any(e == b and 0 < r - t <= im.BEFORE[-1] + 1 for r, e in ev) or (t, b) == (230, 4)
    assert (230, 4) in {tuple(x) for x in k}
    assert not len(mem.moments(np.random.default_rng(0), [3]))
    assert (mem.goal[200, 5] == (160, 120)).all() and mem.has[200, 5] and not mem.has[200, 3]


def test_randomized_rows_and_outcomes(tmp_path):
    mem = im.Mem(fixture(tmp_path) / "store")
    rows = mem.randomized([5])
    assert sorted(rows[:, 0].tolist()) == [200, 250]
    yh, yd = mem.outcome(rows[np.argsort(rows[:, 0])])
    assert yh.tolist() == [False, True] and not yd.any()


def test_imagine_search_agreement_and_file_round_trip(tmp_path):
    run = fixture(tmp_path)
    mem = im.Mem(run / "store")
    m = CRL.load(tmp_path / "crl.pt", "cpu", ens=True)
    assert m.ens is not None
    pool = im.Pool(0, torch.device("cpu"), rand=32, struct=8, kids=16, rounds=2, top=4)
    rows = mem.moments(np.random.default_rng(0))[:5]
    (rs, r), = list(im.solve(m, mem, rows, pool, 8, 60.0, 0.1))
    S = 32 + 8 + 1 + 2 * 16
    assert r["cost"].shape == (5, S) and r["chunk"].shape == (5, H, 9) and r["base"] == 40
    assert torch.isfinite(r["cost"]).all() and ((r["agree"] >= 0) & (r["agree"] <= 1)).all()
    c = r["cost"].clone()
    c[:, 40] = float("inf")
    assert torch.allclose(c.min(1).values, r["cost"][torch.arange(5), r["best"]])
    assert torch.allclose(r["improve"], r["cost"][:, 40] - c.min(1).values)
    assert (r["chunk"][..., 0] >= 0).all() and (r["chunk"][..., 0] < 25).all() and ((r["chunk"][..., 1:] == 0) | (r["chunk"][..., 1:] == 1)).all()
    ex = mem.window(rs)[4]
    assert (ex == torch.from_numpy(np.asarray(mem.s.pad[rs[:, 0, None] + np.arange(H), rs[:, 1, None]], np.int64))).all()
    sols = {(mem.sid, int(t), int(b)): (ch.numpy().astype(np.int8), 0.75) for (t, b), ch in zip(rs, r["chunk"])}
    rec = im.write(tmp_path / "out", sols, {mem.sid: str(mem.root)}, {"crl": "x"})
    back = im.read(tmp_path / "out" / "imagined.bin")
    assert len(back) == 5 and (back == rec).all() and (back["root"] == mem.s.sid).all()
    assert json.load(open(tmp_path / "out/imagined.json"))["roots"][str(mem.sid)] == str(mem.root)


def test_same_seed_same_pool_for_model_and_twin(tmp_path):
    mem = im.Mem(fixture(tmp_path) / "store")
    m = CRL.load(tmp_path / "crl.pt", "cpu", ens=True)
    rows = mem.randomized([5, 1, 0])[:, :2]
    a = [r["cost"][:, :41] for _, r in im.solve(m, mem, rows, im.Pool(3, torch.device("cpu"), 32, 8, 16, 1, 4), 2, 60.0, 0.1)]
    b = [r["cost"][:, :41] for _, r in im.solve(m, mem, rows, im.Pool(3, torch.device("cpu"), 32, 8, 16, 1, 4), 2, 60.0, 0.1)]
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_mutations_stay_legal_and_differ():
    pool = im.Pool(0, torch.device("cpu"), 8, 4, 64, 1, 4)
    par = pool.draw(torch.full((2, 2), 100.0), torch.full((2, 2), 200.0))[:, :4]
    k = pool.mutate(par)
    assert k.shape == (2, 64, H, 9) and (k[..., 0] < 25).all() and (k[..., 0] >= 0).all() and k[..., 1:].max() <= 1 and k[..., 1:].min() >= 0
    assert (k != par[:, :1]).any()


def test_practice_and_gate_end_to_end(tmp_path, monkeypatch):
    fixture(tmp_path)
    monkeypatch.setattr(im, "RUNS", tmp_path)
    a = argparse.Namespace(crl=str(tmp_path / "crl.pt"), twin=str(tmp_path / "crl.pt"), out=str(tmp_path / "o"), dev="cpu", runs="r", cap=50, batch=8, rand=16, struct=4, kids=8, rounds=1, top=2, ret=60.0, q=0.5, agree=0.0, loop=0, seed=0, name="", shuffle_outcomes=0)
    im.practice(a)
    line = json.loads(open(tmp_path / "o/imagine.jsonl").read().splitlines()[-1])
    assert line["moments"] > 0 and line["rows"] == line["agreed"] == len(im.read(tmp_path / "o/imagined.bin"))
    a.out = str(tmp_path / "g.json")
    rep = im.gate(a)
    assert rep["rows"] == 2 and rep["adverse"] == 1 and rep["F"]["qe"] == rep["Fs"]["qe"]


def test_priced_outcomes_follow_the_scorer_when_value_and_horizon_heads_exist(tmp_path, monkeypatch):
    mem = im.Mem(fixture(tmp_path) / "store")
    m = CRL.load(tmp_path / "crl.pt", "cpu", ens=True)
    rows = mem.randomized([5])[:, :2]
    pool = lambda: im.Pool(0, torch.device("cpu"), 16, 4, 8, 1, 2)
    old = [r for _, r in im.solve(m, mem, rows, pool(), 8, 60.0, 0.1)][0]
    m.horizon = lambda s, b: torch.full((len(s), 3), 0.5)
    m.value = lambda s, b: torch.sigmoid(m.risk(s, b))
    monkeypatch.setattr(im.SC, "worth", lambda out, m: torch.stack([out["fade"].amax(-1), out["hit"].amax(-1), out["u"][..., 0], out["hz"][..., 0]], -1), raising=False)
    monkeypatch.setattr(im.SC, "price", lambda m, pd: np.stack([pd, pd, -pd, -pd], 1), raising=False)
    new = [r for _, r in im.solve(m, mem, rows, pool(), 8, 60.0, 0.1)][0]
    assert im.prices(m, 2, torch.device("cpu"), 60.0).tolist() == [[1800.0, 1800.0, -1800.0, -1800.0]] * 2
    assert new["risk"].shape == old["risk"].shape and not torch.allclose(new["risk"], old["risk"])


def test_twin_practice_picks_moments_from_rolled_outcomes_like_its_trainer(tmp_path):
    from couch.agent.crl import Source
    root = fixture(tmp_path) / "store"
    real, twin = im.Mem(root), im.Mem(root, shuffle=1)
    src = Source(root, shuffle=1)
    assert (twin.s.hit == src.hit).all() and (twin.s.death == src.death).all() and not (twin.s.death == real.s.death).all()
    assert twin.dealt.sum() == real.dealt.sum() and not (twin.dealt == real.dealt).all()
    a = {tuple(x) for x in real.moments(np.random.default_rng(0))}
    b = {tuple(x) for x in twin.moments(np.random.default_rng(0))}
    assert a != b
