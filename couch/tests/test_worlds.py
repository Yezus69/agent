import inspect
import math

import torch

from couch.adapter.base import STICK
from couch.sim import worlds
from couch.sim.proc3d_world import IDX, default_params


def started(bindings, n, seed=5):
    w = worlds.make(n, "cpu", seed, bindings=bindings, hw=8)
    w.reset()
    return w, w.env.telem()


def test_factory_returns_pixels_and_first_only():
    w = worlds.make(3, "cpu", 1, hw=16)
    out = w.reset()
    assert w.label == "proc3d-v2" and len(out) == 2
    frames, first = out
    assert frames.dtype == torch.uint8 and frames.shape == (3, 12, 16, 3)
    assert first.dtype == torch.bool and first.shape == (3,) and bool(first.all())
    pad = torch.zeros(3, 10, dtype=torch.long)
    pad[:, 0] = STICK["forward"]
    for _ in range(3):
        out = w.step(pad)
        assert len(out) == 2 and out[0].shape == (3, 12, 16, 3) and out[1].dtype == torch.bool
    assert "telem" not in inspect.getsource(worlds)


def test_lifetimes_follow_the_crib_mixture():
    w, t = started("family", 4096)
    life = t["ep_len"].double()
    short, long_ = (life >= 48) & (life <= 96), (life >= 256) & (life <= 640)
    assert bool((short | long_).all())
    assert abs(float(life[short].sum() / life.sum()) - 0.75) < 0.04
    assert abs(float(life[short].mean()) - 72) < 2 and abs(float(life[long_].mean()) - 448) < 25
    assert int(life[short].min()) == 48 and int(life[short].max()) == 96


def test_binding_classes_and_everything_else_is_the_sims_own_draw():
    for b in ("canonical", "family", "random", "diagonal"):
        w, t = started(b, 2048)
        rot = torch.rad2deg(t["world"]["stick_rot"]).double()
        mir = t["world"]["mirror"] < 0
        canon = (rot.abs() < 1e-4) & ~mir
        quarter = ((rot / 90 - (rot / 90).round()).abs() < 1e-6) & ~canon
        off = (rot - 45) % 90
        diag = torch.minimum(off, 90 - off)
        share = lambda m: float(m.float().mean())
        p, d = t["params"], default_params(t["seed"])
        if b == "canonical":
            assert bool(canon.all())
        elif b == "family":
            assert abs(share(canon) - 0.5) < 0.04 and abs(share(quarter) - 0.25) < 0.04
            kinds = {(int(round(float(r))) % 360, bool(m)) for r, m in zip(rot[quarter], mir[quarter])}
            assert kinds == {(90, False), (180, False), (270, False), (0, True), (90, True), (180, True), (270, True)}
            rest = ~canon & ~quarter
            assert abs(share(mir[rest]) - 0.5) < 0.1 and abs(float(rot[rest].abs().mean()) - 90) < 12
        elif b == "random":
            assert share(canon | quarter) < 0.01
            assert abs(share(mir) - 0.5) < 0.05 and abs(float(rot.abs().mean()) - 90) < 6
            assert torch.equal(p[:, IDX["mirror"]], d[:, IDX["mirror"]])
        else:
            assert bool((diag <= 10 + 1e-3).all()) and torch.equal(p[:, IDX["mirror"]], d[:, IDX["mirror"]])
            assert {int(r // 90) for r in (rot % 360).tolist()} == {0, 1, 2, 3}
        if b != "diagonal":
            assert bool((diag >= 10 - 1e-3).all())
        own = [i for i in range(d.shape[1]) if i not in (IDX["ep_len"], IDX["stick_rot"], IDX["mirror"])]
        assert torch.equal(p[:, own], d[:, own])
        assert share(t["world"]["ctrl_mode"] == 1) > 0.4 and share(t["world"]["ctrl_mode"] == 1) < 0.6


def test_a_new_life_is_a_new_world():
    w = worlds.make(4, "cpu", 9, episodes="1:48-48", hw=8)
    w.reset()
    s0 = w.env.telem()["seed"].clone()
    pad = torch.zeros(4, 10, dtype=torch.long)
    pad[:, 0] = STICK["center"]
    firsts = []
    for _ in range(48):
        firsts.append(bool(w.step(pad)[1].all()))
    assert firsts == [False] * 47 + [True]
    assert bool((w.env.telem()["seed"] != s0).all()) and int(w.env.telem()["ep_len"][0]) == 48
    assert math.isclose(float(w.count.float().mean()), 2.0)
