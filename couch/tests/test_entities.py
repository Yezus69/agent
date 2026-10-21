import json
import time

import numpy as np
import torch

from couch.agent.motor import Labels, Store
from couch.perception.entities import FIELDS, REC, SLOTS, Entities, pack, roster, unpack

FACT = [25] + [2] * 8
ROSTER = [{"id": 1, "phrase": "the hero", "kind": "avatar"}, {"id": 7, "phrase": "the beast", "kind": "enemy"}, {"id": 9, "phrase": "the pole", "kind": "object"}]


class Shift:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:-1])


class World:
    def __init__(self, n, delay=0.0):
        self.n, self.delay, self.pos, self.show = n, delay, {}, {}
        rng = np.random.default_rng(0)
        self.bg = torch.from_numpy(rng.normal(0, 1, (n, 15, 20, 64))).float()
        self.sig = {1: torch.from_numpy(rng.normal(0, 1, 64)).float() * 4, 7: torch.from_numpy(rng.normal(0, 1, 64)).float() * 4}

    def patches(self):
        p = self.bg.clone()
        for (i, e), (x, y) in self.pos.items():
            if self.show.get((i, e), True):
                p[i, int(y) // 16, int(x) // 16] += self.sig[e]
        return p

    def frames(self):
        f = np.zeros((self.n, 240, 320, 3), np.uint8)
        f[:, 0, 0, 0] = np.arange(self.n)
        return f

    def __call__(self, frames):
        time.sleep(self.delay)
        sc, bx = np.zeros((len(frames), 4, 3), np.float32), np.zeros((len(frames), 4, 4), np.float32)
        for r, i in enumerate(frames[:, 0, 0, 0]):
            for p, (e, q) in enumerate(((1, 0), (7, 1))):
                if (int(i), e) in self.pos and self.show.get((int(i), e), True):
                    x, y = self.pos[(int(i), e)]
                    sc[r, p, q], bx[r, p] = 0.9, (x, y, 20, 30)
            sc[r, 3, 2], bx[r, 3] = 0.05, (100, 100, 20, 20)
        return sc, bx


def test_record_is_20_bytes_and_round_trips():
    assert REC.itemsize == 20 and len(FIELDS) == 11 and SLOTS == 8
    e = np.zeros((3, SLOTS, 11), np.float32)
    e[1, 2] = [7, 2, 151.5, 88.25, 20, 30, 1.5, -2.25, 345, 0.75, 1]
    r = pack(e)
    assert r.dtype == REC and r.shape == (3, SLOTS) and r.nbytes == 3 * 160
    assert np.allclose(unpack(r), e, atol=1e-2)
    assert roster({"entities": ROSTER + [{"id": 0, "phrase": "x", "kind": "enemy"}, {"id": 3, "phrase": "y", "kind": "boss"}]}) == ROSTER


def test_store_writes_entities_bin_with_the_ev_delay(tmp_path):
    n = 2
    L = Labels(n, FACT, torch.device("cpu"), ring=64, k=20)
    st = Store(tmp_path / "store", n, FACT)
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    for t in range(100):
        e = np.zeros((n, SLOTS, 11), np.float32)
        e[:, 0, :3] = [1, 1, t]
        e[1, 3, :3] = [7, 2, t + 1000]
        L.step(Shift(), tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.zeros(n, 9, dtype=torch.long), torch.tensor([t == 0] * n))
        st.step(L, tick=t, ent=None if t == 50 else e)
    st.close()
    raw = np.fromfile(tmp_path / "entities.bin", REC).reshape(-1, n, SLOTS)
    ent, tick = st.view("ent"), st.view("tick")
    assert (tmp_path / "entities.bin").stat().st_size == st.rows * n * 160 and ent.shape == (80, n, SLOTS) and (raw == ent).all()
    ok = tick[:, 0] != 50
    assert (ent["x"][ok, 0, 0] == tick[ok, 0]).all() and (ent["id"][ok, 1, 3] == 7).all() and (ent["x"][ok, 1, 3] == tick[ok, 1] + 1000).all()
    assert (ent["id"][~ok] == 0).all() and int((~ok).sum()) == 1


def test_reopening_an_old_store_pads_entities_with_empty_slots(tmp_path):
    n = 3
    st = Store(tmp_path / "store", n, FACT)
    for t in range(40):
        st.add(tok=np.zeros((n, 15, 20, 64)), foot=np.zeros((n, 5)), pad=np.zeros((n, 9)), y=np.zeros((n, 4, 2)), flag=np.zeros(n), count=np.zeros((n, 4)), tick=np.full(n, t))
    st.close()
    (tmp_path / "entities.bin").unlink()
    st = Store(tmp_path / "store", n, FACT)
    assert st.rows == 40 and st.view("ent").shape == (40, n, SLOTS) and (st.view("ent")["id"] == 0).all()
    st.close()


def run(world, ent, T, move):
    outs = []
    for t in range(T):
        move(t)
        outs.append(ent.step(world.frames(), world.patches().half()))
    return outs


def test_tracker_follows_a_mover_between_detections_and_drops_it_when_gone():
    w = World(2)
    ent = Entities(ROSTER, 2, "cpu", det=w, hz=2.5, sync=True, lost=20, dlost=3)

    def move(t):
        w.pos[(0, 1)] = (160, 200)
        w.pos[(0, 7)] = (40 + 8 * t, 120)
        w.pos[(1, 7)] = (300, 40)
        w.show[(0, 7)] = t < 25
    outs = run(w, ent, 24, move)
    e = outs[-1]
    assert e[0, 0, 0] == 1 and e[0, 0, 1] == 1 and abs(e[0, 0, 2] - 160) < 12 and e[0, 0, 10] == 1
    k = int(np.flatnonzero(e[0, :, 0] == 7)[0])
    assert k >= 1 and e[0, k, 1] == 2 and abs(e[0, k, 2] - (40 + 8 * 23)) < 16 and 4 < e[0, k, 6] < 12 and e[0, k, 8] >= 20 and e[0, k, 10] == 1
    assert abs(e[0, k, 4] - 20) < 1e-3 and abs(e[0, k, 5] - 30) < 1e-3
    trk = [o[0, k, 2] for o in outs[8:] if (o[0, :, 0] == 7).any()]
    assert len(trk) == 16 and np.max(np.abs(np.array(trk) - (40 + 8 * np.arange(8, 24)))) < 16
    assert (e[1, :, 0] == 7).sum() == 1 and (e[1, :, 0] == 1).sum() == 0 and (e[:, :, 0] == 9).sum() == 0
    gone = run(w, ent, 30, lambda t: move(25 + t))
    assert not (gone[-1][0, :, 0] == 7).any() and (gone[-1][0, :, 0] == 1).any() and (gone[-1][1, :, 0] == 7).any()
    age = ent.out()[1, :, 8].max()
    e = ent.step(w.frames(), w.patches().half(), done=np.array([True, False]))
    assert e[0, 0, 0] == 1 and e[0, 0, 8] == 0 and (e[0, 1:, 0] == 0).all() and e[1, :, 8].max() == age + 1


def test_async_detector_never_blocks_and_merges_late():
    w = World(4, delay=0.3)
    ent = Entities(ROSTER, 4, "cpu", det=w, hz=5, sync=False)
    w.pos.update({(i, 7): (100, 100) for i in range(4)})
    t0 = time.time()
    first = ent.step(w.frames(), w.patches().half())
    assert time.time() - t0 < 0.25 and (first[:, :, 0] == 0).all()
    while ent.fut is not None and not ent.fut[2].done():
        time.sleep(0.01)
    e = ent.step(w.frames(), w.patches().half())
    assert (e[:, :, 0] == 7).sum() == 4 and ent.stats["det_lag"] == 1 and ent.stats["det_batches"] == 1


def test_a_screen_fixed_detection_is_learned_as_hud_and_dropped_and_alts_take_the_max():
    w = World(3)
    ros = ROSTER[:2] + [{"id": 9, "phrase": "the pole", "kind": "object", "alts": ["a stick"]}]

    class Det(World):
        def __call__(self, frames):
            sc, bx = World.__call__(w, frames)
            sc = np.concatenate([sc, np.zeros_like(sc[..., :1])], -1)
            sc[:, 2, 3], bx[:, 2] = 0.8, (304, 12, 16, 16)
            return sc, bx
    ent = Entities(ros, 3, "cpu", det=Det(3), hz=5, sync=True)
    assert ent.qe.tolist() == [0, 1, 2, 2]
    rng = np.random.default_rng(1)
    seen = []
    for t in range(40):
        w.bg = torch.from_numpy(rng.normal(0, 1, (3, 15, 20, 64))).float()
        w.pos[(0, 7)] = (60 + 4 * t, 100)
        e = ent.step(w.frames(), w.patches().half())
        seen.append(((e[:, :, 0] == 9) & (e[:, :, 10] > 0)).any(1).sum())
    assert seen[0] == 3 and ent.stats["hud_9"] > 0 and (ent.hud[2] >= 3).sum() == 1 and (ent.hud[1] < 3).all()
    assert not (e[:, :, 0] == 9).any() and (e[0, :, 0] == 7).any()
