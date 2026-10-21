import json
import os

import numpy as np
import pytest
import torch

from couch.agent.motor import DEATH, ENTRY, EXIT, FADE, H, HIT, ARRIVE, Labels, Store
from couch.agent.play import outcome_log, outcomes

FACT = [25] + [2] * 8


class Shift:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:-1])


def live(root, n, T, marks=(), t0=0):
    L = Labels(n, FACT, torch.device("cpu"), ring=64, k=20)
    st = Store(root, n, FACT)
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    for t in range(t0, t0 + T):
        for i, at, back, bit in marks:
            if at == t:
                st.mark(i, back, bit)
        L.step(Shift(), tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.zeros(n, 9, dtype=torch.long), torch.tensor([t == t0] * n))
        st.step(L, tick=t)
    st.close()
    return st


def test_back_dated_bit_lands_in_its_row_and_clamps_at_H(tmp_path):
    st = live(tmp_path / "store", 2, 120, [(0, 50, 0, ENTRY), (1, 60, 7, DEATH), (0, 80, 500, EXIT)])
    ev, tick = st.view("ev"), st.view("tick")
    assert st.rows == 100 and ev.shape == (100, 2) and st.view("meter").min() == 255
    assert tick[np.flatnonzero(ev[:, 0] & ENTRY), 0].tolist() == [50]
    assert tick[np.flatnonzero(ev[:, 1] & DEATH), 1].tolist() == [53]
    assert tick[np.flatnonzero(ev[:, 0] & EXIT), 0].tolist() == [80 - H]
    assert st.clamps == 1 and int((ev > 0).sum()) == 3



def test_a_bit_older_than_H_is_written_into_its_row_on_disk(tmp_path):
    st = live(tmp_path / "store", 2, 160, [(1, 120, 45, DEATH), (0, 130, 21, HIT), (0, 140, 700, EXIT)])
    ev, tick = st.view("ev"), st.view("tick")
    assert tick[np.flatnonzero(ev[:, 1] & DEATH), 1].tolist() == [75]
    assert tick[np.flatnonzero(ev[:, 0] & HIT), 0].tolist() == [109]
    assert tick[np.flatnonzero(ev[:, 0] & EXIT), 0].tolist() == [140 - H]
    assert st.clamps == 1 and int((ev > 0).sum()) == 3


def test_live_death_is_dated_to_the_fade_onset_inside_the_course(tmp_path):
    class P:
        pass
    n, died, onset, castle, seen = 2, 1000, 1033, 1037, 1074
    p, run = P(), tmp_path
    p.exiting, p.faded, p.ended = np.full(n, -10 ** 9), np.full(n, -10 ** 9), []
    L = Labels(n, FACT, torch.device("cpu"), ring=64, k=20)
    st = Store(run / "store", n, FACT)
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    for t in range(900, 1200):
        if t == onset:
            p.faded[1] = t
        if t == seen:
            p.ended.append((1, "fade", t))
        outcome_log(run, st, outcomes(p, t))
        L.step(Shift(), tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.zeros(n, 9, dtype=torch.long), torch.tensor([t == 900] * n))
        st.step(L, tick=t)
    st.close()
    ev, tick = st.view("ev"), st.view("tick")
    rows = [json.loads(x) for x in open(run / "events.jsonl")]
    assert [(r["kind"], r["env"], r["tick"], r["seen"]) for r in rows] == [("death", 1, onset, seen)]
    assert tick[np.flatnonzero(ev[:, 1] & DEATH), 1].tolist() == [onset] and died < onset < castle and seen - H > castle
    assert st.clamps == 0 and int((ev > 0).sum()) == 1


def test_study_sees_a_death_written_into_a_row_it_already_read(tmp_path):
    from couch.agent.motor import Study
    n = 2
    L = Labels(n, FACT, torch.device("cpu"), ring=64, k=20)
    st = Store(tmp_path / "store", n, FACT)
    s = Study(torch.nn.Linear(1, 1), st, "cpu")
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    for t in range(200):
        if t == 120:
            s.refresh()
            assert s.rows == 100 and s.dead[-1].tolist() == [0, 0]
        if t == 130:
            st.mark(0, 45, DEATH)
        L.step(Shift(), tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.zeros(n, 9, dtype=torch.long), torch.tensor([t == 0] * n))
        st.step(L, tick=t)
    s.refresh()
    st.close()
    r = int(np.flatnonzero(st.view("ev")[:, 0] & DEATH)[0])
    assert st.view("tick")[r, 0] == 85 and s.rows == 180 and st.clamps == 0
    assert s.dead[r - 1].tolist() == [0, 0] and s.dead[r].tolist() == [1, 0] and s.dead[-1].tolist() == [1, 0]
    assert s.ep[r, 0] == s.ep[r - 1, 0] and s.ep[r + 1, 0] == s.ep[r, 0] + 1 and s.ep[-1, 1] == s.ep[r, 1]


def test_reopening_a_store_without_ev_keeps_every_row(tmp_path):
    root = tmp_path / "store"
    live(root, 3, 90)
    os.remove(root / "ev.bin")
    with open(root / "meter.bin", "r+b") as fh:
        fh.truncate(3 * 10)
    st = Store(root, 3, FACT)
    assert st.rows == 70 and st.view("ev").shape == (70, 3) and (st.view("ev") == 0).all() and (st.view("meter") == 255).all() and st.view("tok").shape[0] == 70
    st.close()


def fixture(root, n=4, lens=(300, 400), t0s=(0, 1000), deaths=(), extra=0):
    rng = np.random.default_rng(0)
    st = Store(root / "store", n, FACT)
    for li, R in enumerate(lens):
        for t in range(t0s[li], t0s[li] + R):
            ev = np.zeros(n, np.uint8)
            for b, dt in deaths:
                if dt == t:
                    ev[b] |= DEATH
            pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
            foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 3))], 1)
            st.add(tok=rng.integers(-60, 60, (n, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=np.zeros(n), count=np.zeros((n, 4)), tick=np.full(n, t), ev=ev)
    st.close()
    np.zeros((sum(lens) + 20 * len(lens) + extra, n, 2), np.uint8).tofile(root / "sense.bin")
    return root / "store"


def test_source_cuts_segments_after_a_death_and_labels_it(tmp_path):
    from couch.agent.crl import Source
    s = Source(fixture(tmp_path, deaths=[(1, 150)]))
    r = 150
    assert s.term[r, 1] and not s.term[r, 0] and not s.flag.any()
    assert s.seg[r, 1] == s.seg[r - 1, 1] and s.seg[r + 1, 1] == s.seg[r, 1] + 1 and s.seg[r + 1, 0] == s.seg[r, 0]
    assert s.stop[r, 1] and not s.stop[r - 1, 1]


def test_fade_near_own_exit_is_exit_otherwise_death():
    class P:
        pass
    p = P()
    p.exiting, p.faded = np.array([900, -10 ** 9, 0]), np.array([960, 990, 1000 - 7])
    p.ended = [(0, "fade", 1000), (1, "fade", 1000), (2, "enter", 1000), (2, "reset", 1000)]
    rows = outcomes(p, 1000)
    assert rows == [(0, "exit", EXIT | FADE, 1000, 0), (1, "death", DEATH | FADE, 1000, 10), (2, "entry", ENTRY, 1000, 0)] and p.ended == []
    p.exiting[0], p.ended = 849, [(0, "fade", 1000)]
    assert outcomes(p, 1000)[0][1:4] == ("death", DEATH | FADE, 1000) and outcomes(p, 1000) == []
    p.ended = [(1, "exit", 1000)]
    assert outcomes(p, 1000) == [(1, "exit", EXIT | FADE, 1000, 0)]

    class S:
        def died(self, i):
            return i == 0
    p.exiting[:], p.exiting[2], p.ended = 1000, -10 ** 9, [(0, "exit", 1000), (1, "fade", 1000), (2, "fade", 1100)]
    assert outcomes(p, 1100, S()) == [(0, "death", DEATH | FADE, 1100, 140), (1, "exit", EXIT | FADE, 1100, 0), (2, "fade", FADE, 1100, 0)]


def test_a_sense_lag_mismatch_is_skipped_and_logged(tmp_path, capsys):
    from couch.agent.crl import Source
    s = Source(fixture(tmp_path, extra=200))
    assert not s.sense and "LAG extra=200" in s.why and "skip" in capsys.readouterr().out


def test_backfill_aligns_chain_and_sense_events_to_their_rows(tmp_path):
    from couch.agent.sense import backfill
    n, lens, t0s = 3, (200, 300, 250), (0, 220, 600)
    root = tmp_path / "run"
    st = Store(root / "store", n, FACT)
    for R, t0 in zip(lens, t0s):
        for t in range(t0, t0 + R):
            st.add(tok=np.zeros((n, 15, 20, 64)), foot=np.zeros((n, 5)), pad=np.zeros((n, 9)), y=np.zeros((n, 4, 2)), flag=np.zeros(n), count=np.zeros((n, 4)), tick=np.full(n, t))
    st.close()
    sense = np.zeros((sum(lens) + 20 * 3, n, 2), np.uint8)
    sense[200 + 20 + 50, 2, 0] = 255
    sense[200 + 20 + 51, 2, 0] = 255
    sense[200 + 20 + 300 + 20 + 10, 0, 0] = 255
    sense.tofile(root / "sense.bin")
    ev = [("enter", 30, 0, {}), ("advance", 60, 0, {"why": "verified"}), ("advance", 70, 0, {"why": "timeout"}), ("leave", 120, 0, {"why": "fade"}), ("leave", 195, 1, {"why": "fade"}),
          ("enter", 300, 1, {}), ("leave", 400, 1, {"why": "reset"}), ("leave", 560, 2, {"why": "fade"}), ("enter", 840, 2, {})]
    with open(root / "chain.jsonl", "w") as fh:
        fh.write("not json\n")
        fh.writelines(json.dumps({"kind": k, "tick": t, "env": e} | kw) + "\n" for k, t, e, kw in ev)
    out, stats = backfill(root)
    tick = np.fromfile(root / "store" / "tick.bin", np.int64).reshape(-1, n)[:, 0]
    got = {(int(tick[r]), int(b), int(out[r, b])) for r, b in zip(*np.nonzero(out))}
    assert got == {(30, 0, ENTRY), (60, 0, ARRIVE), (120, 0, DEATH | FADE), (195, 1, DEATH | FADE), (300, 1, ENTRY), (840, 2, ENTRY), (220 + 50, 2, HIT), (600 + 10, 0, HIT)}
    assert stats["lost"] == 1 and stats["rows"] == 750


def test_a_verified_advance_is_a_milestone_row_that_the_twin_rolls(tmp_path):
    from types import SimpleNamespace
    from couch.agent.crl import Source
    from couch.agent.scorer import price
    root = fixture(tmp_path)
    with open(tmp_path / "chain.jsonl", "w") as fh:
        for t, env, why in ((200, 1, "verified"), (250, 2, "timeout"), (1100, 3, "verified")):
            fh.write(json.dumps({"kind": "advance", "tick": t, "env": env, "why": why}) + "\n")
    s = Source(root)
    assert s.ms[200, 1] == 1 and s.ms[250, 2] == 0 and s.ms[400, 3] == 1 and s.ms.sum() == 2 and s.sensed[3]
    assert s.count[3] == 2 and sorted(s.tm) == [100, 200]
    off = Source(root, arrive=False)
    assert off.ms.sum() == 0 and not off.sensed[3] and off.count[3] == 0
    sh = Source(root, shuffle=1)
    assert sh.ms.sum() == 2 and sh.sensed[3] and sh.ms[200, 1] + sh.ms[400, 3] < 2
    m = SimpleNamespace(p_dh=0.02, p_md=0.0, t_ms=float(np.median(s.tm)), events=[1, 1, 0, s.count[3]])
    P = price(m, np.array([300.0], np.float32))
    assert P[0, 3] == -30.0 * 150 / 10 and P[0, 1] == np.float32(300.0 * 0.02)
