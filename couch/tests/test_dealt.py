import json
import os
import time
from concurrent.futures import Future

import cv2
import numpy as np
import torch

from couch.agent.motor import DEALT, DEATH, H, HIT, MILESTONE, Labels, Store
from couch.agent.play import outcome_log
from couch.agent.sense import Dealt, Hurt, Danger, Pulse, Sense
from couch.agent.verify import Verifier, decide, schema

FACT = [25] + [2] * 8


class Shift:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:-1])


def run(root, n, T, rows=()):
    L = Labels(n, FACT, torch.device("cpu"), ring=64, k=20)
    st = Store(root / "store", n, FACT)
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    for t in range(T):
        outcome_log(root, st, [r[1:] for r in rows if r[0] == t])
        L.step(Shift(), tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1), torch.zeros(n, 9, dtype=torch.long), torch.tensor([t == 0] * n))
        st.step(L, tick=t)
    st.close()
    return st


def test_dealt_goes_to_ev_and_a_late_milestone_to_its_own_row_in_ms(tmp_path):
    st = run(tmp_path, 2, 900, [(100, 1, "dealt", DEALT, 100, 0), (120, 0, "hit", HIT, 120, 0), (800, 0, "milestone", MILESTONE, 800, 700)])
    ev, ms, tick = st.view("ev"), st.view("ms"), st.view("tick")
    assert tick[np.flatnonzero(ev[:, 1] & DEALT), 1].tolist() == [100]
    assert tick[np.flatnonzero(ev[:, 0] & HIT), 0].tolist() == [120]
    assert tick[np.flatnonzero(ms[:, 0] & MILESTONE), 0].tolist() == [100] and int(ms.sum()) == 1 and int((ev > 0).sum()) == 2
    kinds = [json.loads(x)["kind"] for x in open(tmp_path / "events.jsonl")]
    assert kinds == ["dealt", "hit", "milestone"] and st.clamps == 0


def test_reopening_a_store_written_before_ms_keeps_every_row(tmp_path):
    run(tmp_path, 3, 90)
    os.remove(tmp_path / "store" / "ms.bin")
    st = Store(tmp_path / "store", 3, FACT)
    assert st.rows == 70 and st.view("ms").shape == (70, 3) and (st.view("ms") == 0).all() and st.view("tok").shape[0] == 70
    st.close()


def test_pulse_fires_once_per_run_with_refractory_and_never_on_dark_pairs():
    pu = Pulse(2, 0.5, k=2, refr=20)
    p = np.zeros((60, 2), np.float32)
    p[5:12, 0] = 0.9
    p[15:18, 0] = 0.9
    p[40:45, 0] = 0.9
    p[5:12, 1] = 0.9
    ok = np.ones((60, 2), bool)
    ok[:, 1] = False
    fired = np.stack([pu.step(p[t], ok[t]) for t in range(60)])
    assert np.flatnonzero(fired[:, 0]).tolist() == [6, 41] and not fired[:, 1].any()


class Fixed(Dealt):
    def logit(self, fa, fb):
        return (fb - fa).abs().mean(1) * 1e3 - 1


def test_sense_marks_dealt_when_the_pair_detector_fires_and_not_after_a_reset():
    n = 2
    s = Sense(Hurt(classes=8).eval(), Danger().eval(), n, "cpu", dealer=Fixed(gap=3).eval())
    tok3, foot3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(n, 3, 5)
    rng = np.random.default_rng(0)
    base = torch.from_numpy(rng.integers(40, 200, (240, 320, 3)).astype(np.uint8))
    out = []
    for t in range(30):
        fr = base[None].repeat(n, 1, 1, 1).clone()
        if t >= 12:
            fr[0, :120] = 255 - fr[0, :120]
        if t == 12:
            fr[1, :120] = 255 - fr[1, :120]
        d = torch.tensor([False, t == 12])
        bits, _ = s.step(fr, tok3, foot3, d)
        out.append(((bits & DEALT) > 0).copy())
        assert s.dealt(0) == bool(out[-1][0])
    out = np.array(out)
    assert np.flatnonzero(out[:, 0]).tolist() == [13] and not out[:, 1].any() and s.dealts == 1


def test_milestone_decision_needs_the_event_and_no_death():
    good = {"observations": [], "event": "boss thrown", "happened": "yes", "died": "no", "evidence_frames": [3], "continuity": "continuous", "verdict": "success", "reason": "thrown"}
    assert decide("milestone", good, [1, 2, 3])[0] == "achieved"
    assert decide("milestone", good | {"died": "yes"}, [1, 2, 3])[0] == "failed"
    assert decide("milestone", good | {"happened": "unclear", "verdict": "unresolved"}, [1, 2, 3])[0] == "abstain"
    assert decide("milestone", good | {"continuity": "reset"}, [1, 2, 3])[0] == "abstain"
    assert set(schema(5, "milestone")["required"]) >= {"event", "happened", "died", "verdict"}


class Client:
    weekly = 1

    def __init__(self, ins):
        self.ins, self.asked = ins, []

    def ask(self, text, frames, **kw):
        self.asked.append((text, len(frames)))
        f = Future()
        f.set_result({"observations": [""] * len(frames), "event": "x", "happened": "yes", "died": "no", "evidence_frames": [2], "continuity": "continuous", "verdict": "success", "reason": "seen"})
        return f

    def meter(self):
        return 1

    def close(self):
        pass


def test_a_milestone_claim_is_judged_by_its_own_prompt_end_to_end(tmp_path):
    made = {}
    v = Verifier(tmp_path, 1, client=lambda ins, k: made.setdefault(ins[:40], Client(ins)))
    jpg = cv2.imencode(".jpg", np.full((24, 32, 3), 90, np.uint8))[1].tobytes()
    cid = v.claim(0, 100, "milestone", "defeat the boss", "")
    for t in range(40, 140):
        v.feed(t, [jpg])
    for _ in range(100):
        r = v.results()
        if r:
            break
        time.sleep(0.02)
    v.close()
    (c, i, kind, out, info), = r
    asked = [m for m in made.values() if m.asked]
    assert (c, i, kind, out) == (cid, 0, "milestone", "achieved") and info["tick"] == 100 and len(asked) == 1 and asked[0].ins.startswith("You are verifying one claimed goal event")
    assert "defeat the boss" in asked[0].asked[0][0]


def test_luna_batches_pairs_resumes_from_its_log_and_keeps_answers_in_order(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    import sense_label as L
    import couch.agent.s2 as s2

    class Fake:
        weekly, calls = 3, []

        def __init__(self, **kw):
            pass

        def meter(self):
            return 3

        def ask(self, text, frames, schema=None, **kw):
            k = len(frames) // 2
            Fake.calls.append(k)
            f = Future()
            f.set_result({"pairs": [{"pair": j + 1, "thing": "t", "change": "c", "dealt": "yes" if frames[2 * j][0, 0, 0] else "no"} for j in range(k)]})
            return f

        def close(self):
            pass
    monkeypatch.setattr(s2, "S2", Fake)
    im = lambda v: np.full((4, 4, 3), v, np.uint8)
    pairs = [(f"k{i}", im(i % 2), im(0)) for i in range(11)]
    log = tmp_path / "l.jsonl"
    L.luna(pairs[:5], str(log), k=4, per_min=1e9)
    r = L.luna(pairs, str(log), k=4, per_min=1e9)
    assert Fake.calls == [4, 1, 4, 2] and len(r) == 11 and all(r[f"k{i}"]["dealt"] == ("yes" if i % 2 else "no") for i in range(11))
