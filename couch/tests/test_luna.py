import json
from concurrent.futures import Future

import numpy as np

from couch.agent.chain import CHAIN
from couch.agent.verify import Bucket, Luna
from couch.tests.test_chain import make


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Client:
    weekly = 3

    def __init__(self):
        self.futs, self.metered, self.cool = [], 0, False

    def ask(self, text, frames, schema=None, key=None, timeout=None):
        f = Future()
        self.futs.append((key, text, f))
        return f

    def meter(self):
        self.metered += 1

    def cooling(self):
        return self.cool

    def close(self):
        pass


class Arrive:
    def __init__(self):
        self.asked, self.out = [], []

    def check(self, mid, stage, frame, intent):
        self.asked.append((mid, stage, intent))

    def verdicts(self):
        out, self.out = self.out, []
        return out


class Confirm:
    def __init__(self, ok=True):
        self.ok, self.asked, self.out, self.frames = ok, [], [], []

    def ask(self, kind, mid, body, tick, frame, text, schema=None):
        self.asked.append((kind, mid, body, tick, text))
        self.frames.append((frame, schema))
        return self.ok

    def verdicts(self, kinds):
        out, self.out = [v for v in self.out if v[1] in kinds], [v for v in self.out if v[1] not in kinds]
        return out


def test_bucket_burst_and_refill():
    c = Clock()
    b = Bucket(60, c)
    assert [b.take() for _ in range(11)] == [True] * 10 + [False]
    c.t = 1.0
    assert b.take() and not b.take()
    c.t = 100.0
    assert sum(b.take() for _ in range(20)) == 10
    c.t = 200.0
    assert sum(b.take(2) for _ in range(20)) == 8 and b.take() and b.take() and not b.take()
    c, b = Clock(), Bucket(9, Clock())
    assert b.size == 3 and b.take(1) and b.take(1) and not b.take(1) and b.take() and not b.take()


def test_luna_skip_timeout_and_log(tmp_path):
    c, cl = Clock(), Client()
    lu = Luna(tmp_path, cap=30, flight=2, timeout=20.0, client=cl, clock=c, every=600.0)
    frame = np.zeros((4, 4, 3), np.uint8)
    assert lu.ask("arrive", "0:1:5", 0, 5, frame, "q") and lu.ask("near", "1:2:5", 1, 5, frame, "q")
    assert not lu.ask("ontop", "2:2:5", 2, 5, frame, "q")
    off = Luna(tmp_path / "off", client=Client(), clock=c, kinds=("arrive",)) if (tmp_path / "off").mkdir() is None else None
    assert not off.ask("near", "9:0:1", 9, 1, frame, "q") and not (tmp_path / "off" / "events.jsonl").exists() and off.ask("arrive", "9:0:1", 9, 1, frame, "q")
    assert lu.busy("near", 1) and not lu.busy("near", 0) and not lu.busy("arrive", 1)
    cl.futs[0][2].set_result({"yes": True})
    assert lu.verdicts(("near",)) == [] and lu.verdicts(("arrive",)) == [("0:1:5", "arrive", True)]
    lu.bucket.level = 0
    assert not lu.ask("arrive", "3:0:6", 3, 6, frame, "q")
    c.t = 21.0
    assert lu.verdicts(("near",)) == []
    c.t = 22.5
    assert lu.verdicts(("near", "arrive")) == [("1:2:5", "near", None)]
    cl.cool, c.t = True, 200.0
    assert not lu.ask("arrive", "4:0:7", 4, 7, frame, "q")
    cl.cool = False
    ev = [json.loads(l) for l in open(tmp_path / "events.jsonl")]
    assert [(e["kind"], e["check"], e["why"]) for e in ev] == [("luna_skip", "ontop", "flight"), ("luna_skip", "arrive", "cap"), ("luna_skip", "arrive", "cool")]
    rows = [json.loads(l) for l in open(tmp_path / "luna.jsonl")]
    assert [(r["kind"], r["verdict"], r["env"], r["tick"]) for r in rows] == [("arrive", True, 0, 5), ("near", None, 1, 5)] and rows[1]["secs"] == 22.5
    st = lu.stats()
    assert (st["luna_asks"], st["luna_yes"], st["luna_none"], st["luna_skip"], st["s2_weekly"]) == (2, 1, 1, 3, 3)
    c.t = 700.0
    lu.stats()
    import time
    time.sleep(0.05)
    assert cl.metered == 1


def setup(tmp, luna=None, program0=False, near=0):
    ptr = make(tmp, n=1, program0=program0)
    ptr.arrive, ptr.luna, ptr.near = Arrive(), luna, near
    ptr.inside[0], ptr.k[0], ptr.owner[0], ptr.frames = True, 0, CHAIN, np.zeros((1, 240, 320, 3), np.uint8)
    return ptr


def at(ptr, t):
    ptr.tick = t
    ptr.arrived()


def test_arrival_confirmed_by_luna(tmp_path):
    lu = Confirm()
    ptr = setup(tmp_path, lu)
    at(ptr, 0)
    mid = ptr.arrive.asked[-1][0]
    assert ptr.arrive.asked == [(mid, 0, ptr.wps[0]["arms"][0])] and mid in ptr.shots
    ptr.arrive.out = [(mid, 0, True)]
    at(ptr, 3)
    assert lu.asked[0][:4] == ("arrive", mid, 0, 3) and ptr.wps[0]["arms"][0] in lu.asked[0][4] and ptr.confirm[0] == (0, 10 ** 18) and not ptr.shots
    at(ptr, 30)
    assert len(ptr.arrive.asked) == 1 and ptr.k[0] == 0
    lu.out = [(mid, "arrive", True)]
    at(ptr, 31)
    assert ptr.k[0] == 1 and 0 not in ptr.confirm and len(ptr.arrive.asked) == 1


def test_luna_no_blocks_and_none_falls_back_to_qwen(tmp_path):
    lu = Confirm()
    ptr = setup(tmp_path, lu)
    at(ptr, 0)
    mid = ptr.arrive.asked[-1][0]
    ptr.arrive.out = [(mid, 0, True)]
    at(ptr, 1)
    lu.out = [(mid, "arrive", False)]
    at(ptr, 2)
    assert ptr.k[0] == 0 and 0 not in ptr.confirm
    at(ptr, 30)
    mid = ptr.arrive.asked[-1][0]
    ptr.arrive.out = [(mid, 0, True)]
    at(ptr, 31)
    lu.out = [(mid, "arrive", None)]
    at(ptr, 40)
    k = int(mid.split(":")[1])
    assert ptr.arrive.asked[-1][:2] == (f"0:{k}:40:w{k}", 1) and len(lu.asked) == 2
    ptr.arrive.out = [(f"0:{k}:40:w{k}", 1, True)]
    at(ptr, 41)
    assert ptr.k[0] == k + 1


def test_luna_skip_and_none_mode_keep_qwen_second_look(tmp_path):
    for lu in (Confirm(ok=False), None):
        ptr = setup(tmp_path / str(lu is None), lu) if (tmp_path / str(lu is None)).mkdir() is None else None
        at(ptr, 0)
        mid = ptr.arrive.asked[-1][0]
        ptr.arrive.out = [(mid, 0, True)]
        at(ptr, 2)
        assert ptr.confirm[0] == (0, 12)
        at(ptr, 12)
        assert ptr.arrive.asked[-1][:2] == ("0:0:12:w0", 1)
        ptr.arrive.out = [("0:0:12:w0", 1, True)]
        at(ptr, 13)
        assert ptr.k[0] == 1 and not ptr.shots


def test_near_hold_starts_at_once_and_luna_no_releases_and_mutes(tmp_path):
    lu = Confirm()
    ptr = setup(tmp_path, lu, program0=True, near=5)
    at(ptr, 5)
    assert ptr.arrive.asked[-1] == ("0:0:5:w0", 2, ptr.wps[0]["arms"][0])
    ptr.arrive.out = [("0:0:5:w0", 2, True)]
    at(ptr, 7)
    assert ptr.nearby()[0] and lu.asked[-1][:2] == ("near", "0:0:5:w0") and ptr.nq[0]
    at(ptr, 10)
    ptr.arrive.out = [("0:0:10:w0", 2, True)]
    at(ptr, 12)
    assert len(lu.asked) == 1 and ptr.close[0] == 10
    lu.out = [("0:0:5:w0", "near", False)]
    at(ptr, 14)
    assert not ptr.nearby()[0] and ptr.mute[0] == 114 and not ptr.nq[0]
    n = len(ptr.arrive.asked)
    for t in range(15, 114):
        at(ptr, t)
    assert len(ptr.arrive.asked) == n
    ptr.arrive.out = [("0:0:10:w0", 2, True)]
    at(ptr, 114)
    assert not ptr.nearby()[0]
    at(ptr, 115)
    ptr.arrive.out = [("0:0:115:w0", 2, True)]
    at(ptr, 116)
    assert ptr.nearby()[0] and len(lu.asked) == 2
    lu.out = [("0:0:115:w0", "near", True)]
    at(ptr, 117)
    assert ptr.held[0] and ptr.nearby()[0]
    at(ptr, 120)
    ptr.arrive.out = [("0:0:120:w0", 2, True)]
    at(ptr, 121)
    assert len(lu.asked) == 2 and ptr.close[0] == 120
    at(ptr, 160)
    assert not ptr.held[0] and not ptr.nearby()[0]


def test_near_skip_keeps_qwen_hold_without_reasking(tmp_path):
    lu = Confirm(ok=False)
    ptr = setup(tmp_path, lu, program0=True, near=5)
    at(ptr, 5)
    ptr.arrive.out = [("0:0:5:w0", 2, True)]
    at(ptr, 6)
    assert ptr.nearby()[0] and ptr.held[0] and len(lu.asked) == 1
    at(ptr, 10)
    ptr.arrive.out = [("0:0:10:w0", 2, True)]
    at(ptr, 11)
    assert len(lu.asked) == 1 and ptr.nearby()[0]


def test_arrival_asks_two_frames_with_expect_and_partly_brakes_without_advancing(tmp_path):
    from couch.agent.player import ANSWER
    from couch.agent.verify import PARTLY, answer, word
    assert [answer({"answer": a}) for a in ("yes", "partly", "no", "maybe")] == [True, PARTLY, False, None] and answer({"yes": False}) is False and answer(None) is None
    assert [word(v) for v in (True, PARTLY, False, None)] == ["yes", "partly", "no", "none"]
    lu = Confirm()
    ptr = setup(tmp_path, lu)
    for t in range(31):
        ptr.frames = np.full((1, 240, 320, 3), t, np.uint8)
        at(ptr, t)
    mid = ptr.arrive.asked[-1][0]
    k = int(mid.split(":")[1])
    ptr.arrive.out = [(mid, 0, True)]
    at(ptr, 31)
    (fr, schema), text = lu.frames[-1], lu.asked[-1][4]
    assert schema == ANSWER and [int(f[0, 0, 0]) for f in fr] == [20, 30] and ptr.wps[k]["expect"] in text and ptr.wps[k]["arms"][0] in text and "second frame" in text
    lu.out = [(mid, "arrive", PARTLY)]
    at(ptr, 33)
    assert ptr.k[0] == 0 and 0 not in ptr.confirm and ptr.nearby()[0] and ptr.counts["luna_arrive_partly"] == 1
    at(ptr, 63)
    assert ptr.nearby()[0]
    at(ptr, 64)
    assert not ptr.nearby()[0] and ptr.k[0] == 0


def test_effect_goes_to_its_own_judge_outside_the_bucket(tmp_path):
    c, cl, fx = Clock(), Client(), Client()
    fx.model = "strong"
    lu = Luna(tmp_path, cap=9, flight=1, timeout=20.0, client=cl, clock=c, fx=fx, fx_flight=2, fx_timeout=90.0)
    frame = np.zeros((4, 4, 3), np.uint8)
    lu.bucket.level = 0
    assert lu.ask("effect", "0:e:5:w", 0, 5, [frame] * 3, "q") and lu.ask("effect", "1:e:5:w", 1, 5, [frame] * 3, "q") and not lu.ask("effect", "2:e:5:w", 2, 5, [frame] * 3, "q")
    assert len(fx.futs) == 2 and not cl.futs and not lu.ask("arrive", "3:0:5", 3, 5, frame, "q")
    lu.bucket.level = 3
    assert lu.ask("arrive", "3:0:5", 3, 5, frame, "q") and len(cl.futs) == 1
    c.t = 30.0
    assert lu.verdicts(("arrive",)) == [("3:0:5", "arrive", None)] and lu.verdicts(("effect",)) == []
    fx.futs[0][2].set_result({"seen": "s", "yes": True})
    assert lu.verdicts(("effect",)) == [("0:e:5:w", "effect", True)]
    c.t = 93.0
    assert lu.verdicts(("effect",)) == [("1:e:5:w", "effect", None)]
    rows = [json.loads(l) for l in open(tmp_path / "luna.jsonl")]
    assert [r["by"] for r in rows] == [None, "strong", "strong"]
    st = lu.stats()
    assert (st["luna_asks"], st["luna_fx_asks"], st["fx_p50"]) == (1, 2, 61.5)
