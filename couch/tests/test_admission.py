import numpy as np

from couch.configs import load
from couch.teacher.admission import PRIORITY, Admission, rank
from couch.teacher.guards import stale

CFG = load("sm64")["teacher"]
SERVICE = dict(
    LIVE=4.0, RETRO=3.0, HUD_CHANGE=0.4, HUD_FOLLOWUP=0.4, HUD_SCHEMA=0.4, VERIFY=1.5, STRATEGY=20.0, STRATEGY_ROOT=0.5
)


def test_bootstrap_interleave_keeps_live_cadence_and_urgent_priority():
    cfg = load("sm64")["teacher"]
    cfg["admission"]["interleave_bootstrap"] = True
    clock = [100.0]
    adm = Admission(cfg, lambda: clock[0])
    adm.root_done = True
    adm.push(dict(kind="CONTROLS", forced=True))
    adm.push(dict(kind="LIVE"))
    adm.push(dict(kind="HUD_FOLLOWUP"))
    assert adm.pop()["kind"] == "HUD_FOLLOWUP"
    assert adm.pop()["kind"] == "LIVE"
    adm.push(dict(kind="LIVE"))
    assert adm.pop()["kind"] == "CONTROLS"
    assert adm.pop() is None
    clock[0] += adm.delta_live
    assert adm.pop()["kind"] == "LIVE"


def test_default_bootstrap_priority_is_unchanged():
    adm = Admission(CFG, lambda: 100.0)
    adm.root_done = True
    adm.push(dict(kind="CONTROLS", forced=True))
    adm.push(dict(kind="LIVE"))
    assert adm.pop()["kind"] == "CONTROLS"


def job(kind, t, **kw):
    return dict(kind=kind, t=t, **kw)


def in_window(t):
    return t >= 600 and t % 600 < 30


class Sim:
    def __init__(self, pushes):
        self.clock, self.inflight, self.t0, self.log, self.dropped = 0.0, None, 0.0, [], []
        self.adm = Admission(CFG, lambda: self.clock)
        self.pushes = sorted(pushes, key=lambda p: p[0])

    def advance(self, until):
        while self.pushes and self.pushes[0][0] < until:
            t, j = self.pushes.pop(0)
            self.clock = t
            if not self.adm.push(j):
                self.dropped.append((t, j["kind"]))
            elif self.inflight is not None and self.adm.preempts(j, self.inflight):
                self.log.append((self.t0, self.inflight["kind"], self.inflight.get("forced", False), "aborted"))
                self.inflight = None
                return
        self.clock = until

    def run(self, end):
        while self.clock < end:
            for kind in ("LIVE", "STRATEGY", "RETRO"):
                if not any(j["kind"] == kind and not j.get("forced", False) for j in self.adm.queue):
                    self.adm.push(job(kind, self.clock))
            self.adm.tick()
            j = self.adm.pop()
            if j is None:
                self.advance(self.clock + 0.05)
                continue
            self.inflight, self.t0 = j, self.clock
            self.advance(self.t0 + SERVICE[j["kind"]])
            if self.inflight is None:
                continue
            self.inflight = None
            self.adm.record(j["kind"], self.clock - self.t0)
            self.log.append((self.t0, j["kind"], j.get("forced", False), "ok"))


def test_admission_control_with_strategy_window():
    hud = [(t, job("HUD_CHANGE", t)) for t in (5.5, 6.6, 7.7, 8.8, 100.0, 100.5)]
    hud += [(t, job("HUD_FOLLOWUP", t)) for t in (100.6, 100.7)]
    flood = [(1500 + 0.4 * i, job("HUD_FOLLOWUP", 1500 + 0.4 * i)) for i in range(325)]
    pushes = (
        hud
        + flood
        + [
            (5.0, job("LIVE", 5, forced=True)),
            (20.0, job("HUD_SCHEMA", 20)),
            (30.0, job("STRATEGY_ROOT", 30)),
            (300.0, job("VERIFY", 300)),
            (301.0, job("VERIFY", 301)),
            (306.0, job("VERIFY", 306)),
            (605.0, job("LIVE", 605, forced=True)),
        ]
    )
    sim = Sim(pushes)
    sim.run(1800)
    st = sim.adm.stats()
    print(f"\nadmission 30 min: {st['counts']} events {st['events']} delta {st['delta_live']:.3f}")
    assert sim.dropped == [(8.8, "HUD_CHANGE"), (100.5, "HUD_CHANGE")]
    assert st["counts"]["HUD_CHANGE"]["dropped"] == 2 and "dropped" not in st["counts"]["VERIFY"]
    assert st["counts"]["HUD_CHANGE"]["popped"] == 4 and st["counts"]["HUD_FOLLOWUP"]["popped"] == 327
    ver = [t for t, k, f, s_ in sim.log if k == "VERIFY"]
    assert len(ver) == 3 and ver[1] - ver[0] >= 5 and ver[2] - ver[1] >= 5
    live = [(t, f) for t, k, f, s in sim.log if k == "LIVE" and s == "ok"]
    sched = [t for t, f in live if not f]
    root = [t for t, k, f, s in sim.log if k == "STRATEGY_ROOT"]
    assert (5.0, True) in live and (605.0, True) in live and len(root) == 1 and 30 <= root[0] < 35
    assert sched[0] > root[0] and (np.diff(sched) >= 6 - 1e-9).all() and len(sched) > 200
    assert not any(in_window(t) for t in sched)
    strat = [(t, s) for t, k, f, s in sim.log if k == "STRATEGY"]
    assert all(in_window(t) for t, s in strat) and sum(s == "ok" for t, s in strat) == 2
    assert [s for t, s in strat if 600 <= t <= 605] == ["aborted"] and st["counts"]["STRATEGY"]["preempted"] == 1
    assert st["strategy_windows"] == [1, 2] and st["skipped_live"] >= 2
    retro = [t for t, k, f, s in sim.log if k == "RETRO" and s == "ok"]
    first = {w: min(t for t, s in strat if int(t // 600) == w) for w in (1, 2)}
    assert len(retro) > 50 and all(t >= first[int(t // 600)] for t in retro if in_window(t))
    trace = st["utilization"]
    assert max(u for t, u in trace if t < 1500) < 0.8 and max(u for t, u in trace if 1520 < t < 1630) > 0.8
    assert 0.6 < np.mean([u for t, u in trace if 100 < t < 1500]) < 0.8
    ev = [t for kind, t in st["events"] if kind == "raise"]
    assert len(ev) == 2 and 1560 <= ev[0] <= 1575 and 60 <= ev[1] - ev[0] <= 61 and ev[1] <= 1635
    raised = [d for t, d in st["delta_trace"] if 1630 <= t <= 1690]
    assert raised and all(abs(d - 6 * 1.25**2) < 1e-9 for d in raised) and abs(st["delta_live"] - 6) < 1e-9
    assert st["service"]["LIVE"]["p50"] == 4.0 and st["service"]["STRATEGY"]["p90"] == 20.0
    assert st["service"]["HUD_FOLLOWUP"]["n"] == 327 and st["delta_trace"][-1][1] == st["delta_live"]


def test_priority_and_root_gate():
    clock = [0.0]
    adm = Admission(CFG, lambda: clock[0])
    for k in ("RETRO", "LIVE", "STRATEGY", "VERIFY", "HUD_CHANGE", "POINT", "CONTROLS", "STRATEGY_ROOT", "HUD_SCHEMA"):
        assert adm.push(job(k, 0))
    assert adm.push(job("LIVE", 0, forced=True)) and adm.push(job("HUD_FOLLOWUP", 0))
    order = []
    while (j := adm.pop()) is not None:
        order.append((j["kind"], j.get("forced", False)))
    assert order == [
        ("HUD_FOLLOWUP", False),
        ("LIVE", True),
        ("HUD_SCHEMA", False),
        ("STRATEGY_ROOT", False),
        ("CONTROLS", False),
        ("POINT", False),
        ("HUD_CHANGE", False),
        ("VERIFY", False),
        ("RETRO", False),
    ]
    assert [j["kind"] for j in adm.queue] == ["LIVE", "STRATEGY"]
    clock[0] = 3.0
    assert adm.pop()["kind"] == "LIVE" and adm.pop() is None
    clock[0] = 100.0
    assert adm.pop() is None
    assert adm.push(job("STRATEGY", 100, forced=True)) and adm.pop()["kind"] == "STRATEGY"
    assert rank(job("LIVE", 0, forced=True)) == PRIORITY.index("LIVE_FORCED") and rank(job("RETRO", 0)) > rank(
        job("LIVE", 0)
    )
    assert not adm.preempts(job("LIVE", 0, forced=True), None)
    assert not adm.preempts(job("LIVE", 0, forced=True), job("LIVE", 0))
    assert not adm.preempts(job("HUD_CHANGE", 0), job("RETRO", 0))
    retro = job("RETRO", 0)
    assert adm.preempts(job("HUD_FOLLOWUP", 0), retro) and adm.queue[-1] is retro
    assert adm.preempts(job("LIVE", 0, forced=True), retro) and adm.queue.count(retro) == 1


def test_agreement_and_delta():
    clock = [0.0]
    adm = Admission(CFG, lambda: clock[0])
    assert adm.delta_live == 3
    for _ in range(5):
        adm.record("LIVE", 2.0)
    adm.agreement(0.0)
    assert adm.delta_live == 3
    for _ in range(60):
        adm.agreement(1.0)
    assert 29 < adm.delta_live <= 30
    for _ in range(5):
        adm.record("LIVE", 25.0)
    assert adm.delta_live == 37.5
    assert adm.utilization() == 13.5 / 37.5


def test_hud_read_coalescing_and_followup_priority():
    clock = [0.0]
    adm = Admission(CFG, lambda: clock[0])
    for t in (1, 2, 3):
        assert adm.push(job("HUD_READ", t, payload=dict(t=t, slot=0)))
    assert len(adm.queue) == 1 and adm.pop()["payload"]["t"] == 1
    adm.push(job("HUD_READ", 4, payload=dict(t=4, slot=1)))
    assert adm.pop() is None
    adm.push(job("HUD_FOLLOWUP", 4, payload=dict(t=4, slot=0)))
    assert adm.pop()["kind"] == "HUD_FOLLOWUP"
    clock[0] = 1 / CFG["hud_read"]["max_rate_per_s"]
    assert adm.pop()["payload"]["slot"] == 1


def test_late_live_tagging():
    w = CFG["live"]["stale_commit_window_s"]
    assert not stale(None, 100.0, w)
    assert not stale(100.0 - w + 1, 100.0, w)
    assert stale(100.0 - w, 100.0, w)
