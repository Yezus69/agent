import numpy as np

PRIORITY = [
    "HUD_FOLLOWUP",
    "LIVE_FORCED",
    "HUD_SCHEMA",
    "STRATEGY_ROOT",
    "CONTROLS",
    "POINT",
    "HUD_CHANGE",
    "HUD_READ",
    "VERIFY",
    "STRATEGY",
    "LIVE",
    "RETRO",
]
HUD = ("HUD_CHANGE", "HUD_READ", "HUD_FOLLOWUP")
HELD = ("HUD_CHANGE", "HUD_READ", "VERIFY")


def rank(job):
    if job.get("root_hud"):
        return 0.5
    if job["kind"] == "VERIFY" and job.get("forced", False):
        return 0.5
    if job["kind"] == "STRATEGY" and job.get("payload", {}).get("motor_plan"):
        return 0.75
    return PRIORITY.index("LIVE_FORCED" if job.get("forced", False) and job["kind"] == "LIVE" else job["kind"])


class Admission:
    def __init__(self, cfg_teacher, now):
        c, a = cfg_teacher, cfg_teacher["admission"]
        self.now = now
        self.live_min, self.live_max = c["live"]["interval_min_s"], c["live"]["interval_max_s"]
        self.factor, self.util_target, self.window = a["live_service_factor"], a["util_target"], a["util_window_s"]
        self.interleave_bootstrap = a.get("interleave_bootstrap", False)
        self.motor_strategy = (
            c.get("motor", {}).get("enabled", False) and c.get("motor", {}).get("strategy_interval_s", 0) > 0
        )
        self.raise_frac, self.drop_depth = a["raise_frac"], a["hud_queue_drop_depth"]
        self.strategy_every, self.strategy_window = c["strategy"]["every_s"], c["strategy"]["window_s"]
        self.hud_gap, self.verify_gap = 1 / c["hud_change_max_hz"], 1 / c["verify"]["max_per_s"]
        self.read_gap, self.elem_gap = 1 / c["hud_read"]["max_rate_per_s"], c["hud_read"]["coalesce_per_elem_s"]
        self.read_times, self.last_read = {}, -np.inf
        self.ema = c["self_mode"]["agreement_ema"]
        self.queue, self.samples, self.log, self.counts = [], {}, [], {}
        self.delta_live, self.raised, self.agree = float(self.live_min), 1.0, 0.0
        self.last_live = self.last_hud = self.last_verify = -np.inf
        self.root_done, self.over_since, self.under_since, self.last_trace = False, None, None, -np.inf
        self.strategy_win = self.skip_win = -1
        self.events, self.util_trace, self.delta_trace, self.skipped, self.windows = [], [], [], 0, set()

    def count(self, kind, what):
        d = self.counts.setdefault(kind, {})
        d[what] = d.get(what, 0) + 1

    def in_window(self, now):
        return now >= self.strategy_every and now % self.strategy_every < self.strategy_window

    def push(self, job):
        k, now = job["kind"], self.now()
        self.count(k, "pushed")
        if k == "HUD_CHANGE":
            depth = sum(j["kind"] == "HUD_CHANGE" for j in self.queue)
            if now - self.last_hud < self.hud_gap or depth > self.drop_depth:
                self.count(k, "dropped")
                return False
            self.last_hud = now
        if k == "HUD_READ":
            for old in self.queue:
                if old["kind"] == k and old["payload"]["slot"] == job["payload"]["slot"]:
                    self.count(k, "coalesced")
                    return True
        self.queue.append(job)
        return True

    def pop(self):
        now = self.now()
        win = self.in_window(now)
        if win:
            self.windows.add(int(now // self.strategy_every))
        queued = any(j["kind"] == "STRATEGY" for j in self.queue)
        reserved = any(j.get("payload", {}).get("motor_plan") for j in self.queue)
        hold = win and queued and not reserved and int(now // self.strategy_every) != self.strategy_win

        def priority(job):
            if job["kind"] == "VERIFY" and reserved:
                return 0.5
            if self.interleave_bootstrap and job["kind"] == "LIVE" and not job.get("forced", False):
                return PRIORITY.index("CONTROLS") - 0.5
            return rank(job)

        for job in sorted(self.queue, key=priority):
            k, forced = job["kind"], job.get("forced", False)
            if k == "STRATEGY" and self.motor_strategy and not job.get("payload", {}).get("motor_plan"):
                continue
            if hold and k in HELD and not (k == "VERIFY" and forced):
                continue
            if k == "STRATEGY" and not forced:
                if not win or (int(now // self.strategy_every) == self.strategy_win and not job.get("preempted")):
                    continue
                self.strategy_win = int(now // self.strategy_every)
            if k == "LIVE" and not forced:
                if not self.root_done or now < self.last_live + self.delta_live:
                    continue
                if win:
                    w = int(now // self.strategy_every)
                    if w != self.skip_win:
                        self.skip_win, self.skipped = w, self.skipped + 1
                        self.count(k, "skipped")
                    self.last_live = now
                    continue
            if k == "VERIFY" and now < self.last_verify + self.verify_gap:
                continue
            if k == "HUD_READ":
                slot = job["payload"]["slot"]
                if now < max(self.last_read + self.read_gap, self.read_times.get(slot, -np.inf) + self.elem_gap):
                    continue
                self.last_read = self.read_times[slot] = now
            self.queue.remove(job)
            self.count(k, "popped")
            if k == "LIVE":
                self.last_live = now
            if k == "VERIFY":
                self.last_verify = now
            if k == "STRATEGY_ROOT":
                self.root_done = True
            return job
        return None

    def preempts(self, new_job, in_flight):
        if in_flight is None or in_flight["kind"] not in ("RETRO", "STRATEGY"):
            return False
        if in_flight.get("payload", {}).get("motor_plan"):
            if new_job["kind"] != "VERIFY" and new_job["kind"] != "HUD_FOLLOWUP" and not new_job.get("root_hud"):
                return False
            self.count(in_flight["kind"], "preempted")
            return True
        if rank(new_job) > PRIORITY.index("LIVE_FORCED"):
            return False
        if not any(j is in_flight for j in self.queue):
            in_flight["preempted"] = True
            self.queue.append(in_flight)
        self.count(in_flight["kind"], "preempted")
        return True

    def record(self, kind, seconds):
        now = self.now()
        self.samples.setdefault(kind, []).append(float(seconds))
        self.log = [x for x in self.log if now - x[0] < self.window] + [(now, kind, float(seconds))]
        if kind == "LIVE":
            self._delta()

    def _p(self, kind, q):
        return float(np.percentile(self.samples[kind], q)) if self.samples.get(kind) else 0.0

    def _delta(self):
        a = self.live_min + (self.live_max - self.live_min) * self.agree**2
        base = max(min(a, self.live_max), self.factor * self._p("LIVE", 90))
        self.delta_live = min(base * self.raised, max(self.live_max, base))
        self.delta_trace.append((self.now(), self.delta_live))

    def agreement(self, cos):
        self.agree = self.ema * self.agree + (1 - self.ema) * float(cos)
        self._delta()

    def utilization(self):
        now = self.now()
        w = [(k, s) for t, k, s in self.log if now - t < self.window]
        hud = sum(s for k, s in w if k in HUD) / self.window
        ver = sum(s for k, s in w if k == "VERIFY") / self.window
        motor = sum(s for k, s in w if k == "CONTROL_REVIEW") / self.window
        return self._p("LIVE", 50) / self.delta_live + hud + ver + motor + self._p("STRATEGY", 50) / self.strategy_every

    def tick(self):
        now, u = self.now(), self.utilization()
        if now - self.last_trace >= 1:
            self.util_trace.append((now, u))
            self.last_trace = now
        if u <= self.util_target:
            self.over_since = None
            if self.under_since is None:
                self.under_since = now
            elif now - self.under_since >= self.window and self.raised > 1:
                self.raised = max(1.0, self.raised / (1 + self.raise_frac))
                self._delta()
                self.under_since = now
            return
        self.under_since = None
        if self.over_since is None:
            self.over_since = now
        elif now - self.over_since >= self.window:
            self.raised *= 1 + self.raise_frac
            self._delta()
            self.events.append(("raise", now))
            self.over_since = now

    def stats(self):
        return dict(
            service={k: dict(n=len(v), p50=self._p(k, 50), p90=self._p(k, 90)) for k, v in self.samples.items()},
            delta_live=self.delta_live,
            delta_trace=list(self.delta_trace),
            utilization=list(self.util_trace),
            events=list(self.events),
            counts={k: dict(v) for k, v in self.counts.items()},
            skipped_live=self.skipped,
            strategy_windows=sorted(self.windows),
            agreement=self.agree,
        )
