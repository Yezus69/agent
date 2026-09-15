from collections import deque

from couch.memory.replay import REQUEST_KIND, VERIFY_REASON
from couch.teacher.guards import CAP_N, CAP_S, SOURCE
from couch.verifier.root import Root
from couch.verifier.typed import COUNTER, MENU, NODE, PLACE, STATE, TEACHER, Necessary, pre_region

DEATH_WINDOW_S, VERIFY_KIND = 5, REQUEST_KIND.index("VERIFY")


def args_of(s):
    node = s.get("node")
    args = (s.get("elem_name") or None, s.get("k") or None, None if node is None or node < 0 else int(node))
    return args + (int(s.get("target_track", 0)),) if s["type"] == STATE else args


class Verifier:
    def __init__(
        self,
        cfg,
        hz,
        ledger,
        hud_source,
        tracker,
        requests_table,
        verify_labels_table,
        rng,
        sidecar=lambda: {},
        kappa=None,
    ):
        self.hz, self.ledger, self.req, self.labels, self.rng = hz, ledger, requests_table, verify_labels_table, rng
        self.sidecar, self.kappa = sidecar, kappa
        self.need, self.root_ = (
            Necessary(cfg, hz, hud_source, tracker),
            Root(cfg["ledger"]["root"], hz, hud_source, ledger),
        )
        tv = cfg["teacher"]["verify"]
        self.review_gap = round(hz * tv.get("transition_review_s", 0))
        self.review_wait = round(hz * tv.get("transition_wait_s", 30))
        self.gap, self.min_gap, self.sample_p = (
            round(hz / tv["max_per_s"]),
            tv["min_gap_s"] * hz,
            tv["sample_code_verified_frac"],
        )
        self.psi_thr, self.prov = (
            cfg["teacher"]["guards"]["phi_trigger"],
            cfg["perception"]["life_lost"]["provisional_confirm_s"] * hz,
        )
        self.hist = deque(maxlen=cfg["ledger"]["crossing"]["pre_region_min"] * 60 * hz)
        self.cursor, self.pending, self.provisional, self.place_t, self.bar_fired = 0, [], [], [], False
        self.damage_seen = set()
        self.t, self.cur, self.teacher_on = -1, -1, False
        self.start(None, 0, -1, None)

    def start(self, inst, t, cur, f_window):
        self.inst, self.iid, self.t0, self.node0, self.f0 = (
            inst,
            -1 if inst is None else inst.instance_id,
            t,
            cur,
            f_window,
        )
        self.done, self.psi_prev, self.psi_sent, self.last_sent, self.block = False, None, False, -(10**9), (-1, -1)
        self.pending = []
        self.target_seen, self.last_claim, self.review_after = False, -1, t
        self.switch_sent = False
        self.need.start(None if inst is None else inst.success, t, cur, -1 if inst is None else inst.hops_at_start)

    def waiting(self, t):
        if not self.review_gap:
            return False
        expired = any(t - j["requested_t"] >= self.review_wait for j in self.pending)
        if expired:
            self.pending = [j for j in self.pending if t - j["requested_t"] < self.review_wait]
            self.review_after = max(self.review_after, t + self.review_gap)
        return self.inst is not None and not self.done and bool(self.pending)

    def before_switch(self, proposal, t, node_at):
        if self.waiting(t):
            return True
        if (
            not self.review_gap
            or not self.teacher_on
            or self.inst is None
            or self.done
            or self.switch_sent
            or self.inst.kind == "recover"
            or self.inst.success["type"] not in (PLACE, STATE, MENU, TEACHER)
            or t < self.review_after
            or t - self.last_sent < self.gap
        ):
            return False
        after = int(proposal["sent_frame_t"])
        if (
            int(proposal["tag_instance"]) != self.iid
            or int(proposal["source"]) != SOURCE.index("teacher")
            or proposal["stale"]
            or not self.t0 + self.min_gap <= after <= t
        ):
            return False
        self.switch_sent = True
        self.request("goal_switch", t, int(node_at(after)), after_t=after)
        return True

    def claims(self, rows, t, node_at):
        if (
            self.waiting(t)
            or not self.review_gap
            or t < self.review_after
            or not self.teacher_on
            or self.inst is None
            or self.done
        ):
            return
        if self.inst.success["type"] not in (PLACE, STATE, MENU, TEACHER) or t - self.last_sent < self.gap:
            return
        for r in reversed(rows):
            after = int(r["t_end"])
            if (
                int(r["instance"]) == self.iid
                and int(r["kind"]) == 1
                and int(r["end_state"]) == 3
                and self.t0 + self.min_gap <= after <= t
                and after > self.last_claim
            ):
                self.last_claim = after
                self.request("achieved", t, int(node_at(after)), after_t=after)
                return

    def check(self, inst, t, cur, new_node, nocontrol, ctrl, psi, hops, teacher_on, f_window=None):
        self.t, self.cur, self.teacher_on = t, cur, teacher_on
        self.hist.append(int(cur))
        if inst is None or self.done or inst.instance_id != self.iid:
            return None
        st, fired = inst.success["type"], self.need(t, cur, new_node, nocontrol, ctrl, hops)
        rising = self.psi_prev is not None and self.psi_prev < self.psi_thr <= psi
        self.psi_prev = psi
        self.target_seen |= self.need.tracker.area_hist[0, -1] > 0
        if self.waiting(t) or (self.review_gap and t < self.review_after):
            return None
        if (
            self.review_gap
            and teacher_on
            and st in (PLACE, TEACHER)
            and (self.target_seen or st == TEACHER)
            and (self.need.new or self.need.tracker.changed[0])
            and t - max(self.t0, self.last_sent) >= self.review_gap
        ):
            self.request("scene_change", t, cur)
            return None
        if st == TEACHER:
            if rising and not self.psi_sent and teacher_on and t - self.t0 >= self.min_gap:
                self.psi_sent = True
                self.request("psi_cross", t, cur)
            return None
        if not fired:
            return None
        if st in (COUNTER, NODE, MENU):
            ev = self.complete(t, cur, 0, 0)
            if st != MENU and teacher_on and self.rng.random() < self.sample_p:
                self.request("sample", t, cur)
            return ev
        if teacher_on:
            if t - self.last_sent >= self.gap and (t >= self.block[0] or cur != self.block[1]):
                self.request("necessary", t, cur)
            return None
        sc = self.sidecar()
        if self.kappa is not None and sc.get("kappa_validated") and f_window is not None and self.f0 is not None:
            if self.kappa(self.f0, f_window, inst.encoder_inputs, (t - self.t0) / self.hz) >= sc["tau_K"]:
                return self.complete(t, cur, 2, 0)
            return None
        return self.complete(t, cur, -1, 1)

    def request(self, reason, t, cur, after_t=None):
        inst = self.inst
        after_t = t if after_t is None else after_t
        self.req.append(
            t=t,
            kind=VERIFY_KIND,
            reason=VERIFY_REASON.index(reason),
            instance=inst.instance_id,
            before_t=self.t0,
            after_t=after_t,
            n_attempts=inst.n_attempts,
            shelved=0,
            text=str(inst.text).encode()[:120],
            evidence=str(inst.success.get("evidence") or "").encode()[:160],
        )
        self.last_sent = t
        self.pending.append(
            dict(after_t=after_t, requested_t=t, reason=reason, node=cur, pre=pre_region(self.hist, cur))
        )

    def resolve(self):
        self.waiting(self.t)
        out = None
        for r in self.labels.rows[self.cursor :]:
            self.cursor += 1
            after, ans = int(r["after_t"]), int(r["answer"])
            if self.inst is None or self.done or int(r["instance"]) != self.iid:
                continue
            if self.inst.success["type"] == TEACHER and not self.review_gap:
                if ans == 1 and after - int(r["before_t"]) >= self.min_gap:
                    out = self.complete(self.t, self.cur, 1, 0)
                continue
            if int(r["before_t"]) != self.t0 or after < self.t0 + self.min_gap:
                continue
            job = next(
                (
                    j
                    for j in self.pending
                    if j["after_t"] == after
                    and j["reason"] in ("necessary", "achieved", "scene_change", "psi_cross", "goal_switch")
                ),
                None,
            )
            if job is None:
                continue
            self.pending = [j for j in self.pending if j["after_t"] > after]
            if ans == 1:
                out = self.complete(self.t, job["node"], 1, 0, job["pre"])
            else:
                self.block = (self.t + self.gap, self.cur)
        return out

    def complete(self, t, node, confirmation, soft, pre=None):
        inst, st = self.inst, self.inst.success["type"]
        args = args_of(inst.success)
        capped = self.ledger.completions_since(inst.schema_id, args, t - CAP_S * self.hz) >= CAP_N
        paid = int(not soft and not capped)
        pre = (pre_region(self.hist, node) if pre is None else pre) if st == PLACE else ()
        row = self.ledger.completion(
            t,
            inst.instance_id,
            inst.schema_id,
            args,
            st,
            confirmation,
            soft,
            paid,
            node,
            inst.text,
            inst.e_g,
            pre_region=pre,
        )
        crossing = st == PLACE and not soft
        if crossing:
            self.ledger.crossing(t, inst.instance_id, self.node0, node, pre)
        if crossing:
            self.place_t.append(t)
        self.done = True
        return dict(
            kind="completion",
            t=t,
            instance=inst.instance_id,
            schema_id=inst.schema_id,
            args=args,
            success=st,
            confirmation=confirmation,
            soft=soft,
            paid=paid,
            capped=capped,
            node=node,
            crossing=crossing,
            row=row,
        )

    def root(self, t, slot, elem_name, before, after, node, source=0):
        if source == 0 or not self.teacher_on:
            self.root_.register(t, slot, elem_name, before, after, node, source=source)

    def lives_drop(self, t, slot, elem_name, before, after, node, source=0):
        self.root_.register(t, slot, elem_name, before, after, node, True, source)

    def root_followups(self, rows, source=0):
        return self.root_.followups(rows, self.t, source, self.teacher_on)

    def root_verify(self, rows, node_at):
        return self.root_.verify(rows, node_at)

    def life_lost(self, t, cur, bar_zero_ctrl_drop, teleport_after_nocontrol, menu_active):
        fired, self.bar_fired = self.bar_fired, bar_zero_ctrl_drop
        if bar_zero_ctrl_drop and not fired:
            self.ledger.life_lost(t, cur, 0)
            return dict(kind="life_lost", t=t, node=cur, provisional=0)
        if teleport_after_nocontrol and not menu_active and not self.place_near(t):
            self.ledger.life_lost(t, cur, 1)
            self.provisional.append((t, cur))
            return dict(kind="life_lost", t=t, node=cur, provisional=1)
        return None

    def place_near(self, t):
        return any(abs(tp - t) <= DEATH_WINDOW_S * self.hz for tp in self.place_t)

    def damage_labels(self, rows):
        out = []
        for r in rows:
            if r["damage"] < 0:
                continue
            for ev in self.ledger.events("life_lost"):
                t = int(ev["t"])
                if not ev["provisional"] or t in self.damage_seen or not r["t_start"] <= t <= r["t_end"]:
                    continue
                self.damage_seen.add(t)
                if r["damage"] != 2:
                    self.ledger.clear_life_lost(t)
                    self.provisional = [p for p in self.provisional if p[0] != t]
                    out.append(dict(kind="life_lost_cleared", t=t, node=ev["node"]))
        return out

    def provisional_due(self, t):
        out, keep = [], []
        for t0, node in self.provisional:
            if self.place_near(t0):
                self.ledger.clear_life_lost(t0)
                out.append(dict(kind="life_lost_cleared", t=t0, node=node))
            elif t - t0 >= self.prov:
                out.append(dict(kind="life_lost", t=t0, node=node, provisional=1, final=1))
            else:
                keep.append((t0, node))
        self.provisional = keep
        return out
