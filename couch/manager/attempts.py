import time
from dataclasses import dataclass

import numpy as np

from couch.manager import candidates as cd
from couch.manager.scoring import p_intent, pick, scores
from couch.memory.replay import LIVE_REASON, REQUEST_KIND
from couch.teacher.guards import OUTCOME, TYPE, menu_rejected, repeat_goal, same_criterion, same_goal

SUCCESS, TIMEOUT, DEATH, SUPERSEDED, RESET, UNCONFIRMED = (OUTCOME.index(o) for o in OUTCOME)
LIVE, MENU = REQUEST_KIND.index("LIVE"), TYPE.index("menu")
CAP_SHELVE_S = 3600


@dataclass
class Instance:
    instance_id: int
    proposal_id: int
    schema_id: int
    text: str
    e_g: np.ndarray
    family: int
    type: int
    success: dict
    targets: list
    hazards: list
    target_node: int
    parent: int
    preconditions: list
    macro: list | None
    ttl_s: float
    justification: str
    source: int
    hops_at_start: int
    target_source: int
    stale: int
    encoder_inputs: np.ndarray
    t_start: int
    node_start: int
    n_attempts: int
    row: int
    kind: str
    args: tuple
    frontier_rank: float
    macro_run: int
    age_ticks: int = 0
    wall_start: float = 0.0
    menu_verified: bool = False


class Manager:
    def __init__(
        self, cfg, hz, topomap, ledger, replay, attempts_table, requests_table, rng, recover_e_g, schemas=None
    ):
        self.cfg, self.hz, self.map, self.ledger, self.replay = cfg["manager"], hz, topomap, ledger, replay
        self.mcfg, self.guards = cfg["map"], cfg["teacher"]["guards"]
        self.table, self.requests, self.rng, self.schemas = attempts_table, requests_table, rng, schemas
        self.active = self.teacher = self.queued = self.e_g_hat = None
        self.shelved, self.attempts, self.history = {}, {}, []
        self.next_id, self.n_contracts, self.prev_row = 1, 0, -1
        self.reset_t = -1
        self.full_contract = cfg["teacher"].get("live_full_contract", False)
        self.lambda_prior, self.lambda_self = self.cfg["lambda_prior"]["start"], self.cfg["lambda_self"]["before"]
        self.S_H, self.births_per_min, self.teacher_on = self.cfg["S_H_init"], 0.0, True
        self.nocontrol_ticks, self.armed, self.kept = 0, False, None
        self.validation, self.recover_e_g = {}, np.asarray(recover_e_g, np.float32)
        self.recover_step, self.recover_expiries, self.recover_until = 0, [], 0.0
        self.recover_stuck_long = self.menu_blocked = False
        self.self_cfg, self.agreement, self.self_mode = cfg["teacher"]["self_mode"], [], False
        self.self_audit, self.self_regressed, self.self_mode_until = 0, 0, 0

    def sidecar(self, d):
        self.lambda_prior = float(d.get("lambda_prior", self.lambda_prior))
        self.S_H = float(d.get("S_H", self.S_H))
        self.validation.update(
            {
                k: d[k]
                for k in ("intent_cos", "intent_switches", "contract_type_acc", "contract_success_acc", "grounder_iou")
                if k in d
            }
        )

    def strategy(self, js, t, cur, ledger_flags):
        for sid, args, until in js.get("shelved", []):
            key = (int(sid), tuple(args))
            self.shelved[key] = max(self.shelved.get(key, -1), int(until))
        a = self.active
        if a is None or a.kind == "recover" or not self.is_shelved(a, t):
            return False
        self.close(SUPERSEDED, t, cur, ledger_flags)
        self.request(t, "proposal", a, 0, True)
        return True

    def autonomy(self, t, disagreement, state=None):
        cfg = self.self_cfg
        if state is not None:
            self.agreement = state["agreement"][-cfg["n_queries"] :]
            for seq, _, progress in state["audits"]:
                if seq <= self.self_audit:
                    continue
                self.self_audit = seq
                if self.self_mode:
                    self.self_regressed = self.self_regressed + 1 if progress == "regressed" else 0
                    if self.self_regressed >= cfg["exit_on_regressed"]:
                        self.self_mode, self.self_regressed = False, 0
                        self.self_mode_until = t + cfg["exit_min"] * 60 * self.hz
        if not self.self_mode and t >= self.self_mode_until:
            self.self_mode = bool(
                len(self.agreement) == cfg["n_queries"]
                and all(a > cfg["agreement"] for a in self.agreement)
                and self.validation.get("grounder_iou", 0) > cfg["grounder_iou_min"]
                and disagreement < cfg["critic_disagreement"]
            )
        self.lambda_self = self.cfg["lambda_self"]["after" if self.self_mode else "before"]

    def pair(self, c):
        return (c.schema_id, c.args)

    def is_shelved(self, c, t):
        return self.shelved.get(self.pair(c), -1) > t

    def proposals(self, rows, tracked=None):
        new = rows[self.n_contracts :]
        self.n_contracts = len(rows)
        new = new[new["sent_frame_t"] >= self.reset_t]
        if not len(new):
            return False
        c, a = cd.from_row(new[-1]), self.active
        s = c.success
        if c.type == MENU and self.menu_blocked and not (c.menu_verified and c.source == cd.TEACHER and not c.stale):
            return False
        if (self.full_contract and repeat_goal(c.text, c.type, s["type"], c.args, a, s.get("evidence"))) or same_goal(
            s["type"],
            c.target_node,
            s["elem_name"],
            s["k"],
            [x["box"] for x in c.targets],
            a,
            tracked,
            s.get("evidence"),
        ):
            self.kept = c
            return False
        if (
            self.queued is not None
            and self.pair(self.queued) == self.pair(c)
            and (s["type"] != cd.TEACHER_VERIFY or same_criterion(s.get("evidence"), self.queued))
        ):
            return False
        self.teacher = c
        return a is not None and a.source == cd.TEACHER

    def candidates(self, t, cur, student=None, recover_armed=False, births_per_min=0.0):
        self.births_per_min, fr = births_per_min, self.mcfg["frontier"]
        d = self.map.dist_from(cur)
        out = []
        if self.teacher is not None and not self.is_shelved(self.teacher, t):
            n = self.teacher.target_node
            self.teacher.hops = int(d[n]) if 0 <= n < len(d) else -1
            out.append(self.teacher)
        if student is not None and cd.eligible(self.validation, self.cfg["student_eligibility"]):
            self.e_g_hat = cd.unit(student["intent_next"])
            done = self.ledger.done_for_guards(cur, self.map.hops) if self.ledger is not None else []
            out += cd.student_cands(
                student,
                self.map,
                cur,
                self.schemas,
                self.teacher_on,
                done,
                self.cfg["self_proposals"],
                self.cfg["self_ttl"],
                self.map.hops,
                self.validation.get("grounder_iou", 0) > self.cfg["student_eligibility"]["grounder_iou_min"],
            )
        for i, rank in self.map.frontier(cur, t, d)[: self.cfg["frontier"]]:
            out.append(cd.place(i, self.map.views[i, 0], "frontier", int(d[i]), fr["ttl_s"], rank))
        for i in self.map.returns(cur, t, d)[: self.cfg["return"]]:
            out.append(cd.place(i, self.map.views[i, 0], "return", int(d[i]), self.mcfg["return_goals"]["ttl_s"]))
        if (recover_armed or self.armed) and not (self.active is not None and self.active.kind == "recover"):
            c = cd.recover(self.recover_e_g)
            c.ttl_s = self.cfg["recover"]["ttl_s"]
            out.append(c)
        out = [
            c
            for c in out
            if (c.kind == "recover" or not self.is_shelved(c, t))
            and not (
                c.type == MENU
                and self.menu_blocked
                and c.kind != "recover"
                and not (c.menu_verified and c.source == cd.TEACHER and not c.stale)
            )
            and (c.family != cd.PLACE or c.hops >= 2)
        ]
        if self.active is not None:
            out.append(cd.keep(self.active))
        assert len(out) <= self.cfg["max_candidates"]
        return out

    def decide(self, t, cur, cands, score, at_boundary):
        if self.queued is not None and self.active is None:
            q, self.queued = self.queued, None
            if self.is_shelved(q, t) or (q.family == cd.PLACE and self.map.hops(cur, q.target_node) < 2):
                return self.reject(q, cur, "precondition")
            return q
        if not cands:
            return None
        q_h, p_succ = score(np.stack([c.encoder_inputs for c in cands]).astype(np.float32))
        kinds = [c.kind for c in cands]
        s = scores(
            q_h,
            p_succ,
            [c.source == cd.TEACHER and not c.stale for c in cands],
            p_intent(self.e_g_hat, np.stack([c.e_g for c in cands]), self.cfg["p_intent_temperature"]),
            [c.frontier_rank for c in cands],
            self.births_per_min,
            [c.kind != "keep" and self.is_shelved(c, t) for c in cands],
            [k == "keep" for k in kinds],
            [k == "recover" for k in kinds],
            self.lambda_prior,
            self.lambda_self,
            self.S_H,
            self.cfg,
        )
        keep_idx = kinds.index("keep") if "keep" in kinds else -1
        recover_idx = kinds.index("recover") if "recover" in kinds else -1
        age = self.active.age_ticks / self.hz if self.active is not None else 0.0
        i = pick(s, keep_idx, recover_idx, at_boundary, age, self.rng, self.cfg)
        return None if i is None else cands[i]

    def preconditions(self, cand, cur, hud_vals, hud_mask, hops):
        for p in cand.preconditions:
            if "counter_elem" in p:
                e = p["counter_elem"]
                if not (hud_mask[e] and hud_vals[e] >= p["counter_min"]):
                    return self.reject(cand, cur, "precondition")
        for p in cand.preconditions:
            at = p.get("at_node")
            if at is None or at == cur:
                continue
            h = hops(cur, at)
            if h < 2:
                return self.reject(cand, cur, "precondition")
            self.queued = cand
            if cand is self.teacher:
                self.teacher = None
            return cd.child(cand, at, np.asarray(self.map.views[at, 0], np.float32), h)
        return cand

    def reject(self, cand, cur, reason):
        if cand is self.teacher:
            self.teacher = None
        self.request(self.map.t, reason, cand, self.attempts.get(self.pair(cand), 0), False)
        return None

    def request(self, t, reason, c, n, shelved):
        self.requests.append(
            t=t,
            kind=LIVE,
            reason=LIVE_REASON.index(reason),
            instance=self.active.instance_id if self.active is not None else 0,
            before_t=-1,
            after_t=-1,
            n_attempts=n,
            shelved=int(shelved),
            text=c.text.encode()[:120],
            evidence=b"",
        )

    def commit(self, cand, t, cur, ledger_flags, cands, eps_macro, wall_time=None):
        hops_at_start = self.map.hops(cur, cand.target_node) if cand.target_node >= 0 else -1
        assert cand.family != cd.PLACE or hops_at_start >= 2, (cand.text, hops_at_start)
        if self.active is not None:
            self.close(SUPERSEDED, t, cur, ledger_flags)
        s = cand.success
        macro_run = int(bool(cand.macro) and not cand.stale and self.rng.random() < eps_macro)
        a = Instance(
            self.next_id,
            cand.proposal_id,
            cand.schema_id,
            cand.text,
            np.asarray(cand.e_g, np.float32),
            cand.family,
            cand.type,
            s,
            cand.targets,
            cand.hazards,
            cand.target_node,
            cand.parent,
            cand.preconditions,
            cand.macro,
            float(cand.ttl_s),
            cand.justification,
            cand.source,
            hops_at_start,
            cand.target_source,
            cand.stale,
            np.asarray(cand.encoder_inputs, np.float32),
            t,
            cur,
            self.attempts.get(self.pair(cand), 0),
            -1,
            cand.kind,
            cand.args,
            cand.frontier_rank,
            macro_run,
            menu_verified=cand.menu_verified,
        )
        a.wall_start = time.monotonic() if wall_time is None else wall_time
        enc = np.zeros((self.cfg["max_candidates"], 945), np.float16)
        for i, c in enumerate(cands[: len(enc)]):
            enc[i] = c.encoder_inputs
        a.row = self.table.append(
            instance=a.instance_id,
            proposal_id=a.proposal_id,
            schema_id=a.schema_id,
            source=a.source,
            family=a.family,
            type=a.type,
            success=s["type"],
            elem=-1 if s["elem"] is None else s["elem"],
            elem_name=(s["elem_name"] or "").encode()[:40],
            k=s["k"] or 0,
            node=-1 if s["node"] is None else s["node"],
            target_node=a.target_node,
            target_track=s.get("target_track", 0),
            hops_at_start=hops_at_start,
            target_source=a.target_source,
            stale=a.stale,
            parent=a.parent,
            t_start=t,
            t_end=-1,
            outcome=-1,
            node_start=cur,
            node_end=-1,
            ttl_s=a.ttl_s,
            n_attempts=a.n_attempts,
            shelved_until=-1,
            justification=a.justification.encode()[:80],
            text=a.text.encode()[:120],
            evidence=s["evidence"].encode()[:160],
            e_g=a.e_g,
            encoder_inputs=a.encoder_inputs,
            ledger_flags_start=ledger_flags,
            ledger_flags_end=np.zeros(16, np.float32),
            cands=enc,
            cand_mask=np.arange(len(enc)) < len(cands),
            successor=-1,
            macro_ms=sum(m["ms"] for m in cand.macro or []),
            macro_run=macro_run,
        )
        self.replay.add_goal(
            a.instance_id, a.encoder_inputs, t, a.ttl_s, a.source, a.family, a.type, a.target_node, hops_at_start
        )
        if cand.kind in ("frontier", "return"):
            self.map.mark_goal_use(cand.target_node, cand.kind, t)
        if self.prev_row >= 0:
            self.table.rows["successor"][self.prev_row] = a.instance_id
        if cand is self.teacher:
            self.teacher = None
        self.history.append(dict(t=t, outcome=None))
        self.active, self.next_id = a, self.next_id + 1
        return a

    def close(self, outcome, t, cur, ledger_flags):
        a = self.active
        if a is None:
            return
        n, until = a.n_attempts, self.shelved.get(self.pair(a), -1)
        if outcome in (TIMEOUT, UNCONFIRMED) and a.kind != "recover":
            key = self.pair(a)
            n = self.attempts[key] = self.attempts.get(key, 0) + 1
            if n >= self.guards["max_attempts"]:
                until = self.shelved[key] = max(until, t + self.guards["shelve_min"] * 60 * self.hz)
                self.attempts.pop(key)
            self.request(t, "timeout", a, n, until >= 0)
        r = self.table.rows
        r["t_end"][a.row], r["outcome"][a.row], r["node_end"][a.row] = t, outcome, cur
        r["ledger_flags_end"][a.row], r["n_attempts"][a.row], r["shelved_until"][a.row] = ledger_flags, n, until
        self.history[-1]["outcome"] = outcome
        if not (outcome == SUCCESS and a.kind == "child"):
            self.queued = None
        self.active, self.prev_row = None, a.row

    def recover_macro(self, controls):
        names = (
            controls.get("pause_controls", ())
            if self.recover_step == 1
            else [controls.get("back")]
            if self.recover_step == 2
            else []
        )
        return [dict(control=c, value="tap", ms=100) for c in names if c]

    def tick(self, t, cur, nocontrol, ledger_flags, wall_time=None, idm_armed=False, ctrl=0.0, pause_recent=False):
        now, rc = time.monotonic() if wall_time is None else wall_time, self.cfg["recover"]
        self.menu_blocked = menu_rejected(MENU, idm_armed, nocontrol, ctrl, pause_recent)
        self.nocontrol_ticks = self.nocontrol_ticks + 1 if nocontrol else 0
        a, was = self.active, self.armed
        self.armed = (
            self.nocontrol_ticks >= rc["arm_after_nocontrol_s"] * self.hz
            and now >= self.recover_until
            and not (a is not None and a.type == MENU)
        )
        if a is None:
            return "recover" if self.armed and not was else None
        if a.kind == "recover":
            a.age_ticks = max(0, now - a.wall_start) * self.hz
            if not nocontrol:
                self.recover_step = 0
                self.close(SUPERSEDED, t, cur, ledger_flags)
                return "recover_clear"
        elif not nocontrol:
            a.age_ticks += 1
        if a.age_ticks >= a.ttl_s * self.hz:
            if a.kind == "recover":
                self.recover_expiries = [
                    x for x in self.recover_expiries if now - x <= rc["expiries_window_min"] * 60
                ] + [now]
                self.recover_step = min(self.recover_step + 1, len(rc["escalation"]))
                self.recover_until = now + rc["rearm_cooldown_s"]
                self.recover_stuck_long = len(self.recover_expiries) >= rc["expiries_to_stuck_long"]
                if self.recover_step == 3:
                    self.request(t, "stuck", a, 0, False)
            self.close(TIMEOUT, t, cur, ledger_flags)
            return "timeout"
        assert a.age_ticks < a.ttl_s * self.hz
        return "recover" if self.armed and not was else None

    def on_event(self, event, t, cur, ledger_flags):
        a, k = self.active, event["kind"]
        if k == "completion":
            if a is None or event.get("instance", a.instance_id) != a.instance_id:
                return None
            if event.get("capped"):
                self.shelved[self.pair(a)] = t + CAP_SHELVE_S * self.hz
            if a.kind == "recover" and not event.get("soft"):
                self.recover_step = 0
            self.close(UNCONFIRMED if event.get("soft") else SUCCESS, t, cur, ledger_flags)
            return "completion"
        if k == "life_lost":
            td = int(event.get("t", t))
            if a is not None and td >= a.t_start:
                self.close(DEATH, td, cur, ledger_flags)
                return "death"
            r = self.table.rows
            hit = np.flatnonzero((r["t_start"] <= td) & (td <= r["t_end"]) & (r["outcome"] != SUCCESS))
            if len(hit):
                r["outcome"][hit[-1]], r["t_end"][hit[-1]] = DEATH, td
                for h in self.history:
                    if h["t"] == r["t_start"][hit[-1]]:
                        h["outcome"] = DEATH
            return "death"
        if k == "reset":
            self.close(RESET, t, cur, ledger_flags)
            self.reset_t = max(self.reset_t, t)
            self.teacher = self.queued = self.kept = None
            return "reset"
        if k == "life_lost_cleared":
            rows = self.table.rows
            hit = (rows["outcome"] == DEATH) & (rows["t_end"] == event["t"])
            rows["outcome"][hit] = UNCONFIRMED
            starts = set(rows["t_start"][hit])
            for h in self.history:
                if h["t"] in starts and h["outcome"] == DEATH:
                    h["outcome"] = UNCONFIRMED
        return None

    def stats(self, t):
        w, done = 600 * self.hz, [h["outcome"] for h in self.history if h["outcome"] is not None][-10:]
        return dict(
            recent=sum(t - h["t"] <= w for h in self.history),
            success_rate_last10=sum(o == SUCCESS for o in done) / len(done) if done else 0.0,
            shelved=sum(u > t for u in self.shelved.values()),
        )
