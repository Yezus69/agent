from dataclasses import dataclass

import numpy as np

from couch.manager import candidates as cd
from couch.manager.scoring import p_intent, pick, scores
from couch.memory.replay import LIVE_REASON, REQUEST_KIND
from couch.teacher.guards import OUTCOME, TYPE

SUCCESS, TIMEOUT, DEATH, SUPERSEDED, RESET = (OUTCOME.index(o) for o in OUTCOME)
LIVE, MENU = REQUEST_KIND.index("LIVE"), TYPE.index("menu")
CAP_SHELVE_S, RECOVER_ARM_S = 3600, 3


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


class Manager:
    def __init__(self, cfg, hz, topomap, ledger, replay, attempts_table, requests_table, rng, schemas=None):
        self.cfg, self.hz, self.map, self.ledger, self.replay = cfg["manager"], hz, topomap, ledger, replay
        self.mcfg, self.guards = cfg["map"], cfg["teacher"]["guards"]
        self.table, self.requests, self.rng, self.schemas = attempts_table, requests_table, rng, schemas
        self.active = self.teacher = self.queued = self.e_g_hat = None
        self.shelved, self.attempts, self.history = {}, {}, []
        self.next_id, self.n_contracts, self.prev_row = 1, 0, -1
        self.lambda_prior, self.lambda_self = self.cfg["lambda_prior"]["start"], self.cfg["lambda_self"]["before"]
        self.S_H, self.births_per_min, self.teacher_on = self.cfg["S_H_init"], 0.0, True
        self.nocontrol_ticks, self.armed = 0, False

    def sidecar(self, d):
        self.lambda_prior = float(d.get("lambda_prior", self.lambda_prior))
        self.S_H = float(d.get("S_H", self.S_H))

    def pair(self, c):
        return (c.schema_id, c.args)

    def is_shelved(self, c, t):
        return self.shelved.get(self.pair(c), -1) > t

    def proposals(self, rows):
        new = rows[self.n_contracts :]
        self.n_contracts = len(rows)
        if not len(new):
            return False
        c, a = cd.from_row(new[-1]), self.active
        if any(x is not None and x.source == cd.TEACHER and self.pair(x) == self.pair(c) for x in (a, self.queued)):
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
        if student is not None:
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
            )
        for i, rank in self.map.frontier(cur, t)[: self.cfg["frontier"]]:
            out.append(cd.place(i, self.map.views[i, 0], "frontier", int(d[i]), fr["ttl_s"], rank))
        for i in self.map.returns(cur, t)[: self.cfg["return"]]:
            out.append(cd.place(i, self.map.views[i, 0], "return", int(d[i]), self.mcfg["return_goals"]["ttl_s"]))
        if (recover_armed or self.armed) and not (self.active is not None and self.active.kind == "recover"):
            out.append(cd.recover())
        out = [c for c in out if c.family != cd.PLACE or c.hops >= 2]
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

    def commit(self, cand, t, cur, ledger_flags, cands, eps_macro):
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
        )
        enc = np.zeros((self.cfg["max_candidates"], 936), np.float16)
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
        n, until = a.n_attempts, -1
        if outcome == TIMEOUT:
            key = self.pair(a)
            n = self.attempts[key] = self.attempts.get(key, 0) + 1
            if n >= self.guards["max_attempts"]:
                until = self.shelved[key] = t + self.guards["shelve_min"] * 60 * self.hz
                self.attempts.pop(key)
            self.request(t, "timeout", a, n, until >= 0)
        r = self.table.rows
        r["t_end"][a.row], r["outcome"][a.row], r["node_end"][a.row] = t, outcome, cur
        r["ledger_flags_end"][a.row], r["n_attempts"][a.row], r["shelved_until"][a.row] = ledger_flags, n, until
        self.history[-1]["outcome"] = outcome
        if not (outcome == SUCCESS and a.kind == "child"):
            self.queued = None
        self.active, self.prev_row = None, a.row

    def tick(self, t, cur, nocontrol, ledger_flags):
        self.nocontrol_ticks = self.nocontrol_ticks + 1 if nocontrol else 0
        a, was = self.active, self.armed
        self.armed = self.nocontrol_ticks >= RECOVER_ARM_S * self.hz and not (a is not None and a.type == MENU)
        if a is None:
            return "recover" if self.armed and not was else None
        if not nocontrol:
            a.age_ticks += 1
        if a.age_ticks >= a.ttl_s * self.hz:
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
            self.close(SUCCESS, t, cur, ledger_flags)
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
            return "death"
        if k == "reset":
            self.close(RESET, t, cur, ledger_flags)
            self.queued = None
            return "reset"
        return None

    def stats(self, t):
        w, done = 600 * self.hz, [h["outcome"] for h in self.history if h["outcome"] is not None][-10:]
        return dict(
            recent=sum(t - h["t"] <= w for h in self.history),
            success_rate_last10=sum(o == SUCCESS for o in done) / len(done) if done else 0.0,
            shelved=sum(u > t for u in self.shelved.values()),
        )
