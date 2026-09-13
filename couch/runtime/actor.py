import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.assessor.psi_kappa import f_inputs
from couch.manager.attempts import Manager
from couch.memory.ledger import Ledger
from couch.memory.replay import LIVE_REASON, REQUEST_KIND, TABLES, Table
from couch.memory.topomap import TopoMap
from couch.perception import hud
from couch.perception.exposure import resolve
from couch.perception.tracker import Tracker
from couch.runtime import calib
from couch.runtime.publish import Ring, Staging, capture, flatten_params, inputs, replace
from couch.student.goal_encoder import FLAG, pack_flags
from couch.student.heads import twohot_decode
from couch.teacher.guards import FAMILY, SOURCE, TYPE, decode_macro
from couch.verifier.confirm import Verifier

NEUTRAL = np.array([12] + [0] * 14, np.int16)
LAG = FLAG["lag"]
NB0 = dict(ids=np.full(32, -1, np.int32), feats=np.zeros((32, 6), np.float32), adj=np.zeros((32, 32), np.uint8))
NEW_RECENT, PSI_HIST_S, PROPOSAL_EVERY_S = 10, 90, 30


def button_slots(action_spec):
    out, i = {}, 0
    for name, kind, n in action_spec.factors:
        if kind != "grid":
            out.update({b: i + j for j, b in enumerate(action_spec.names[name])})
        i += 1 if kind == "grid" else n
    return out


class Rows:
    def __init__(self, root, name):
        self.root, self.name, self.tab, self.n = Path(root), name, None, 0

    @property
    def rows(self):
        if self.tab is None:
            if not ((self.root / f"{self.name}.bin").exists() and (self.root / f"{self.name}_n.bin").exists()):
                return np.zeros(0, TABLES[self.name])
            self.tab = Table.open(self.root, self.name, "r")
        return self.tab.rows

    def new(self):
        r = self.rows
        out, self.n = r[self.n :], len(r)
        return out


class Actor:
    def __init__(
        self,
        cfg,
        adapter,
        encoder,
        student,
        replay,
        device,
        run_dir,
        policy="uniform",
        publish_dir=None,
        script=None,
        assessor=None,
        teacher=False,
    ):
        r, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
        self.cfg, self.tick_ns, self.tap_frames, self.hz, self.ctl = (
            cfg,
            1_000_000_000 // hz,
            r["tap_frames"],
            hz,
            r["controllability"],
        )
        self.lag_budget, self.dominant = r["lag_budget_ms"], r["exposure"]["dominant_frac"]
        self.adapter, self.enc, self.student, self.replay, self.script = adapter, encoder, student, replay, script
        self.device, self.policy, self.publish_dir, self.teacher = torch.device(device), policy, publish_dir, teacher
        self.run_dir = Path(run_dir)
        self.sizes = np.array(student.sizes)
        self.uniform_lp = np.log(1 / self.sizes).astype(np.float32)
        self.x = inputs(encoder.P, self.device)
        self.state = student.init_state(1, self.device)
        self.flat = flatten_params(student.to(torch.bfloat16))
        self.assessor = None if assessor is None else assessor.to(self.device).to(torch.bfloat16).eval()
        self.aflat = None if assessor is None else flatten_params(self.assessor)
        self.gen = torch.Generator(self.device)
        self.gen.manual_seed(0)
        self.graph, self.out = capture(student, self.x, self.state, self.gen)
        self.ring = Ring(self.x, r["publish"]["state_rebuild_ticks"])
        self.rng = np.random.default_rng(0)
        self.applies, self.actions, self.prev_ns, self.prev_id = [], {}, None, -1
        self.a, self.ms, self.t, self.n_lag, self.swaps, self.sidecars = NEUTRAL, 0.0, 0, 0, [], []
        self.lag_prev, self.error, self.pending, self.running = 0, None, False, publish_dir is not None
        self.pca, self.calib, self.map = None, calib.Calibration(cfg["perception"], hz), TopoMap(cfg["map"], hz)
        self.fit_t = cfg["perception"]["pca"]["fit_at_s"] * hz
        self.cal_t, self.snap_every = self.fit_t + calib.MAP_CALIB_S * hz, cfg["map"]["snapshot_interval_s"] * hz
        self.lochead_cos, self.loc, self.loc_on = cfg["map"]["lochead_enable_cos"], None, False
        self.f_star, self.armed, self.ctrl, self.n_low, self.nocontrol, self.n_nocontrol = -1, False, 1.0, 0, 0, 0
        self.births0, self.n_moving, self.minutes, self.snaps, self.sidecar = 0, 0, [], 0, {}
        (self.run_dir / "map").mkdir(parents=True, exist_ok=True)
        self.tab = {k: Table.open(self.run_dir / "replay", k, "w") for k in ("ledger", "attempts", "requests")}
        self.rd = {k: Rows(self.run_dir / "replay", k) for k in ("hud_labels", "contracts", "verify_labels", "macros")}
        self.ledger = Ledger(self.tab["ledger"], hz, self.node_desc)
        self.tracker = Tracker(cfg["perception"]["tracker"], encoder.R, encoder.C)
        self.hud = hud.HudSource(cfg["perception"]["hud"]["source"], hz)
        self.elements, self.boxes, self.root_slots, self.lives_slot, self.bars = [], [], [], -1, []
        self.mtimes, self.confirm, self.pause, self.label_last, self.bar0_t = {}, None, None, {}, -(10**9)
        self.buttons = button_slots(adapter.action_spec)
        self.verifier = Verifier(
            cfg,
            hz,
            self.ledger,
            self.hud,
            self.tracker,
            self.tab["requests"],
            self.rd["verify_labels"],
            self.rng,
            lambda: self.sidecar,
            self.kappa,
        )
        self.manager = Manager(
            cfg, hz, self.map, self.ledger, replay, self.tab["attempts"], self.tab["requests"], self.rng
        )
        self.manager.teacher_on = teacher
        self.f_win, self.psi, self.psi_hist = deque(maxlen=8), 0.0, deque(maxlen=PSI_HIST_S * hz)
        self.macro, self.macro_i = np.zeros((0, len(NEUTRAL)), np.int16), 0
        self.entry_t, self.new_t, self.nc_t, self.nc_live, self.tap_t = 0, -(10**9), -1, False, -(10**9)
        self.nc_len, self.nc_end = 0, -(10**9)
        self.req_t, self.stuck_t, self.long_t, self.psi_x, self.lost_x = -(10**9), -(10**9), 0, False, False
        self.p_succ, self.v_dis, self.lf, self.Fnp, self.forced = 0.0, 0.0, np.zeros(16, np.float32), None, False
        if hasattr(adapter, "native"):
            adapter.native = []
        if self.running:
            self.staging = Staging(student, encoder.P, self.assessor)
            self.thread = threading.Thread(target=self.publisher, daemon=True)
            self.thread.start()

    def publisher(self):
        torch.cuda.set_device(self.device)
        try:
            while self.running:
                if not self.staging.poll(self.publish_dir):
                    time.sleep(0.05)
                    continue
                self.staging.rebuild(self.ring)
                self.pending = True
                while self.pending and self.running:
                    if self.staging.n < self.ring.n:
                        self.staging.catch_up(self.ring)
                    else:
                        time.sleep(0.001)
        except BaseException as e:
            self.error, self.running = e, False

    def close(self):
        self.running = False
        if self.publish_dir is not None:
            self.thread.join()
        self.write_stats(self.t)

    def node_desc(self, i):
        m = self.map
        return m.views[i, 0] if 0 <= i < m.next_id and m.merged_into[i] == -1 else None

    def kappa(self, f_start, f_now, goal_inputs, dt):
        if self.assessor is None:
            return 0.0
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            args = [
                torch.as_tensor(np.asarray(v, np.float32), device=self.device)[None]
                for v in (f_start, f_now, goal_inputs)
            ]
            lg = self.assessor.kappa(*args, torch.tensor([float(dt)], device=self.device))
        return torch.softmax(lg.float(), -1)[0, 1].item()

    def reset_event(self):
        self.map.event(4)
        self.ledger.reset(self.t, self.map.cur)
        self.manager.on_event(dict(kind="reset"), self.t, self.map.cur, self.lf)
        self.tracker.clear_all()
        self.macro, self.prev_ns, self.prev_id, self.a, self.lag_prev = self.macro[:0], None, -1, NEUTRAL, 0

    def json_file(self, name):
        p = self.run_dir / name
        try:
            m = p.stat().st_mtime_ns
        except OSError:
            return None
        if m == self.mtimes.get(name):
            return None
        try:
            js = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        self.mtimes[name] = m
        return js

    def ingest(self, t, node):
        js = self.json_file("hud_schema.json")
        if js is not None:
            self.elements = list(js["elements"])[:8]
            self.boxes = [e["box_2d"] for e in self.elements]
            self.hud.schema(self.elements)
            self.root_slots = [int(s) for s in js.get("root_slots") or []]
            self.lives_slot = next((i for i, e in enumerate(self.elements) if e.get("lives")), -1)
            self.bars = [i for i, e in enumerate(self.elements) if e["type"] == "bar"]
        js = self.json_file("controls.json")
        if js is not None:
            self.confirm = self.buttons.get(js.get("confirm"), self.confirm)
            self.pause = self.buttons.get(js.get("pause"), self.pause)
        g = self.manager.active
        for r in self.rd["macros"].new():
            if g is not None and int(r["instance"]) == g.instance_id and self.macro_i >= len(self.macro):
                if not g.stale and self.rng.random() < self.eps_macro(t):
                    macro = json.loads(r["macro"].decode(errors="replace"))
                    self.macro_i, self.macro = 0, decode_macro(macro, self.adapter.action_spec, self.hz)
        rows = self.rd["hud_labels"].new()
        if len(rows):
            for r in rows:
                for s in np.flatnonzero(r["mask"][: len(self.elements)]):
                    self.hud.label(int(r["t"]), int(s), float(r["vals"][s]))
                    if r["hud_changed"] != 2:
                        self.change(int(r["t"]), int(s), float(r["vals"][s]), node)
            self.followups(rows, t, node)
        self.forced |= self.manager.proposals(self.rd["contracts"].rows)

    def perceive(self, frame, t, moving):
        if self.pca is None:
            self.calib.push(getattr(self.adapter, "native", []))
            if t != self.fit_t:
                return None, -1, -1, 0
            self.pca = self.calib.fit(self.enc, self.device)
            self.pca.save(self.run_dir / "pca.pt")
            torch.cuda.empty_cache()
            self.adapter.native = None
        F, c, desc = self.pca(*self.enc.one(frame.rgb))
        self.x["F"].copy_(F)
        self.x["c"].copy_(c)
        self.x["desc_cur"].copy_(desc)
        d = desc[0].cpu().numpy()
        if t < self.cal_t:
            self.calib.push_cos(d.astype(np.float32), moving)
            return d, -1, -1, 0
        if t == self.cal_t:
            self.map.calibrate(self.calib.samples, d.astype(np.float32), t)
            return d, self.map.cur, 0, 1
        node, view, new = self.map.localize(d.astype(np.float32), self.loc if self.loc_on else None, t)
        self.n_moving += moving
        if self.n_moving == 60 * self.hz:
            births = self.map.births - self.births0
            self.map.minute(births)
            self.minutes.append((births, t, self.map.tau_loc))
            self.births0, self.n_moving = self.map.births, 0
        return d, node, view, new

    @property
    def births_per_min(self):
        return float(self.minutes[-1][0]) if self.minutes else 0.0

    def controllability(self):
        f = self.f_star
        if not self.armed or self.a[f] == NEUTRAL[f]:
            return
        p = torch.softmax(self.out["idm_logits"][f][0].float(), 0)[int(self.a[f])].item()
        self.ctrl = self.ctl["ema"] * self.ctrl + (1 - self.ctl["ema"]) * p
        self.n_low = self.n_low + 1 if self.ctrl < self.ctl["nocontrol_thresh"] else 0
        if self.n_low >= self.ctl["ticks"] and not self.nocontrol:
            self.nocontrol = 1
            self.map.event(2)
        if self.ctrl > self.ctl["clear_thresh"]:
            self.nocontrol = 0

    def hud_inputs(self, rgb):
        if not self.boxes:
            self.x["hud_feat"].zero_()
            self.x["hud_mask"].zero_()
            return np.zeros(8, np.uint8)
        crops, mask = hud.crops(rgb, self.boxes)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            feat = self.student.hudcnn(torch.from_numpy(crops).to(self.device).permute(0, 3, 1, 2)[None])
        self.x["hud_feat"][0].copy_(feat[0])
        self.x["hud_mask"][0].copy_(torch.from_numpy(mask))
        return mask

    def change(self, t, s, v, node, src=0):
        prev, prev_t = self.label_last.get((s, src), (None, -1))
        if t < prev_t:
            return
        self.label_last[(s, src)] = (v, t)
        if prev is None or s >= len(self.elements):
            return
        if v > prev and s in self.root_slots:
            self.verifier.root(t, s, self.elements[s]["name"], prev, v, node)
        if v < prev and s == self.lives_slot:
            self.verifier.lives_drop(t, s, self.elements[s]["name"], prev, v, node)

    def followups(self, rows, t, node):
        for ev in self.verifier.root_followups(rows):
            if ev["kind"] == "root_event":
                self.long_t = t
                if ev["node"] >= 0:
                    self.map.root_events_here[ev["node"]] += 1
            else:
                self.forced |= self.death(ev, t, node)

    def hud_reads(self, t, node):
        if not self.elements or t % self.hz != 6:
            return
        lg = self.out["hud"][0].float()
        p = torch.softmax(lg[:, :-1], -1)
        ent = -(p * p.clamp_min(1e-9).log()).sum(-1).cpu().numpy()
        val, bar = twohot_decode(lg[:, :-1]).cpu().numpy(), torch.sigmoid(lg[:, -1]).cpu().numpy()
        row = dict(t=t, vals=np.zeros(8, np.float32), mask=np.zeros(8, np.uint8), hud_changed=2)
        for i, e in enumerate(self.elements):
            v = float(bar[i]) if e["type"] == "bar" else float(np.rint(val[i]))
            n = len(self.hud.chain[i][1])
            self.hud.head(t, i, v, float(ent[i]))
            if len(self.hud.chain[i][1]) > n and self.hud.source(i, t) == 1:
                row["vals"][i], row["mask"][i] = v, 1
                self.change(t, i, v, node, 1)
        if row["mask"].any():
            self.followups([row], t, node)

    def goal_inputs(self, t, node, tfeats, tmask, lag, scripted):
        g, nc = self.manager.active, self.nocontrol
        macro_on = self.macro_i < len(self.macro)
        if g is None:
            self.x["goal_inputs"].zero_()
            self.x["desc_goal"].zero_()
            self.x["goal_is_place"].zero_()
            flags, target = np.zeros(32, np.float32), -1
            flags[LAG], flags[FLAG["macro"]], flags[FLAG["nocontrol"]] = lag, scripted or macro_on, nc
        else:
            target = int(g.target_node)
            d = self.node_desc(target) if target >= 0 else None
            self.x["goal_inputs"][0].copy_(torch.from_numpy(np.asarray(g.encoder_inputs, np.float32)))
            self.x["desc_goal"][0].copy_(torch.from_numpy(np.zeros(256, np.float32) if d is None else d))
            self.x["goal_is_place"][0] = bool(g.family == FAMILY.index("place") and d is not None)
            tracked = int(sum(tmask[j] and tfeats[j, 3] == 0 for j in range(3)))
            hazards = int(sum(tmask[j] and tfeats[j, 3] == 0 for j in range(3, 6)))
            flags = pack_flags(
                int(g.type),
                tfeats[0],
                int(target >= 0),
                int(g.family),
                int(g.source == SOURCE.index("self")),
                min(2.0, g.age_ticks / max(1.0, g.ttl_s * self.hz)),
                int(g.n_attempts),
                tracked,
                hazards,
                nc,
                int(scripted or macro_on),
                lag,
                int(g.target_source),
            )
        self.x["flags"][0].copy_(torch.from_numpy(flags.astype(np.float16)))
        return flags, target

    def ledger_inputs(self, t, node, nc):
        li, lm = self.ledger.tokens(t)
        self.x["ledger_in"][0].copy_(torch.from_numpy(li))
        self.x["ledger_mask"][0].copy_(torch.from_numpy(lm))
        if t % self.hz == 3:
            st = self.manager.stats(t)
            args = (t, node, self.map, st, int(self.teacher), 0, nc, st["shelved"], self.births_per_min)
            self.lf = np.asarray(self.ledger.flags(*args), np.float32)
        self.x["ledger_flags"][0].copy_(torch.from_numpy(self.lf.astype(np.float16)))

    def assess(self, c, tgt_feat, tfeats, hud_vals, hud_mask, node, target, new, t):
        hops = self.map.hops(node, target) if node >= 0 and target >= 0 else -1
        f = f_inputs(
            c, tgt_feat[0], tfeats[0], hud_vals, hud_mask, hops, float(t - self.new_t <= NEW_RECENT), t - self.entry_t
        )
        self.f_win.append(f)
        g = self.manager.active
        if self.assessor is None or g is None or len(self.f_win) < self.f_win.maxlen:
            self.psi = 0.0
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                fw = torch.as_tensor(np.stack(self.f_win), device=self.device)[None]
                gi = torch.as_tensor(np.asarray(g.encoder_inputs, np.float32), device=self.device)[None]
                self.psi = self.assessor.psi(fw, gi).item()
        self.psi_hist.append(self.psi)
        return f

    def score(self, enc, node):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            g = self.student.goal(torch.as_tensor(np.asarray(enc, np.float32), device=self.device))
            hz = torch.cat([self.out["h"], self.out["z"]], -1)
            lt = self.student.ledger(self.x["ledger_in"], self.x["ledger_mask"])
            d = self.node_desc(node)
            desc = torch.as_tensor(
                np.zeros(256, np.float32) if d is None else np.asarray(d, np.float32), device=self.device
            )
            m = self.student.mgr_forward(hz, desc[None], lt, self.x["ledger_flags"].float(), g[None])
            q = torch.minimum(twohot_decode(m["Q_H1"]), twohot_decode(m["Q_H2"]))[0]
            p = torch.softmax(m["P_succ"][0].float(), -1)[:, 0]
        return q.float().cpu().numpy(), p.float().cpu().numpy()

    def student_proposal(self, Fnp):
        o = self.out
        ty, su, el, k = (v[0].float() for v in o["contract"])
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            onehot = torch.zeros(1, 8, device=self.device)
            onehot[0, int(ty.argmax())] = 1
            pl, vis = self.student.grounder(self.x["F"], o["intent_next"].float(), onehot)
        return dict(
            intent_next=o["intent_next"][0].float().cpu().numpy(),
            type_logits=ty.cpu().numpy(),
            succ_logits=su.cpu().numpy(),
            elem_logits=el.cpu().numpy(),
            k=float(k),
            tnode=o["tnode"][0].float().cpu().numpy(),
            grounder=(pl[0].float().cpu().numpy(), torch.sigmoid(vis[0].float()).item()),
            F=Fnp,
            grid=(self.enc.R, self.enc.C),
            hud=[e["name"] for e in self.elements],
        )

    def eps_macro(self, t):
        e = self.cfg["teacher"]["eps_macro"]
        return e["start"] + (e["end"] - e["start"]) * min(1.0, t / self.hz / 60 / e["anneal_min"])

    def request(self, kind, reason, t, inst=0, text="", **kw):
        row = dict(t=t, kind=REQUEST_KIND.index(kind), reason=reason, instance=inst, before_t=0, after_t=0)
        row.update(n_attempts=0, shelved=0, text=text.encode()[:120], evidence=b"", **kw)
        self.tab["requests"].append(**row)

    def decide(self, t, node, hud_vals, hud_mask, at_boundary):
        at_boundary |= self.forced
        self.forced = False
        if node < 0 or (not at_boundary and t % self.hz):
            return
        cands = self.manager.candidates(t, node, self.student_proposal(self.Fnp), False, self.births_per_min)
        if not cands:
            if t - self.req_t >= PROPOSAL_EVERY_S * self.hz:
                self.req_t = t
                self.request("LIVE", LIVE_REASON.index("proposal"), t)
            return
        qp = {}

        def score(enc):
            qp["q"], qp["p"] = self.score(enc, node)
            return qp["q"], qp["p"]

        pick = self.manager.decide(t, node, cands, score, at_boundary)
        if pick is None:
            return
        if pick in cands and "p" in qp:
            self.p_succ = float(qp["p"][cands.index(pick)])
        pick = self.manager.preconditions(pick, node, hud_vals, hud_mask, self.map.hops)
        if pick is None:
            return
        inst = self.manager.commit(pick, t, node, self.lf, cands, self.eps_macro(t))
        self.on_commit(inst, t, node)

    def on_commit(self, inst, t, node):
        self.tracker.clear_all()
        sent = int(self.rd["contracts"].rows[inst.proposal_id]["sent_frame_t"]) if inst.proposal_id >= 0 else t
        slots = list(inst.targets)[:3] + [None] * (3 - min(3, len(inst.targets))) + list(inst.hazards)[:3]
        for j, tg in enumerate(slots):
            if tg is not None and tg.get("valid"):
                self.tracker.set(j, tg["tgt_feat"], (tg["cx"], tg["cy"]), sent, self.F_at)
        self.macro_i = 0
        self.macro = decode_macro(inst.macro, self.adapter.action_spec, self.hz) if inst.macro_run else self.macro[:0]
        self.verifier.start(inst, t, node, self.f_window())
        self.psi_x = self.lost_x = False

    def f_window(self):
        return np.stack(self.f_win) if len(self.f_win) == self.f_win.maxlen else None

    def F_at(self, t):
        return self.Fnp if t >= len(self.replay) else np.asarray(self.replay.m["F"][t], np.float32)

    def boundary(self, ev, t, node):
        if ev is None:
            return False
        out = self.manager.on_event(ev, t, node, self.lf)
        if ev.get("kind") == "completion" and not ev.get("soft") and ev.get("success") != 1:
            self.long_t = t
            if node >= 0:
                self.map.mark_goal_use(node, "refresh", t)
        return out is not None

    def triggers(self, t, node, new, nc, tfeats, tmask):
        g, hz = self.manager.active, self.hz
        if nc and self.nc_t < 0:
            self.nc_t = t
            self.ledger.nocontrol(t, node, True)
        if not nc and self.nc_t >= 0:
            self.ledger.nocontrol(t, node, False)
            self.nc_len, self.nc_end, self.nc_t, self.nc_live = t - self.nc_t, t, -1, False
        if nc and not self.nc_live and t - self.nc_t >= 3 * hz:
            self.nc_live = True
            self.request("LIVE", LIVE_REASON.index("nocontrol"), t, g.instance_id if g else 0)
        if g is not None:
            if not self.psi_x and self.psi >= self.cfg["teacher"]["guards"]["phi_trigger"] and len(self.psi_hist) > 1:
                if self.psi_hist[-2] < self.cfg["teacher"]["guards"]["phi_trigger"]:
                    self.psi_x = True
                    self.request("LIVE", LIVE_REASON.index("psi_cross"), t, g.instance_id, g.text)
            self.lost_x &= bool(tmask[0] and tfeats[0, 3])
            if not self.lost_x and tmask[0] and tfeats[0, 3] > 0:
                self.lost_x = True
                self.request("LIVE", LIVE_REASON.index("target_lost"), t, g.instance_id, g.text)
        gd = self.cfg["teacher"]["guards"]
        w = gd["stuck_s"] * hz
        if new:
            self.new_t = t
        if self.map.cur >= 0 and t - max(self.new_t, self.long_t, self.stuck_t, self.cal_t) >= w:
            dpsi = abs(self.psi - self.psi_hist[0]) if len(self.psi_hist) == self.psi_hist.maxlen else 0.0
            if dpsi < gd["stuck_dphi"] and t - max(self.ledger.last("root_event"), self.ledger.last("crossing")) >= w:
                self.stuck_t = t
                self.request("LIVE", LIVE_REASON.index("stuck"), t, g.instance_id if g else 0, g.text if g else "")
        if t - max(self.long_t, self.cal_t) >= gd["stuck_long_min"] * 60 * hz:
            self.long_t = t
            self.request("STRATEGY", 0, t)

    def death(self, ev, t, node):
        g = self.manager.active
        self.map.event(1)
        self.request("LIVE", LIVE_REASON.index("life_lost"), t, g.instance_id if g else 0)
        return self.boundary(ev, t, node)

    def life(self, t, node, prev_node, hud_vals, hud_mask):
        if any(hud_mask[b] and hud_vals[b] <= 0 for b in self.bars):
            self.bar0_t = t
        bar = t - self.bar0_t <= 5 * self.hz and self.ctrl < self.ctl["nocontrol_thresh"]
        edge = self.map.edges.get((prev_node, node)) if node != prev_node and prev_node >= 0 else None
        nc_len = t - self.nc_t if self.nc_t >= 0 else self.nc_len
        recent = self.nc_t >= 0 or t - self.nc_end <= self.cfg["map"]["teleport"]["jump_max_ticks"]
        tele = edge is not None and not edge[4] and nc_len >= 3 * self.hz and recent
        g = self.manager.active
        ev = self.verifier.life_lost(t, node, bar, tele, g is not None and g.type == TYPE.index("menu"))
        return self.death(ev, t, node) if ev is not None and not ev.get("provisional") else False

    def write_stats(self, t):
        g = self.manager.active
        d = dict(
            t=t,
            psi=self.psi,
            ctrl=self.ctrl,
            nocontrol=int(self.nocontrol),
            v_disagree=self.v_dis,
            p_succ=self.p_succ,
            macro_active=int(self.macro_i < len(self.macro)),
            births_per_min=self.births_per_min,
            nodes=int(self.map.n_alive),
            active_instance=0 if g is None else int(g.instance_id),
            tracker=dict(zip(("ticks", "lost", "changed", "reacquired"), map(int, self.tracker.counts), strict=True)),
        )
        p = self.run_dir / "actor_stats.json"
        Path(f"{p}.tmp").write_text(json.dumps(d))
        replace(f"{p}.tmp", p)

    def tick(self):
        if self.error is not None:
            raise self.error
        t0, t = time.perf_counter(), self.t
        frame = self.adapter.get_frame()
        if self.prev_ns is None:
            self.prev_ns = frame.capture_ns - self.tick_ns
            self.applies, self.actions = [(0, self.prev_ns)], {0: NEUTRAL}
        self.applies += [(k.command_id, k.apply_ns) for k in self.adapter.acks()]
        expo, amb = resolve(self.applies, self.prev_ns, frame.capture_ns, self.dominant)
        a_exp = self.actions.get(expo, NEUTRAL)
        keep = max(k for k, (_, ns) in enumerate(self.applies) if ns <= frame.capture_ns)
        for cid, _ in self.applies[:keep]:
            self.actions.pop(cid, None)
        self.applies = self.applies[keep:]
        stale = frame.frame_id == self.prev_id
        repeat = int(stale or self.lag_prev)
        prev_node = self.map.cur
        desc, node, view, new = self.perceive(frame, t, a_exp[0] != NEUTRAL[0])
        if desc is None:
            self.x["F"].zero_()
            self.x["c"].zero_()
            desc = np.zeros(256, np.float16)
        Fnp = self.Fnp = self.x["F"][0].cpu().numpy()
        cnp = self.x["c"][0].cpu().numpy()
        if node != prev_node:
            self.entry_t = t
        self.verifier.t, self.verifier.teacher_on = t, self.teacher
        if t % self.hz == 0:
            self.ingest(t, node)
        hmask = self.hud_inputs(frame.rgb)
        hud_vals, hud_mask, hud_src = self.hud.current(t)
        tgt_feat, tfeats, tmask = self.tracker.update(Fnp, t)
        self.x["tgt_feat"][0].copy_(torch.from_numpy(tgt_feat))
        self.x["tfeats"][0].copy_(torch.from_numpy(tfeats))
        self.x["tgt_mask"][0].copy_(torch.from_numpy(tmask))
        scripted = self.script is not None and t < len(self.script)
        flags, target = self.goal_inputs(t, node, tfeats, tmask, repeat, scripted)
        nb = self.map.neighborhood(node, target, t) if node >= 0 else NB0
        if node >= 0:
            self.x["node_desc"][0].copy_(torch.from_numpy(nb["desc"]))
            self.x["node_feats"][0].copy_(torch.from_numpy(nb["feats"]))
            self.x["adj"][0].copy_(torch.from_numpy(nb["adj"]))
            self.x["nmask"][0].copy_(torch.from_numpy(nb["nmask"]))
        nc = self.nocontrol
        self.ledger_inputs(t, node, nc)
        self.x["a_prev"][0].copy_(torch.from_numpy(self.a))
        self.graph.replay()
        self.controllability()
        self.hud_reads(t, node)
        self.loc = self.out["loc"][0].float().cpu().numpy()
        self.assess(cnp, tgt_feat, tfeats, hud_vals, hud_mask, node, target, new, t)
        macro_on = self.macro_i < len(self.macro)
        if scripted:
            a, mu = self.script[t], np.zeros(15, np.float32)
        elif macro_on:
            a, mu, self.macro_i = self.macro[self.macro_i].copy(), np.zeros(15, np.float32), self.macro_i + 1
            if self.pause is not None:
                a[self.pause] = 0
        elif repeat:
            a, mu = self.a, np.zeros(15, np.float32)
        elif self.policy == "uniform":
            a, mu = (self.rng.random(15) * self.sizes).astype(np.int16), self.uniform_lp
        else:
            a, mu = self.out["a"][0].to(torch.int16).cpu().numpy(), self.out["mu_logprob"][0].cpu().numpy()
            if self.pause is not None and a[self.pause]:
                a, mu = a.copy(), mu.copy()
                a[self.pause], mu[self.pause] = 0, 0.0
        if nc and self.confirm is not None and t - self.tap_t >= self.ctl["confirm_tap_period_s"] * self.hz:
            a, mu, self.tap_t = a.copy(), mu.copy(), t
            a[self.confirm], mu[self.confirm] = 1, 0.0
        cmd = self.adapter.set_pad(a, self.tap_frames)
        self.actions[cmd] = a
        g = self.manager.active
        at_boundary = self.life(t, node, prev_node, hud_vals, hud_mask)
        for ev in self.verifier.provisional_due(t):
            at_boundary |= self.death(ev, t, node) if ev["kind"] == "life_lost" else self.boundary(ev, t, node)
        at_boundary |= self.boundary(self.verifier.resolve(), t, node)
        if g is not None and self.manager.active is g:
            args = (g, t, node, new, nc, self.ctrl, self.psi, self.map.hops, self.teacher, self.f_window())
            at_boundary |= self.boundary(self.verifier.check(*args), t, node)
        else:
            self.verifier.hist.append(int(node))
        at_boundary |= self.manager.tick(t, node, nc, self.lf) is not None
        if self.manager.active is None and self.verifier.inst is not None:
            self.verifier.start(None, t, node, None)
        self.triggers(t, node, new, nc, tfeats, tmask)
        if not scripted:
            self.decide(t, node, hud_vals, hud_mask, at_boundary)
        lag = int(stale or (time.perf_counter() - t0) * 1e3 > self.lag_budget)
        i = len(self.replay)
        if i % 16 == 0:
            self.replay.append_hz(i, self.out["h"][0].cpu().numpy(), self.out["z"][0].cpu().numpy())
        jpg = cv2.imencode(".jpg", frame.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        self.replay.append_jpeg(i, jpg.tobytes())
        self.replay.append(
            t=t,
            capture_ns=frame.capture_ns,
            F=Fnp,
            c=cnp,
            desc=desc,
            hud_feat=self.x["hud_feat"][0].cpu().numpy(),
            hud_mask=hmask,
            hud_vals=hud_vals,
            hud_val_mask=hud_mask,
            hud_source=hud_src,
            tgt_feat=tgt_feat,
            tgt_mask=tmask,
            tfeats=tfeats,
            a=a,
            a_exposure=a_exp,
            ambiguous=amb,
            mu_logprob=mu,
            logits=self.out["logits"][0].cpu().numpy(),
            flags=flags,
            lag=lag,
            macro=int(scripted or macro_on),
            nocontrol=nc,
            pre_pca=int(self.pca is None),
            node_id=node,
            view_idx=view,
            new_node=new,
            visits=int(self.map.visits[node]) if node >= 0 else 0,
            planner_ids=nb["ids"],
            planner_feats=nb["feats"],
            planner_adj=nb["adj"],
            target_source=0 if g is None else int(g.target_source),
            goal_instance_id=0 if g is None else int(g.instance_id),
            cmd_id=cmd,
            ledger_flags=self.lf,
            psi=self.psi,
            ms=self.ms,
        )
        self.ring.push(self.x)
        if t >= self.cal_t and t % self.snap_every == 0:
            self.map.save(self.run_dir / "map" / "snapshot.npz")
            self.snaps += 1
        if t % self.hz == 0:
            v1, v2 = (twohot_decode(self.out[k][0].float()).item() for k in ("V1", "V2"))
            self.v_dis = abs(v1 - v2) / max(1.0, float(self.sidecar.get("S") or 1.0))
            self.write_stats(t)
        self.a, self.prev_ns, self.prev_id, self.lag_prev = a, frame.capture_ns, frame.frame_id, lag
        self.t, self.n_lag, self.n_nocontrol = t + 1, self.n_lag + lag, self.n_nocontrol + nc
        self.ms = (time.perf_counter() - t0) * 1e3
        return dict(ms=self.ms, lag=lag)

    def swap(self):
        t0 = time.perf_counter()
        while self.staging.n < self.ring.n and time.perf_counter() - t0 < 0.01:
            time.sleep(0)
        if self.staging.n == self.ring.n:
            self.swaps.append(self.staging.swap(self.flat, self.state, self.gen, self.aflat))
            self.pending = False
            sc = self.sidecar = self.staging.sidecar
            self.manager.sidecar(sc)
            self.sidecars.append((self.t, time.time(), sc))
            self.f_star = int(sc.get("f_star", -1))
            self.armed = self.f_star >= 0 and bool(sc.get("idm_armed", False))
            self.loc_on = sc.get("loc_cos") is not None and sc["loc_cos"] > self.lochead_cos

    def stats(self):
        return dict(
            births=self.map.births,
            nodes=self.map.n_alive,
            nocontrol=self.n_nocontrol,
            lag=self.n_lag,
            ctrl=self.ctrl,
            tau_loc=self.map.tau_loc,
            minutes=list(self.minutes),
            snapshots=self.snaps,
            instances=int(self.manager.next_id - 1),
            ledger=len(self.tab["ledger"]),
        )

    def run(self, n_ticks, pace=True, stop=None):
        ms, due = [], time.perf_counter()
        for _ in range(n_ticks):
            if stop is not None and stop():
                break
            if self.pending:
                self.swap()
            ms.append(self.tick()["ms"])
            due += self.tick_ns / 1e9
            if pace:
                time.sleep(max(0.0, due - time.perf_counter()))
        ms = np.array(ms) if ms else np.zeros(1)
        return dict(
            p50=float(np.percentile(ms, 50)),
            p99=float(np.percentile(ms, 99)),
            mean=float(ms.mean()),
            max=float(ms.max()),
            lag=self.n_lag,
            swaps=list(self.swaps),
        )
