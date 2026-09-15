import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.adapter.base import STICK, ControlHints
from couch.manager.attempts import Manager
from couch.manager.candidates import PLACE, eligible
from couch.memory.hud_crops import CropCache
from couch.memory.ledger import KIND, Ledger
from couch.memory.replay import LIVE_REASON, REQUEST_KIND, SCRIPTED_SOURCE, TABLES, Table
from couch.memory.schemas import SchemaTable
from couch.memory.topomap import TopoMap, save_snapshot
from couch.perception import hud
from couch.perception.encoder import PCA
from couch.perception.exposure import resolve
from couch.perception.rgb_tracker import RGBTracker
from couch.perception.servo import Effects, Servo, compose
from couch.perception.tracker_gpu import GPUTracker
from couch.runtime import calib
from couch.runtime.checkpoint import Rollback, performance
from couch.runtime.probe import neutral
from couch.runtime.publish import Ring, Staging, flatten_params, inputs, replace
from couch.runtime.tick_graph import TickGraph
from couch.student.goal_encoder import FLAG, pack_flags
from couch.teacher.embed import recover_embedding
from couch.teacher.guards import FAMILY, OUTCOME, SOURCE, SUCCESS, TYPE, decode_macro, guarded_macro
from couch.verifier.confirm import Verifier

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
            if not (self.root / f"{self.name}_layout.json").exists():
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
        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        r, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
        self.cfg, self.hz, self.ctl = cfg, hz, r["controllability"]
        self.tick_ns, self.tap_frames = 1_000_000_000 // hz, r["tap_frames"]
        self.lag_budget, self.dominant = r["lag_budget_ms"], r["exposure"]["dominant_frac"]
        self.adapter, self.enc, self.student, self.replay, self.script = adapter, encoder, student, replay, script
        self.device, self.policy, self.publish_dir, self.teacher = torch.device(device), policy, publish_dir, teacher
        self.run_dir = Path(run_dir)
        self.sizes = np.array(student.sizes)
        self.neutral = neutral(adapter.action_spec)
        self.uniform_lp = np.log(1 / self.sizes).astype(np.float32)
        self.x = inputs(encoder.P, self.device, self.neutral)
        self.state = student.init_state(1, self.device)
        self.flat = flatten_params(student.to(torch.bfloat16))
        self.assessor = None if assessor is None else assessor.to(self.device).to(torch.bfloat16).eval()
        self.aflat = None if assessor is None else flatten_params(self.assessor)
        self.gen = torch.Generator(self.device)
        self.gen.manual_seed(0)
        self.ring = Ring(self.x, r["publish"]["state_rebuild_ticks"])
        self.rng = np.random.default_rng(0)
        self.applies, self.actions, self.prev_ns, self.prev_id = [], {}, None, -1
        self.a, self.ms, self.t, self.n_lag, self.swaps, self.sidecars = self.neutral, 0.0, 0, 0, [], []
        self.n_wall_late = 0
        self.lag_prev, self.error, self.pending, self.running = 0, None, False, publish_dir is not None
        self.pca, self.calib, self.map = None, calib.Calibration(cfg["perception"], hz), TopoMap(cfg["map"], hz)
        self.fit_t = cfg["perception"]["pca"]["fit_at_s"] * hz
        self.cal_t, self.snap_every = self.fit_t + calib.MAP_CALIB_S * hz, cfg["map"]["snapshot_interval_s"] * hz
        self.lochead_cos, self.loc, self.loc_on = cfg["map"]["lochead_enable_cos"], None, False
        self.f_star, self.armed, self.ctrl, self.n_low, self.nocontrol, self.n_nocontrol = -1, False, 1.0, 0, 0, 0
        self.births0, self.n_moving, self.minutes, self.snaps, self.sidecar = 0, 0, [], 0, {}
        self.map_write = None
        (self.run_dir / "map").mkdir(parents=True, exist_ok=True)
        self.tab = {k: Table.open(self.run_dir / "replay", k, "w") for k in ("ledger", "attempts", "requests")}
        self.raw_hud = CropCache(Table.open(self.run_dir / "replay", "hud_crops", "w"), hz)
        self.rd = {
            k: Rows(self.run_dir / "replay", k)
            for k in ("hud_labels", "contracts", "verify_labels", "macros", "clip_labels")
        }
        self.ledger, self.schemas = Ledger(self.tab["ledger"], hz, self.node_desc), SchemaTable(cfg["schemas"])
        self.tracker = GPUTracker(cfg["perception"]["tracker"], encoder.R, encoder.C, self.device)
        rgb = cfg["perception"]["tracker"].get("rgb", {})
        self.rgb_tracker = RGBTracker(rgb) if rgb.get("enabled") else None
        self.rgb_frames, self.rgb_pending = deque(maxlen=cfg["perception"]["tracker"]["F_ring"] + 1), None
        self.effects = Effects(cfg["perception"]["servo"], adapter.action_spec, self.device)
        self.servo = Servo(cfg["perception"]["servo"], adapter.action_spec, hz, self.rng)
        self.hud = hud.HudSource(cfg["perception"]["hud"]["source"], hz)
        self.elements, self.boxes, self.root_slots, self.lives_slot, self.bars = [], [], [], -1, []
        self.mtimes, self.confirm, self.label_last, self.bar0_t = {}, None, {}, -(10**9)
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
        self.verifier.teacher_on = teacher
        self.manager = Manager(
            cfg,
            hz,
            self.map,
            self.ledger,
            replay,
            self.tab["attempts"],
            self.tab["requests"],
            self.rng,
            recover_embedding(self.run_dir),
            self.schemas,
        )
        self.manager.teacher_on = teacher
        self.f_win, self.psi, self.psi_hist = deque(maxlen=8), 0.0, deque(maxlen=PSI_HIST_S * hz)
        self.macro, self.macro_i = np.zeros((0, len(self.neutral)), np.int16), 0
        self.motor = cfg["teacher"].get("motor", {}).get("enabled", False)
        self.motor_wait_until = 0
        self.policy_trial_start, self.policy_trial_until, self.policy_trial_instance = 0, 0, 0
        self.practice_until = 0
        self.pending_macro = None
        self.entry_t, self.new_t, self.nc_t, self.nc_live, self.tap_t = 0, -(10**9), -1, False, -(10**9)
        self.nc_len, self.nc_end = 0, -(10**9)
        self.req_t, self.stuck_t, self.long_t, self.psi_x, self.lost_x = -(10**9), -(10**9), 0, False, False
        self.long_req_t, self.restart_t, self.restart_pending = 0, -(10**9), False
        self.p_succ, self.v_dis, self.lf, self.reacq, self.forced = 0.0, 0.0, np.zeros(16, np.float32), False, False
        if hasattr(adapter, "native"):
            adapter.native = []
        hints = getattr(adapter, "control_hints", ControlHints())
        self.pause_names, self.camera_names = set(hints.pause_controls), set(hints.camera_controls)
        self.confirm = self.buttons.get(hints.confirm_control)
        self.back, self.last_pause_t, self.measured_camera = None, -(10**9), set()
        self.motion = deque(maxlen=cfg["perception"]["nocontrol"]["window_ticks"])
        self.feature_ratio, self.last_inject = float("inf"), -(10**9)
        self.override_total = np.zeros(len(self.sizes), np.int64)
        self.macro_mask = np.zeros_like(self.macro, bool)
        self.current_candidates, self.proposal, self.result = [], None, None
        self.rollback = Rollback(self.run_dir, cfg)
        self.wall_ticks = deque([(time.time(), 0)])
        self.bootstrap_until = 0
        self.rate_stats, self.rate_t = {}, -self.hz * 60
        self.kernel = TickGraph(self)
        if self.running:
            self.staging = Staging(student, encoder.P, self.assessor)
        self.kernel.warmup()
        if self.running:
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
        if self.map_write is not None:
            self.map_write.join()
        self.write_stats(self.t)
        if self.error is not None:
            raise self.error

    def save_map(self, data):
        try:
            save_snapshot(data, self.run_dir / "map" / "snapshot.npz")
            self.snaps += 1
        except BaseException as e:
            self.error = e

    def node_desc(self, i):
        m = self.map
        return m.views[i, 0] if 0 <= i < m.next_id and m.merged_into[i] == -1 else None

    def kappa(self, f_start, f_now, goal_inputs, dt):
        return float(self.result["kappa"][0, 1])

    def reset_event(self):
        self.map.event(4)
        self.ledger.reset(self.t, self.map.cur)
        self.manager.on_event(dict(kind="reset"), self.t, self.map.cur, self.lf)
        self.tracker.clear_all()
        if self.rgb_tracker is not None:
            self.rgb_tracker.clear()
            self.rgb_frames.clear()
            self.rgb_pending = None
        self.macro, self.prev_ns, self.prev_id, self.a, self.lag_prev = self.macro[:0], None, -1, self.neutral, 0
        self.motor_wait_until = 0
        self.policy_trial_start, self.policy_trial_until, self.policy_trial_instance = 0, 0, 0
        self.practice_until = 0
        self.pending_macro = None
        self.restart_t, self.long_t, self.restart_pending = self.t, self.t, False
        self.bootstrap_until = self.t + self.hz * self.cfg["runtime"].get("bootstrap_wait_s", 0)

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
        clips = self.rd["clip_labels"].new()
        for ev in self.verifier.damage_labels(clips):
            self.boundary(ev, t, node)
        self.verifier.claims(clips, t, lambda after: self.replay.m["node_id"][after])
        self.manager.autonomy(t, self.v_dis, self.json_file("self_mode.json"))
        js = None if self.verifier.waiting(t) else self.json_file("strategy.json")
        if js is not None:
            self.forced |= self.manager.strategy(js, t, node, self.lf)
            gd = self.cfg["teacher"]["guards"]
            self.restart_pending = bool(
                js.get("restart")
                and js.get("t", -1) >= self.long_t
                and t - max(self.long_t, self.cal_t) >= (gd["stuck_long_min"] + gd["restart_after_min"]) * 60 * self.hz
                and t - self.restart_t >= gd["restart_cooldown_h"] * 3600 * self.hz
            )
        for ev in self.verifier.root_verify(
            self.rd["verify_labels"].new(), lambda tick: int(self.replay.m["node_id"][tick])
        ):
            self.long_t, self.restart_pending = t, False
            if ev["node"] >= 0:
                self.map.root_events_here[ev["node"]] += 1
        js = self.json_file("hud_schema.json")
        if js is not None:
            epoch = js.get("schema_t", js["t"])
            if epoch != self.raw_hud.schema_t:
                self.hud.schema([])
                self.verifier.root_.pending.clear()
                self.verifier.root_.seen.clear()
                self.label_last.clear()
                self.bar0_t = -(10**9)
            self.elements = list(js["elements"])[:8]
            self.boxes = [e["box_2d"] for e in self.elements]
            self.hud.schema(self.elements)
            self.raw_hud.set_schema(self.elements, epoch)
            self.root_slots = [int(s) for s in js.get("root_slots") or []]
            self.lives_slot = next((i for i, e in enumerate(self.elements) if e.get("lives")), -1)
            self.bars = [i for i, e in enumerate(self.elements) if e["type"] == "bar" and e["polarity"] == "+"]
        js = self.json_file("controls.json")
        if js is not None:
            self.confirm = self.buttons.get(js.get("confirm"), self.confirm)
            self.pause_names.update([js["pause"]] if js.get("pause") else [])
            self.camera_names.update(js.get("camera", []))
            self.back = js.get("back", self.back)
        js = self.json_file("narrative.json")
        if js is not None:
            self.ledger.narrative(t, js, self.map)
        if self.json_file("schemas.json") is not None:
            try:
                self.schemas.load(self.run_dir / "schemas")
            except Exception:
                pass
        g = self.manager.active
        for r in self.rd["macros"].new():
            if g is None or int(r["instance"]) != g.instance_id:
                continue
            if r["tgt_valid"].any():
                self.rebox(r["boxes"], r["tgt_feats"], r["tgt_valid"], int(r["sent_frame_t"]), t)
                for start, targets in ((0, g.targets), (3, g.hazards)):
                    for j in np.flatnonzero(r["tgt_valid"][start : start + 3]):
                        y1, x1, y2, x2 = r["boxes"][start + j]
                        target = dict(
                            box=[int(v) for v in (y1, x1, y2, x2)],
                            tgt_feat=r["tgt_feats"][start + j].astype(np.float32),
                            cx=(x1 + x2) / 2000,
                            cy=(y1 + y2) / 2000,
                            area=(int(y2) - int(y1)) * (int(x2) - int(x1)) / 1e6,
                            valid=1,
                            sent_frame_t=int(r["sent_frame_t"]),
                        )
                        if j < len(targets):
                            targets[j] = target
                        else:
                            targets.append(target)
            macro = json.loads(r["macro"].decode(errors="replace") or "[]")
            expiry = int(r["t"]) + self.cfg["teacher"]["live"]["stale_commit_window_s"] * self.hz
            self.pending_macro = (
                (g.instance_id, expiry, macro, int(r["sent_frame_t"]), int(r["instance"])) if macro else None
            )
        rows = self.rd["hud_labels"].new()
        if len(rows):
            self.raw_hud.labels(rows)
            rows = rows[rows["schema_t"] == self.raw_hud.schema_t]
            for r in rows:
                for s in np.flatnonzero(r["mask"][: len(self.elements)]):
                    self.hud.label(int(r["t"]), int(s), float(r["vals"][s]))
                    if r["hud_changed"] != 2:
                        self.change(int(r["t"]), int(s), float(r["vals"][s]), node)
            self.followups(rows, t, node)
        if self.verifier.waiting(t):
            self.pending_macro = None
            return
        self.forced |= self.manager.proposals(self.rd["contracts"].rows, self.tracked_box())
        kept, self.manager.kept = self.manager.kept, None
        if kept is not None and g is not None:
            sent = int(self.rd["contracts"].rows[kept.proposal_id]["sent_frame_t"])
            if kept.targets and kept.targets[0].get("valid"):
                if not np.array_equal(kept.targets[0]["tgt_feat"], self.tracker.templates[0].numpy()):
                    self.effects.reset()
                else:
                    self.effects.rebase()
                self.servo.reset(t)
            for j, target in enumerate(kept.targets):
                if target.get("valid"):
                    target["sent_frame_t"] = sent
                    self.tracker.set(j, target["tgt_feat"], (target["cx"], target["cy"]), sent)
                    if j == 0:
                        self.queue_rgb(target.get("box"), sent)
            if kept.targets:
                g.targets = kept.targets
            issued = int(self.rd["contracts"].rows[kept.proposal_id]["issued_t"])
            expiry = issued + self.cfg["teacher"]["live"]["stale_commit_window_s"] * self.hz
            self.pending_macro = (
                (
                    g.instance_id,
                    expiry,
                    kept.macro,
                    sent,
                    int(self.rd["contracts"].rows[kept.proposal_id]["tag_instance"]),
                )
                if kept.macro and not kept.stale
                else None
            )
        pending = getattr(self, "pending_macro", None)
        if pending is not None:
            if (
                g is None
                or g.instance_id != pending[0]
                or (
                    g.stale
                    and (
                        len(pending) < 5
                        or g.source != SOURCE.index("teacher")
                        or pending[4] != g.instance_id
                        or pending[3] < max(g.t_start, self.manager.reset_t)
                        or not pending[3]
                        <= (pending[1] - self.cfg["teacher"]["live"]["stale_commit_window_s"] * self.hz)
                        <= t
                    )
                )
                or g.age_ticks >= g.ttl_s * self.hz
                or self.forced
                or t >= pending[1]
            ):
                self.pending_macro = None
            elif (
                self.macro_i >= len(self.macro)
                and self.policy_trial_until <= 0
                and (self.cfg["teacher"].get("motor", {}).get("student_repeat_s", 0) <= 0 or t >= self.motor_wait_until)
            ):
                macro = guarded_macro(pending[2], self.tracked_box() is not None, self.motor) or []
                if macro and g.stale:
                    g.stale = 0
                    self.manager.table.rows["stale"][g.row] = 0
                self.control_trial(macro, t, g.instance_id)

    def rebox(self, boxes, templates, valid, sent, t):
        if valid[0]:
            if not np.array_equal(templates[0], self.tracker.templates[0].numpy()):
                self.effects.reset()
            else:
                self.effects.rebase()
            self.servo.reset(t)
        for j in np.flatnonzero(valid):
            y1, x1, y2, x2 = boxes[j]
            self.tracker.set(int(j), templates[j], ((x1 + x2) / 2000, (y1 + y2) / 2000), sent)
            if j == 0:
                self.queue_rgb(boxes[j], sent)
        if self.manager.active is not None:
            for j, target in enumerate(self.manager.active.targets):
                if valid[j]:
                    target["box"] = boxes[j].tolist()

    def queue_rgb(self, box, sent):
        if getattr(self, "rgb_tracker", None) is not None:
            self.rgb_pending = (None if box is None else np.asarray(box).copy(), sent)

    def apply_rgb(self):
        if self.rgb_pending is not None:
            box, sent = self.rgb_pending
            self.rgb_pending = None
            self.rgb_tracker.clear()
            frames = [(tick, rgb) for tick, rgb in self.rgb_frames if tick >= sent]
            if (
                box is not None
                and frames
                and frames[0][0] == sent
                and np.all(np.diff([tick for tick, _ in frames]) == 1)
            ):
                self.rgb_tracker.set(frames[0][1], box, sent)
                for tick, rgb in frames[1:]:
                    self.rgb_tracker.update(rgb, tick)
        tr, state = self.rgb_tracker, self.kernel.h["rgb_state"].numpy()
        state.fill(0)
        state[:8], state[8] = tr.tf, tr.active
        state[11:14] = tr.reacquired, tr.changed, tr.confidence
        self.kernel.h["rgb_hist"].copy_(torch.from_numpy(tr.area_hist))

    def calibrate(self, t):
        if self.pca is None:
            self.calib.push(getattr(self.adapter, "native", []))
            if t == self.fit_t:
                basis = self.run_dir / "initial" / "pca.pt"
                self.pca = PCA.load(basis, self.device) if basis.exists() else self.calib.fit(self.enc, self.device)
                self.calib.frames.clear()
                self.pca.save(self.run_dir / "pca.pt")
                self.kernel.pca(self.pca)
                if self.cfg["perception"]["tracker"].get("unwhitened_matching"):
                    self.tracker.set_scale(self.pca.W_p.float().norm(dim=0).reciprocal().cpu().numpy())
                torch.cuda.empty_cache()
                self.adapter.native = None

    def control_class(self, action):
        camera, translation, other, slot = False, False, False, 0
        for name, kind, n in self.adapter.action_spec.factors:
            if kind == "grid":
                if action[slot] != self.neutral[slot]:
                    cam = (
                        name in self.camera_names
                        or (slot, int(action[slot])) in self.measured_camera
                        or any(STICK.get(k) == action[slot] for k in self.camera_names)
                    )
                    camera |= cam
                    translation |= not cam
                slot += 1
            else:
                for j, control in enumerate(self.adapter.action_spec.names[name]):
                    if action[slot + j]:
                        cam = control in self.camera_names or (slot + j, 1) in self.measured_camera
                        camera |= cam
                        other |= not cam
                slot += n
        return translation, camera, camera and not translation and not other

    @property
    def births_per_min(self):
        return float(self.minutes[-1][0]) if self.minutes else 0.0

    def tracked_box(self):
        if getattr(self, "rgb_tracker", None) is not None:
            if not self.rgb_tracker.active or self.rgb_tracker.tf[3]:
                return None
            return [int(v) for v in self.rgb_tracker.box]
        if self.result is None or not self.result["tgt_mask"][0] or self.result["tfeats"][0, 3]:
            return None
        cx, cy, area = self.result["tfeats"][0, :3]
        if self.cfg["perception"]["servo"].get("require_positive_area", False) and area <= 0:
            return None
        r = np.sqrt(max(float(area), 0.0)) / 2
        return [int(np.clip(v * 1000, 0, 1000)) for v in (cy - r, cx - r, cy + r, cx + r)]

    def controllability(self, exposure, ambiguous):
        cfg, f = self.cfg["perception"]["nocontrol"], self.f_star
        if not ambiguous and self.pca is not None:
            self.motion.append((bool((exposure != self.neutral).any()), float(self.result["motion"][0])))
        positive = [v for pressed, v in self.motion if pressed]
        neutral = [v for pressed, v in self.motion if not pressed]
        self.feature_ratio = np.mean(positive) / max(np.mean(neutral), 1e-9) if positive and neutral else float("inf")
        if not ambiguous and 0 <= f < len(exposure) and exposure[f] != self.neutral[f]:
            logits = np.split(self.result["idm"][0], np.cumsum(self.sizes)[:-1])[f]
            p = np.exp(logits - logits.max())
            p = p[int(exposure[f])] / p.sum()
            self.ctrl = self.ctl["ema"] * self.ctrl + (1 - self.ctl["ema"]) * p
            low = self.armed and self.ctrl < cfg["ctrl_thresh"] and self.feature_ratio < cfg["feature_ratio_max"]
            self.n_low = self.n_low + 1 if low else 0
            if self.n_low >= cfg["ticks"] and not self.nocontrol:
                self.nocontrol = 1
                self.map.event(2)
        if not self.armed or self.ctrl > cfg["clear_ctrl"] or self.feature_ratio > cfg["feature_ratio_clear"]:
            self.nocontrol = self.n_low = 0

    def change(self, t, s, v, node, src=0):
        prev, prev_t = self.label_last.get((s, src), (None, -1))
        if t < prev_t:
            return
        self.label_last[(s, src)] = (v, t)
        if prev is None or s >= len(self.elements):
            return
        if v > prev and s in self.root_slots:
            self.verifier.root(t, s, self.elements[s]["name"], prev, v, node, src)
        if v < prev and s == self.lives_slot:
            self.verifier.lives_drop(t, s, self.elements[s]["name"], prev, v, node, src)

    def followups(self, rows, t, node, source=0):
        for ev in self.verifier.root_followups(rows, source):
            if ev["kind"] == "root_event":
                self.long_t, self.restart_pending = t, False
                if ev["node"] >= 0:
                    self.map.root_events_here[ev["node"]] += 1
            else:
                self.forced |= self.death(ev, t, node)

    def hud_reads(self, t, node):
        if not self.elements or t % self.hz != 6:
            return
        ent, val, bar = (self.result[k] for k in ("hud_entropy", "hud_value", "hud_bar"))
        row = dict(t=t, vals=np.zeros(8, np.float32), mask=np.zeros(8, np.uint8), hud_changed=2)
        for i, e in enumerate(self.elements):
            if e["type"] not in ("counter", "timer", "bar"):
                continue
            v = float(bar[i]) if e["type"] == "bar" else float(np.rint(val[i]))
            n = len(self.hud.chain[i][1])
            self.hud.head(t, i, v, float(ent[i]))
            pending = self.hud.pending[i]
            stable = pending is not None and pending[1] >= self.hud.stable
            if stable and self.hud.source(i, t) == 1:
                row["vals"][i], row["mask"][i] = v, 1
                if len(self.hud.chain[i][1]) > n:
                    self.change(t, i, v, node, 1)
        if row["mask"].any():
            self.followups([row], t, node, 1)

    def goal_inputs(self, t, node, tfeats, tmask, lag):
        g, nc = self.manager.active, self.nocontrol
        if g is None:
            self.cpu["goal_inputs"].zero_()
            self.cpu["desc_goal"].zero_()
            self.cpu["goal_is_place"].zero_()
            flags, target = np.zeros(32, np.float32), -1
            flags[LAG], flags[FLAG["nocontrol"]] = lag, nc
        else:
            target = int(g.target_node)
            d = self.node_desc(target) if target >= 0 else None
            self.cpu["goal_inputs"][0].copy_(torch.from_numpy(np.asarray(g.encoder_inputs, np.float32)))
            self.cpu["desc_goal"][0].copy_(torch.from_numpy(np.zeros(256, np.float32) if d is None else d))
            self.cpu["goal_is_place"][0] = bool(g.family == FAMILY.index("place") and d is not None)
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
                lag,
                int(g.target_source),
            )
        self.cpu["flags"][0].copy_(torch.from_numpy(flags.astype(np.float16)))
        return flags, target

    def ledger_inputs(self, t, node, nc):
        li, lm = self.ledger.tokens(t)
        self.cpu["ledger_in"][0].copy_(torch.from_numpy(li))
        self.cpu["ledger_mask"][0].copy_(torch.from_numpy(lm))
        if t % self.hz == 3:
            st = self.manager.stats(t)
            args = (
                t,
                node,
                self.map,
                st,
                int(self.teacher),
                int(self.manager.self_mode),
                nc,
                st["shelved"],
                self.births_per_min,
            )
            self.lf = np.asarray(self.ledger.flags(*args), np.float32)
        self.cpu["ledger_flags"][0].copy_(torch.from_numpy(self.lf.astype(np.float16)))

    def student_proposal(self, Fnp):
        o = self.result
        ty, su, el, k = np.split(o["contract"][0], [8, 14, 23])
        return dict(
            intent_next=o["intent"][0].copy(),
            type_logits=ty.copy(),
            succ_logits=su.copy(),
            elem_logits=el.copy(),
            k=float(k[0]),
            tnode=o["tnode"][0].copy(),
            grounder=(o["ground"][0].copy(), float(o["visible"][0])),
            F=Fnp,
            grid=(self.enc.R, self.enc.C),
            hud=[e["name"] for e in self.elements],
        )

    def eps_macro(self, t):
        e = self.cfg["teacher"]["eps_macro"]
        return e["start"] + (e["end"] - e["start"]) * min(1.0, t / self.hz / 60 / e["anneal_min"])

    def control_trial(self, macro, t, instance, teacher_macro=None):
        actions, mask = decode_macro(macro or [], self.adapter.action_spec, self.hz, self.motor)
        teacher_macro = self.rng.random() < self.eps_macro(t) if teacher_macro is None else teacher_macro
        self.policy_trial_start, self.policy_trial_until, self.policy_trial_instance = 0, 0, 0
        self.practice_until = 0
        self.pending_macro = None
        self.macro, self.macro_mask, self.macro_i = (actions, mask, 0) if teacher_macro else (actions[:0], mask[:0], 0)
        practice = (
            self.motor
            and self.cfg["teacher"].get("motor", {}).get("student_practice", False)
            and self.eps_macro(t) > 0
            and self.policy == "student"
            and instance > 0
            and 0 < len(actions) <= 5 * self.hz
        )
        if not teacher_macro and practice:
            self.macro, self.macro_mask, self.macro_i = actions[:0], mask[:0], 0
            self.policy_trial_start, self.policy_trial_until, self.policy_trial_instance = t, t + len(actions), instance
            self.motor_wait_until = 0
        motor = self.cfg["teacher"].get("motor", {})
        goal = self.manager.active if practice and motor.get("student_repeat_s", 0) > 0 else None
        if (
            practice
            and motor.get("student_repeat_s", 0) > 0
            and goal is not None
            and goal.instance_id == instance
            and goal.source == SOURCE.index("teacher")
            and not goal.stale
        ):
            left = max(0, int(goal.ttl_s * self.hz - goal.age_ticks))
            self.practice_until = t + min(left, round(motor.get("student_epoch_s", 30) * self.hz))
            self.policy_trial_instance = instance

    def policy_trial(self, t, goal):
        motor = self.cfg["teacher"].get("motor", {})
        epoch = getattr(self, "practice_until", 0)
        if epoch:
            left = 0 if goal is None else max(0, int(goal.ttl_s * self.hz - goal.age_ticks))
            if (
                goal is None
                or goal.instance_id != self.policy_trial_instance
                or goal.stale
                or left <= 0
                or self.forced
                or self.verifier.waiting(t)
                or t >= epoch
            ):
                self.policy_trial_until = 0
                self.practice_until = min(epoch, t + 1)
                self.motor_wait_until = max(self.motor_wait_until, t + 1)
                return False
            self.policy_trial_until = min(self.policy_trial_until, t + left, epoch)
        if self.policy_trial_until > 0:
            if t < self.policy_trial_start:
                return False
            if (
                t < self.policy_trial_until
                and goal is not None
                and not getattr(goal, "stale", False)
                and goal.instance_id == self.policy_trial_instance
            ):
                return True
            self.policy_trial_until = 0
            self.motor_wait_until = t + round(motor.get("settle_wait_s", 20) * self.hz)
            return False
        if getattr(self, "pending_macro", None) is not None:
            self.motor_wait_until = max(self.motor_wait_until, t + 1)
            return False
        repeat = min(5 * self.hz, round(motor.get("student_repeat_s", 0) * self.hz))
        if (
            epoch
            and repeat > 0
            and self.policy == "student"
            and self.eps_macro(t) > 0
            and not self.nocontrol
            and self.macro_i >= len(self.macro)
            and t >= max(self.motor_wait_until, self.policy_trial_start)
        ):
            self.policy_trial_start = t
            self.policy_trial_until = min(t + repeat, epoch, t + left)
            return True
        return False

    def macro_active(self):
        if (
            not getattr(self, "motor", False)
            and self.tracked_box() is not None
            and not self.macro_mask[:, list(self.buttons.values())].any()
        ):
            self.macro_i = len(self.macro)
        return self.macro_i < len(self.macro)

    def request(self, kind, reason, t, inst=0, text="", **kw):
        row = dict(t=t, kind=REQUEST_KIND.index(kind), reason=reason, instance=inst, before_t=0, after_t=0)
        row.update(n_attempts=0, shelved=0, text=text.encode()[:120], evidence=b"", **kw)
        self.tab["requests"].append(**row)

    def decide(self, t, node, hud_vals, hud_mask, at_boundary):
        if self.verifier.waiting(t):
            return
        at_boundary |= self.forced
        self.forced = False
        if node < 0 or (not at_boundary and t % self.hz):
            return
        ids = [
            i
            for i, c in enumerate(self.current_candidates)
            if (c.kind == "recover" or not self.manager.is_shelved(c, t))
            and (c.kind != "keep" or self.manager.active is not None)
            and (c.kind == "keep" or c.family != PLACE or self.map.hops(node, c.target_node) >= 2)
        ]
        cands = [self.current_candidates[i] for i in ids]
        if not cands:
            if t - self.req_t >= PROPOSAL_EVERY_S * self.hz:
                self.req_t = t
                self.request("LIVE", LIVE_REASON.index("proposal"), t)
            return
        qp = {}

        def score(enc):
            assert len(enc) == len(ids)
            qp["q"], qp["p"] = self.result["Q"][0, ids], self.result["succ"][0, ids]
            return qp["q"], qp["p"]

        pick = self.manager.decide(t, node, cands, score, at_boundary)
        if pick is None:
            return
        if pick in cands and "p" in qp:
            self.p_succ = float(qp["p"][cands.index(pick)])
        if (
            pick.kind == "teacher"
            and pick.proposal_id >= 0
            and self.verifier.before_switch(
                self.rd["contracts"].rows[pick.proposal_id], t, lambda after: self.replay.m["node_id"][after]
            )
        ):
            self.forced = True
            return
        pick = self.manager.preconditions(pick, node, hud_vals, hud_mask, self.map.hops)
        if pick is None:
            return
        inst = self.manager.commit(pick, t, node, self.lf, cands, self.eps_macro(t))
        self.on_commit(inst, t, node)

    def on_commit(self, inst, t, node):
        if inst.targets and inst.targets[0].get("valid"):
            if not np.array_equal(inst.targets[0]["tgt_feat"], self.tracker.templates[0].numpy()):
                self.effects.reset()
            else:
                self.effects.rebase()
        self.tracker.clear_all()
        self.queue_rgb(None, t)
        sent = int(self.rd["contracts"].rows[inst.proposal_id]["sent_frame_t"]) if inst.proposal_id >= 0 else t
        slots = list(inst.targets)[:3] + [None] * (3 - min(3, len(inst.targets))) + list(inst.hazards)[:3]
        for j, tg in enumerate(slots):
            if tg is not None and tg.get("valid"):
                self.tracker.set(j, tg["tgt_feat"], (tg["cx"], tg["cy"]), sent)
                if j == 0:
                    self.queue_rgb(tg.get("box"), sent)
        self.macro_i = 0
        macro = (
            self.manager.recover_macro(dict(pause_controls=sorted(self.pause_names), back=self.back))
            if inst.kind == "recover"
            else []
        )
        proposal = [] if getattr(inst, "stale", False) else inst.macro
        self.control_trial(
            macro or proposal, t + 1, getattr(inst, "instance_id", 0), bool(macro) or bool(inst.macro_run)
        )
        self.servo.reset(t)
        self.verifier.start(inst, t, node, self.f_window())
        self.psi_x = self.lost_x = False

    def f_window(self):
        return np.stack(self.f_win) if len(self.f_win) == self.f_win.maxlen else None

    def boundary(self, ev, t, node):
        if ev is None or (
            ev["kind"] == "life_lost_cleared"
            and any(not r["provisional"] for r in self.ledger.events("life_lost", ev["t"], ev["t"]))
        ):
            return False
        out = self.manager.on_event(ev, t, node, self.lf)
        if ev.get("kind") == "completion" and not ev.get("soft") and ev.get("success") != 1:
            self.long_t, self.restart_pending = t, False
            if node >= 0:
                self.map.mark_goal_use(node, "refresh", t)
                self.map.flags[node] |= 8
            if ev.get("crossing") and ev["node"] >= 0:
                self.map.verified(ev["node"])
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
        if (
            self.manager.recover_stuck_long
            or t - max(self.long_t, self.cal_t, self.long_req_t) >= gd["stuck_long_min"] * 60 * hz
        ):
            self.manager.recover_stuck_long = False
            self.long_req_t = t
            self.request("STRATEGY", 0, t)

    def death(self, ev, t, node):
        g = self.manager.active
        self.map.event(1)
        self.request("LIVE", LIVE_REASON.index("life_lost"), t, g.instance_id if g else 0)
        return self.boundary(ev, t, node)

    def life(self, t, node, prev_node, hud_vals, hud_mask):
        if any(hud_mask[b] and hud_vals[b] <= 0 for b in self.bars):
            self.bar0_t = t
        bar = t - self.bar0_t <= 5 * self.hz and self.ctrl < self.cfg["perception"]["nocontrol"]["ctrl_thresh"]
        edge = self.map.edges.get((prev_node, node)) if node != prev_node and prev_node >= 0 else None
        nc_len = t - self.nc_t if self.nc_t >= 0 else self.nc_len
        recent = self.nc_t >= 0 or t - self.nc_end <= self.cfg["map"]["teleport"]["jump_max_ticks"]
        tele = edge is not None and not edge[4] and nc_len >= 3 * self.hz and recent
        g = self.manager.active
        ev = self.verifier.life_lost(t, node, bar, tele, g is not None and g.type == TYPE.index("menu"))
        return self.death(ev, t, node) if ev is not None and not ev.get("provisional") else False

    def write_stats(self, t):
        g = self.manager.active
        end = min(t + 1, len(self.replay))
        start = max(0, end - 3600 * self.hz)
        window_s = (end - start) / self.hz
        per_hour = 3600 / max(window_s, 1 / self.hz)
        ledger = self.tab["ledger"].rows
        now = time.time()
        self.wall_ticks.append((now, end))
        window = self.cfg["runtime"]["rollback"]["window_min"] * 60
        while len(self.wall_ticks) > 1 and self.wall_ticks[1][0] <= now - window:
            self.wall_ticks.popleft()
        if t - self.rate_t >= 60 * self.hz:
            wall, first = self.wall_ticks[0]
            self.rate_stats = performance(self.replay, ledger, first, end, now - wall, self.sidecar.get("w_im", 0))
            if now - wall >= window:
                self.rollback.observe(now, self.rate_stats)
            self.rate_t = t
        recent = ledger[(ledger["t"] >= start) & (ledger["t"] < end)]
        completions = recent[recent["kind"] == KIND["completion"]]
        confirmed, soft, capped = {}, {}, {}
        for i, name in enumerate(SUCCESS):
            rows = completions[completions["success"] == i]
            confirmed[name] = {
                source: int(((rows["confirmation"] == level) & (rows["soft"] == 0)).sum()) * per_hour
                for level, source in enumerate(("code", "teacher", "kappa"))
            }
            soft[name] = int(rows["soft"].sum()) * per_hour
            capped[name] = int(((rows["soft"] == 0) & (rows["paid"] == 0)).sum()) * per_hour
        attempts = self.tab["attempts"].rows
        ended = attempts[(attempts["t_end"] >= start) & (attempts["t_end"] < end)]
        outcomes = {name: int((ended["outcome"] == i).sum()) for i, name in enumerate(OUTCOME)}
        ent, confidence = [], None
        if self.result is not None:
            for logits in np.split(self.result["logits"][0], np.cumsum(self.sizes)[:-1]):
                p = np.exp(logits - logits.max())
                p = (1 - self.student.unimix) * p / p.sum() + self.student.unimix / len(p)
                ent.append(float(-(p * np.log(p)).sum()))
            ent = np.log(self.sizes) if self.policy == "uniform" else np.asarray(ent)
            if end:
                ent[self.replay.m["pause_mask"][end - 1].astype(bool)] = 0
            ent = ent.tolist()
            node, view = self.result["selected"].astype(int)
            if node >= 0 and self.result["cos"][node, view] >= -1:
                confidence = float(self.result["cos"][node, view])
        d = dict(
            t=t,
            lag=self.n_lag,
            wall_late=self.n_wall_late,
            hud_raw_crops=self.raw_hud.stats(),
            rollback=self.rate_stats,
            rates_window_s=window_s,
            completions_per_hour=confirmed,
            soft_completions_per_hour=soft,
            capped_completions_per_hour=capped,
            root_events_per_hour=int((recent["kind"] == KIND["root_event"]).sum()) * per_hour,
            attempts_per_hour=int(((attempts["t_start"] >= start) & (attempts["t_start"] < end)).sum()) * per_hour,
            attempt_outcome_counts=outcomes,
            attempt_outcome_mix={name: count / max(1, len(ended)) for name, count in outcomes.items()},
            entropy_per_factor=ent,
            loc_confidence=confidence,
            psi=self.psi,
            idm_armed=self.armed,
            last_pause_t=self.last_pause_t,
            intent_next=[] if self.proposal is None else self.proposal["intent_next"].tolist(),
            target_tracked=self.tracked_box() is not None,
            target_box=self.tracked_box(),
            feature_ratio=self.feature_ratio if np.isfinite(self.feature_ratio) else None,
            tick_host_syncs=self.kernel.syncs,
            servo_eps=self.servo.eps,
            servo_handoffs=self.servo.handoffs,
            servo_interruptions=self.servo.interruptions,
            trust_resets=0 if self.result is None else int(self.result["trust_resets"].sum()),
            override_fractions=(self.override_total / max(t + 1, 1)).tolist(),
            student_eligible=eligible(self.manager.validation, self.cfg["manager"]["student_eligibility"]),
            self_mode=self.manager.self_mode,
            self_mode_until=self.manager.self_mode_until,
            lambda_self=self.manager.lambda_self,
            student_validation=self.manager.validation,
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
            self.applies, self.actions = [(0, self.prev_ns)], {0: self.neutral}
        self.applies += [(k.command_id, k.apply_ns) for k in self.adapter.acks()]
        expo, amb = resolve(self.applies, self.prev_ns, frame.capture_ns, self.dominant)
        a_exp = self.actions.get(expo, self.neutral)
        keep = max(k for k, (_, ns) in enumerate(self.applies) if ns <= frame.capture_ns)
        for cid, _ in self.applies[:keep]:
            self.actions.pop(cid, None)
        self.applies = self.applies[keep:]
        stale, prev_node = frame.frame_id == self.prev_id, self.map.cur
        realtime = getattr(self.adapter, "realtime", True)
        repeat = int(stale or (realtime and self.lag_prev))
        self.calibrate(t)
        self.verifier.t, self.verifier.teacher_on = t, self.teacher
        rgb_prior, rgb_prior_active = np.zeros(8, np.float32), 0
        if self.rgb_tracker is not None:
            self.rgb_frames.append((t, frame.rgb.copy()))
            rgb_prior = self.rgb_tracker.update(frame.rgb, t).copy()
            rgb_prior_active = int(self.rgb_tracker.active)
        if t % self.hz == 0:
            self.ingest(t, prev_node)
        if self.rgb_tracker is not None:
            self.apply_rgb()
        hud_vals, hud_mask, hud_src = self.hud.current(t)
        old_tf = np.zeros((6, 8), np.float32) if self.result is None else self.result["tfeats"]
        old_mask = np.zeros(6, np.uint8) if self.result is None else self.result["tgt_mask"]
        _, target = self.goal_inputs(t, prev_node, old_tf, old_mask, repeat)
        nb = self.map.neighborhood(prev_node, target, t) if prev_node >= 0 else NB0
        if prev_node >= 0:
            for key, name in (("node_desc", "desc"), ("node_feats", "feats"), ("adj", "adj"), ("nmask", "nmask")):
                self.cpu[key][0].copy_(torch.from_numpy(nb[name]))
        self.ledger_inputs(t, prev_node, self.nocontrol)
        self.current_candidates = (
            self.manager.candidates(t, prev_node, self.proposal, False, self.births_per_min) if prev_node >= 0 else []
        )
        kg = self.kernel
        kg.h["effect_reset"].fill_(self.effects.reset_pending)
        self.effects.reset_pending = False
        kg.h["mgr_desc"].zero_()
        if prev_node >= 0:
            kg.h["mgr_desc"][0].copy_(torch.from_numpy(self.map.views[prev_node, 0]))
        kg.h["candidates"].zero_()
        for i, cand in enumerate(self.current_candidates):
            kg.h["candidates"][0, i].copy_(torch.as_tensor(cand.encoder_inputs))
        kg.h["rgb"][0].copy_(torch.from_numpy(frame.rgb.copy()))
        crops, hmask = hud.crops(frame.rgb, self.boxes)
        self.raw_hud.push(t, crops, hmask)
        kg.h["crops"][0].copy_(torch.from_numpy(crops).permute(0, 3, 1, 2))
        self.cpu["hud_mask"][0].copy_(torch.from_numpy(hmask))
        kg.h["hud_vals"].copy_(torch.from_numpy(hud_vals))
        kg.h["hud_mask"].copy_(torch.from_numpy(hud_mask))
        hops = self.map.hops(prev_node, target) if prev_node >= 0 and target >= 0 else -1
        kg.h["tail"].copy_(
            torch.tensor(
                [hops / 10 if hops >= 0 else -1, float(t - self.new_t <= NEW_RECENT), (t - self.entry_t) / 100, 0]
            )
        )
        if self.verifier.f0 is not None:
            kg.h["before"].copy_(torch.from_numpy(self.verifier.f0))
        kg.h["dt"].fill_((t - self.verifier.t0) / self.hz)
        kg.h["tick"].fill_(t)
        kg.h["exposure"].copy_(torch.from_numpy(a_exp))
        kg.h["ambiguous"].fill_(bool(amb))
        pause = np.zeros(len(self.sizes), bool)
        for name in self.pause_names:
            if name in self.buttons:
                pause[self.buttons[name]] = True
        kg.h["pause"][0].copy_(torch.from_numpy(pause))
        self.cpu["a_prev"][0].copy_(torch.from_numpy(self.a))
        kg.map(self.map)
        tr, cam, only = self.control_class(a_exp)
        kg.h["map_mode"].fill_(0 if amb else 2 if only else int(tr))
        kg.h["loc_enabled"].fill_(self.loc_on)
        o = self.result = kg.replay()
        self.tracker.sync(o["tracker"], o["tracker_hist"], o["tracker_counts"], t)
        self.reacq |= bool(o["tracker"][0, 11])
        Fnp, cnp, desc = o["F"][0], o["c"][0], o["desc"][0]
        self.measured_camera = {
            (int(np.flatnonzero(a != self.neutral)[0]), int(a[a != self.neutral][0]))
            for a in self.servo.actions[o["camera"].astype(bool)]
        }
        translation, camera, camera_only = tr, cam, only
        node, view, new = prev_node, self.map.view_idx, 0
        if self.pca is not None:
            if t < self.cal_t:
                self.calib.push_cos(desc, translation and not amb, camera)
            elif self.map.tau_loc is None:
                self.map.calibrate(self.calib.samples, desc, t)
                node, view, new = self.map.cur, 0, 1
            else:
                cos = np.full((self.map.next_id, self.map.cfg["max_views"]), -2, np.float32)
                valid = kg.map_ids >= 0
                cos[kg.map_ids[valid]] = o["cos"][valid]
                node, view, new = self.map.localize(
                    desc,
                    self.loc if self.loc_on else None,
                    t,
                    translation and not amb,
                    camera_only and not amb,
                    cos,
                    selected=(
                        int(kg.map_ids[int(o["selected"][0])]) if o["selected"][0] >= 0 else -1,
                        int(o["selected"][1]),
                    ),
                )
            self.n_moving += bool(translation and not amb and t >= self.cal_t)
            if self.n_moving >= 60 * self.hz:
                births = self.map.births - self.births0
                self.map.minute(births)
                self.minutes.append((births, t, self.map.tau_loc))
                self.births0, self.n_moving = self.map.births, 0
        if node != prev_node:
            self.entry_t = t
        self.controllability(a_exp, amb)
        self.hud_reads(t, node)
        self.loc, self.psi = o["loc"][0].copy(), float(o["psi"].reshape(-1)[0])
        self.f_win.append(o["f"].copy())
        self.psi_hist.append(self.psi)
        self.proposal = self.student_proposal(Fnp.copy())
        tgt_feat, tfeats, tmask = o["tgt_feat"], o["tfeats"], o["tgt_mask"]
        g, nc = self.manager.active, self.nocontrol
        scripted = self.script is not None and t < len(self.script)
        macro_on = self.macro_active()
        policy_on = self.policy_trial(t, g)
        if macro_on or policy_on or (g is not None and tmask[0] and not tfeats[0, 3] and tfeats[0, 2] > 0):
            self.bootstrap_until = 0
        a, mu, override, sources = o["a"][0].astype(np.int16), o["mu"][0].copy(), np.zeros(len(self.sizes), bool), set()
        if self.policy == "uniform":
            a, mu = (self.rng.random(len(self.sizes)) * self.sizes).astype(np.int16), self.uniform_lp.copy()
            a[pause], mu[pause] = 0, 0
        if scripted:
            a, override[:] = self.script[t].copy(), True
            sources.add("probe")
        elif self.verifier.waiting(t):
            a, override[:] = self.neutral.copy(), True
            sources.add("injected")
        elif repeat:
            a, override[:] = self.a.copy(), True
            sources.add("injected")
        elif t < self.bootstrap_until:
            a, override[:] = self.neutral.copy(), True
            sources.add("injected")
        elif self.motor and not macro_on and not policy_on and t < self.motor_wait_until:
            a, override[:] = self.neutral.copy(), True
            sources.add("injected")
        elif policy_on:
            pass
        else:
            cameras = np.array([self.control_class(a)[2] for a in self.servo.actions])
            steer = (
                None
                if macro_on and self.motor
                else self.servo.act(
                    t,
                    0 if g is None else g.instance_id,
                    "" if g is None else TYPE[g.type],
                    tfeats[0],
                    tmask[0],
                    self.reacq,
                    o["effects"],
                    o["effect_count"],
                    o["trusted"].astype(bool),
                    cameras,
                )
            )
            self.reacq = False
            if steer is not None:
                a, mask = compose(
                    a, steer, self.neutral, self.cfg["perception"]["servo"].get("isolated_actions", False)
                )
                override |= mask
                sources.add("servo")
            if macro_on:
                mask = self.macro_mask[self.macro_i]
                a[mask], override[mask] = self.macro[self.macro_i, mask], True
                self.macro_i += 1
                sources.add("macro")
                if self.motor:
                    self.motor_wait_until = t + round(self.cfg["teacher"]["motor"].get("settle_wait_s", 20) * self.hz)
            c = self.cfg["perception"]["nocontrol"]
            if (
                self.ctrl < c["ctrl_thresh"]
                and not macro_on
                and steer is None
                and t - self.last_inject >= c["neutral_injection_every"]
            ):
                a, override[:], self.last_inject = self.neutral.copy(), True, t
                sources.add("injected")
        if (
            not self.verifier.waiting(t)
            and nc
            and self.confirm is not None
            and t - self.tap_t >= self.ctl["confirm_tap_period_s"] * self.hz
        ):
            a[self.confirm], override[self.confirm], self.tap_t = 1, True, t
            sources.add("injected")
        if policy_on and override.any():
            self.policy_trial_until = 0
            self.motor_wait_until = t + round(self.cfg["teacher"]["motor"].get("settle_wait_s", 20) * self.hz)
        mu[override] = 0
        if (a[pause] != 0).any():
            self.last_pause_t = t
        self.override_total += override
        cmd = self.adapter.set_pad(a, self.tap_frames)
        self.actions[cmd] = a.copy()
        at_boundary = self.life(t, node, prev_node, hud_vals, hud_mask)
        for ev in self.verifier.provisional_due(t):
            at_boundary |= self.death(ev, t, node) if ev["kind"] == "life_lost" else self.boundary(ev, t, node)
        at_boundary |= self.boundary(self.verifier.resolve(), t, node)
        if g is not None and self.manager.active is g:
            at_boundary |= self.boundary(
                self.verifier.check(
                    g, t, node, new, nc, self.ctrl, self.psi, self.map.hops, self.teacher, self.f_window()
                ),
                t,
                node,
            )
        else:
            self.verifier.hist.append(int(node))
        at_boundary |= (
            not self.verifier.waiting(t)
            and self.manager.tick(
                t,
                node,
                nc,
                self.lf,
                idm_armed=self.armed,
                ctrl=self.ctrl,
                pause_recent=t - self.last_pause_t <= 5 * self.hz,
            )
            is not None
        )
        if self.manager.active is None and self.verifier.inst is not None:
            self.verifier.start(None, t, node, None)
        self.triggers(t, node, new, nc, tfeats, tmask)
        if not scripted:
            self.decide(t, node, hud_vals, hud_mask, at_boundary)
        self.ms = (time.perf_counter() - t0) * 1e3
        lag, i = int(stale or (realtime and self.ms > self.lag_budget)), len(self.replay)
        if i % 16 == 0:
            self.replay.append_hz(i, o["h"][0], o["z"][0])
        jpg = cv2.imencode(".jpg", frame.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        self.replay.append_jpeg(i, jpg.tobytes())
        source = "mixed" if len(sources) > 1 else next(iter(sources), "none")
        self.replay.append(
            t=t,
            capture_ns=frame.capture_ns,
            F=Fnp,
            c=cnp,
            desc=desc,
            hud_feat=o["hud_feat"][0],
            hud_mask=hmask,
            hud_vals=hud_vals,
            hud_val_mask=hud_mask,
            hud_source=hud_src,
            tgt_feat=tgt_feat,
            tgt_mask=tmask,
            tfeats=tfeats,
            rgb_prior=rgb_prior,
            rgb_prior_active=rgb_prior_active,
            a=a,
            a_exposure=a_exp,
            ambiguous=amb,
            mu_logprob=mu,
            logits=o["logits"][0],
            flags=o["flags"][0],
            lag=lag,
            scripted=int(override.any()),
            scripted_source=SCRIPTED_SOURCE.index(source),
            motor_trial=int(policy_on and not override.any() and source == "none"),
            override_mask=override,
            pause_mask=pause,
            nocontrol=nc,
            pre_pca=int(self.pca is None),
            node_id=node,
            view_idx=view,
            new_node=new,
            visits=int(self.map.visits[node]) if node >= 0 else 0,
            planner_ids=nb["ids"],
            planner_feats=nb["feats"],
            planner_adj=nb["adj"],
            target_source=0 if g is None else g.target_source,
            goal_instance_id=0 if g is None else g.instance_id,
            cmd_id=cmd,
            ledger_flags=self.lf,
            psi=self.psi,
            ms=self.ms,
        )
        if t >= self.cal_t and t % self.snap_every == 0:
            if self.map_write is not None:
                self.map_write.join()
            self.map_write = threading.Thread(target=self.save_map, args=(self.map.snapshot(),), daemon=True)
            self.map_write.start()
        self.v_dis = abs(float(o["V"][0, 0] - o["V"][1, 0])) / max(1, float(self.sidecar.get("S", 1)))
        if t % self.hz == 0:
            self.write_stats(t)
        self.ms = (time.perf_counter() - t0) * 1e3
        wall_late = int(self.ms > self.lag_budget)
        lag = self.replay.m["lag"][i] = int(stale or (realtime and wall_late))
        self.replay.m["ms"][i] = self.ms
        self.n_wall_late += wall_late
        self.a, self.prev_ns, self.prev_id, self.lag_prev = a, frame.capture_ns, frame.frame_id, lag
        self.t, self.n_lag, self.n_nocontrol = t + 1, self.n_lag + lag, self.n_nocontrol + nc
        return dict(ms=self.ms, lag=lag)

    def swap(self):
        t0 = time.perf_counter()
        while self.staging.n < self.ring.n and time.perf_counter() - t0 < 0.01:
            time.sleep(0)
        if self.staging.n == self.ring.n:
            self.swaps.append(self.staging.swap(self.flat, self.state, self.gen, self.aflat))
            self.kernel.loc_prev.copy_(self.staging.out["loc"][0])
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
            wall_late=self.n_wall_late,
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
            wall_late=self.n_wall_late,
            swaps=list(self.swaps),
        )
