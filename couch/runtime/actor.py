import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.memory.topomap import TopoMap
from couch.perception.exposure import resolve
from couch.runtime import calib
from couch.runtime.publish import Ring, Staging, capture, flatten_params, inputs
from couch.student.goal_encoder import FLAG

NEUTRAL = np.array([12] + [0] * 14, np.int16)
LAG = FLAG["lag"]
ZEROS = dict(
    hud_feat=np.zeros((8, 128), np.float16),
    hud_mask=np.zeros(8, np.uint8),
    hud_vals=np.zeros(8, np.float32),
    hud_val_mask=np.zeros(8, np.uint8),
    hud_source=np.zeros(8, np.uint8),
    tgt_feat=np.zeros((6, 128), np.float16),
    tgt_mask=np.zeros(6, np.uint8),
    tfeats=np.zeros((6, 8), np.float32),
    goal_instance_id=0,
    target_source=0,
)
NB0 = dict(ids=np.full(32, -1, np.int32), feats=np.zeros((32, 6), np.float32), adj=np.zeros((32, 32), np.uint8))


class Actor:
    def __init__(
        self, cfg, adapter, encoder, student, replay, device, run_dir, policy="uniform", publish_dir=None, script=None
    ):
        r, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
        self.tick_ns, self.tap_frames, self.hz, self.ctl = (
            1_000_000_000 // hz,
            r["tap_frames"],
            hz,
            r["controllability"],
        )
        self.lag_budget, self.dominant = r["lag_budget_ms"], r["exposure"]["dominant_frac"]
        self.adapter, self.enc, self.student, self.replay, self.script = adapter, encoder, student, replay, script
        self.device, self.policy, self.publish_dir = torch.device(device), policy, publish_dir
        self.run_dir = Path(run_dir)
        self.sizes = np.array(student.sizes)
        self.uniform_lp = np.log(1 / self.sizes).astype(np.float32)
        self.x = inputs(encoder.P, self.device)
        self.state = student.init_state(1, self.device)
        self.flat = flatten_params(student.to(torch.bfloat16))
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
        self.births0, self.n_moving, self.minutes, self.snaps = 0, 0, [], 0
        (self.run_dir / "map").mkdir(parents=True, exist_ok=True)
        if hasattr(adapter, "native"):
            adapter.native = []
        if self.running:
            self.staging = Staging(student, encoder.P)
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

    def reset_event(self):
        self.map.event(4)
        self.prev_ns, self.prev_id, self.a, self.lag_prev = None, -1, NEUTRAL, 0

    def perceive(self, frame, t, moving):
        if self.pca is None:
            self.calib.push(getattr(self.adapter, "native", []))
            if t != self.fit_t:
                return None, -1, -1, 0
            self.pca = self.calib.fit(self.enc, self.device)
            self.pca.save(self.run_dir / "pca.pt")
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
        desc, node, view, new = self.perceive(frame, t, a_exp[0] != NEUTRAL[0])
        if desc is None:
            self.x["F"].zero_()
            self.x["c"].zero_()
            desc = np.zeros(256, np.float16)
        nb = self.map.neighborhood(node, -1, t) if node >= 0 else NB0
        if node >= 0:
            self.x["node_desc"][0].copy_(torch.from_numpy(nb["desc"]))
            self.x["node_feats"][0].copy_(torch.from_numpy(nb["feats"]))
            self.x["adj"][0].copy_(torch.from_numpy(nb["adj"]))
            self.x["nmask"][0].copy_(torch.from_numpy(nb["nmask"]))
        scripted = self.script is not None and t < len(self.script)
        flags, nc = np.zeros(32, np.float16), self.nocontrol
        flags[LAG], flags[FLAG["macro"]], flags[FLAG["nocontrol"]] = repeat, scripted, nc
        self.x["flags"][0].copy_(torch.from_numpy(flags))
        self.x["a_prev"][0].copy_(torch.from_numpy(self.a))
        self.graph.replay()
        self.controllability()
        self.loc = self.out["loc"][0].float().cpu().numpy()
        if scripted:
            a, mu = self.script[t], np.zeros(15, np.float32)
        elif repeat:
            a, mu = self.a, np.zeros(15, np.float32)
        elif self.policy == "uniform":
            a, mu = (self.rng.random(15) * self.sizes).astype(np.int16), self.uniform_lp
        else:
            a, mu = self.out["a"][0].to(torch.int16).cpu().numpy(), self.out["mu_logprob"][0].cpu().numpy()
        cmd = self.adapter.set_pad(a, self.tap_frames)
        self.actions[cmd] = a
        lag = int(stale or (time.perf_counter() - t0) * 1e3 > self.lag_budget)
        i = len(self.replay)
        if i % 16 == 0:
            self.replay.append_hz(i, self.out["h"][0].cpu().numpy(), self.out["z"][0].cpu().numpy())
        jpg = cv2.imencode(".jpg", frame.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        self.replay.append_jpeg(i, jpg.tobytes())
        self.replay.append(
            t=t,
            capture_ns=frame.capture_ns,
            F=self.x["F"][0].cpu().numpy(),
            c=self.x["c"][0].cpu().numpy(),
            desc=desc,
            a=a,
            a_exposure=a_exp,
            ambiguous=amb,
            mu_logprob=mu,
            logits=self.out["logits"][0].cpu().numpy(),
            flags=flags,
            lag=lag,
            macro=int(scripted),
            nocontrol=nc,
            pre_pca=int(self.pca is None),
            node_id=node,
            view_idx=view,
            new_node=new,
            visits=int(self.map.visits[node]) if node >= 0 else 0,
            planner_ids=nb["ids"],
            planner_feats=nb["feats"],
            planner_adj=nb["adj"],
            cmd_id=cmd,
            **ZEROS,
        )
        self.ring.push(self.x)
        if t >= self.cal_t and t % self.snap_every == 0:
            self.map.save(self.run_dir / "map" / "snapshot.npz")
            self.snaps += 1
        self.a, self.prev_ns, self.prev_id, self.lag_prev = a, frame.capture_ns, frame.frame_id, lag
        self.t, self.n_lag, self.n_nocontrol = t + 1, self.n_lag + lag, self.n_nocontrol + nc
        self.ms = (time.perf_counter() - t0) * 1e3
        return dict(ms=self.ms, lag=lag)

    def swap(self):
        t0 = time.perf_counter()
        while self.staging.n < self.ring.n and time.perf_counter() - t0 < 0.01:
            time.sleep(0)
        if self.staging.n == self.ring.n:
            self.swaps.append(self.staging.swap(self.flat, self.state, self.gen))
            self.pending = False
            sc = self.staging.sidecar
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
        )

    def run(self, n_ticks, pace=True):
        ms, due = [], time.perf_counter()
        for _ in range(n_ticks):
            if self.pending:
                self.swap()
            ms.append(self.tick()["ms"])
            due += self.tick_ns / 1e9
            if pace:
                time.sleep(max(0.0, due - time.perf_counter()))
        ms = np.array(ms)
        return dict(
            p50=float(np.percentile(ms, 50)),
            p99=float(np.percentile(ms, 99)),
            mean=float(ms.mean()),
            max=float(ms.max()),
            lag=self.n_lag,
            swaps=list(self.swaps),
        )
