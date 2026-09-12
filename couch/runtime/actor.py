import threading
import time

import cv2
import numpy as np
import torch

from couch.perception.exposure import resolve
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
    macro=0,
    nocontrol=0,
    goal_instance_id=0,
    node_id=-1,
    view_idx=-1,
    new_node=0,
    visits=0,
    planner_ids=np.full(32, -1, np.int32),
    planner_feats=np.zeros((32, 6), np.float16),
    planner_adj=np.zeros((32, 32), np.uint8),
    target_source=0,
)


class Actor:
    def __init__(self, cfg, adapter, encoder, pca, student, replay, device, policy="uniform", publish_dir=None):
        r = cfg["runtime"]
        self.tick_ns, self.tap_frames = 1_000_000_000 // r["tick_hz"], r["tap_frames"]
        self.lag_budget, self.dominant = r["lag_budget_ms"], r["exposure"]["dominant_frac"]
        self.adapter, self.enc, self.pca, self.student, self.replay = adapter, encoder, pca, student, replay
        self.device, self.policy, self.publish_dir = torch.device(device), policy, publish_dir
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
        self.a, self.ms, self.t, self.n_lag, self.swaps = NEUTRAL, 0.0, 0, 0, []
        self.lag_prev, self.error, self.pending, self.running = 0, None, False, publish_dir is not None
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

    def tick(self):
        if self.error is not None:
            raise self.error
        t0 = time.perf_counter()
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
        if self.pca is None:
            F, c, desc = (self.x["F"].zero_(), self.x["c"].zero_(), torch.zeros(1, 256, dtype=torch.float16))
        else:
            F, c, desc = self.pca(*self.enc.one(frame.rgb))
            self.x["F"].copy_(F)
            self.x["c"].copy_(c)
        flags = np.zeros(32, np.float16)
        flags[LAG] = repeat
        self.x["flags"][0].copy_(torch.from_numpy(flags))
        self.x["a_prev"][0].copy_(torch.from_numpy(self.a))
        self.graph.replay()
        if repeat:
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
            t=self.t,
            capture_ns=frame.capture_ns,
            F=F[0].cpu().numpy(),
            c=c[0].cpu().numpy(),
            desc=desc[0].cpu().numpy(),
            a=a,
            a_exposure=a_exp,
            ambiguous=amb,
            mu_logprob=mu,
            logits=self.out["logits"][0].cpu().numpy(),
            flags=flags,
            lag=lag,
            pre_pca=int(self.pca is None),
            cmd_id=cmd,
            **ZEROS,
        )
        self.ring.push(self.x)
        self.a, self.prev_ns, self.prev_id, self.lag_prev = a, frame.capture_ns, frame.frame_id, lag
        self.t, self.n_lag = self.t + 1, self.n_lag + lag
        self.ms = (time.perf_counter() - t0) * 1e3
        return dict(ms=self.ms, lag=lag)

    def swap(self):
        t0 = time.perf_counter()
        while self.staging.n < self.ring.n and time.perf_counter() - t0 < 0.01:
            time.sleep(0)
        if self.staging.n == self.ring.n:
            self.swaps.append(self.staging.swap(self.flat, self.state, self.gen))
            self.pending = False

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
