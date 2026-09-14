import copy
import json
import os
import threading
import time
from pathlib import Path

import torch

from couch.student.model import logprob, sample

CHUNK = 4 << 20
X_SPEC = {
    "F": ((300, 128), torch.float16),
    "c": ((192,), torch.float16),
    "hud_feat": ((8, 128), torch.float16),
    "hud_mask": ((8,), torch.uint8),
    "tgt_feat": ((6, 128), torch.float16),
    "tfeats": ((6, 8), torch.float32),
    "tgt_mask": ((6,), torch.uint8),
    "goal_inputs": ((945,), torch.float16),
    "flags": ((32,), torch.float16),
    "node_desc": ((32, 256), torch.float16),
    "node_feats": ((32, 6), torch.float16),
    "adj": ((32, 32), torch.uint8),
    "nmask": ((32,), torch.uint8),
    "desc_cur": ((256,), torch.float16),
    "desc_goal": ((256,), torch.float16),
    "goal_is_place": ((), torch.bool),
    "ledger_in": ((8, 520), torch.float16),
    "ledger_mask": ((8,), torch.uint8),
    "ledger_flags": ((16,), torch.float16),
}


def inputs(P, device, neutral):
    x = {k: torch.zeros(1, *s, dtype=d, device=device) for k, (s, d) in X_SPEC.items()}
    x["F"] = torch.zeros(1, P, 128, dtype=torch.float16, device=device)
    x["a_prev"] = torch.as_tensor(neutral, device=device).short()[None]
    return x


def state_tensors(state):
    return [state[k] for k in ("h", "z", "F_prev", "t")] + list(state["ring"])


def flatten_params(module):
    ps = list(module.parameters())
    flat = torch.empty(sum(p.numel() for p in ps), dtype=ps[0].dtype, device=ps[0].device)
    off = 0
    for p in ps:
        n = p.numel()
        flat[off : off + n].copy_(p.data.reshape(-1))
        p.data = flat[off : off + n].view(p.shape)
        off += n
    return flat


def capture(student, x, state, gen):
    ac = torch.autocast("cuda", torch.bfloat16, cache_enabled=False)
    s = torch.cuda.Stream(x["F"].device)
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), ac:
        for _ in range(3):
            student.step(x, state, gen)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    g.register_generator_state(gen)
    with torch.cuda.graph(g, stream=s), ac:
        out, _ = student.step(x, state, gen)
        a = sample(out["pi_logits"], student.unimix, gen)
        out["a"], out["mu_logprob"] = a, logprob(out["pi_logits"], a, student.unimix)
        out["logits"] = torch.cat(out["pi_logits"], -1).half()
    for v in state_tensors(state):
        v.zero_()
    return g, out


def replace(tmp, dst):
    for _ in range(50):
        try:
            return os.replace(tmp, dst)
        except PermissionError:
            time.sleep(0.01)
    os.replace(tmp, dst)


def write_blob(flat, sidecar, d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    v = int((d / "version").read_text()) + 1 if (d / "version").exists() else 1
    blob = flat.detach().to(torch.bfloat16).contiguous().cpu().view(torch.int16).numpy()
    (d / "blob.tmp").write_bytes(blob.tobytes())
    replace(d / "blob.tmp", d / f"blob-{v}.bin")
    (d / "sidecar.tmp").write_text(json.dumps(dict(sidecar, version=v)))
    replace(d / "sidecar.tmp", d / f"sidecar-{v}.json")
    (d / "version.tmp").write_text(str(v))
    replace(d / "version.tmp", d / "version")
    for old in (d / f"blob-{v - 2}.bin", d / f"sidecar-{v - 2}.json"):
        try:
            old.unlink(missing_ok=True)
        except PermissionError:
            pass
    return v


class Ring:
    def __init__(self, x, L=128):
        self.x = {k: torch.zeros(L, *v.shape[1:], dtype=v.dtype, device=v.device) for k, v in x.items()}
        self.L, self.n, self.lock = L, 0, threading.Lock()

    def push(self, x):
        with self.lock:
            for k, v in self.x.items():
                v[self.n % self.L].copy_(x[k][0])
            self.n += 1

    def read(self, i, x):
        for k, v in self.x.items():
            x[k][0].copy_(v[i % self.L])

    def snapshot(self):
        with self.lock:
            r = copy.copy(self)
            r.x = {k: v.clone() for k, v in self.x.items()}
            torch.cuda.current_stream().synchronize()
        return r


class Staging:
    def __init__(self, live, P, assessor=None):
        self.student = copy.deepcopy(live)
        self.flat = flatten_params(self.student)
        self.device = self.flat.device
        self.stream = torch.cuda.Stream(self.device)
        self.x = inputs(P, self.device, live.neutral)
        self.state = self.student.init_state(1, self.device)
        self.gen = torch.Generator(self.device)
        self.gen.manual_seed(0)
        self.graph, self.out = capture(self.student, self.x, self.state, self.gen)
        self.aflat = None if assessor is None else flatten_params(copy.deepcopy(assessor))
        n = self.flat.numel() + (0 if self.aflat is None else self.aflat.numel())
        self.host = torch.empty(n, dtype=torch.int16).pin_memory()
        self.version, self.sidecar, self.n = 0, {}, 0

    def poll(self, d):
        d = Path(d)
        try:
            v = int((d / "version").read_text())
            if v <= self.version:
                return False
            self.sidecar = json.loads((d / f"sidecar-{v}.json").read_text())
            if self.sidecar["version"] != v:
                raise ValueError("publish sidecar version mismatch")
            with open(d / f"blob-{v}.bin", "rb") as f:
                n = f.readinto(self.host.numpy())
        except (OSError, ValueError):
            return False
        ns = self.flat.numel()
        if n not in (ns * 2, self.host.numel() * 2):
            raise RuntimeError(f"blob.bin holds {n} bytes, the live model needs {ns * 2} or {self.host.numel() * 2}")
        src = self.host.view(torch.bfloat16)
        parts = [(self.flat, src[:ns])] + ([(self.aflat, src[ns:])] if n > ns * 2 else [])
        with torch.cuda.stream(self.stream):
            for dst, s in parts:
                for a in range(0, s.numel(), CHUNK):
                    dst[a : a + CHUNK].copy_(s[a : a + CHUNK], non_blocking=True)
                    self.stream.synchronize()
                    time.sleep(0.002)
        self.version = v
        return True

    def catch_up(self, ring):
        main = torch.cuda.default_stream(self.device)
        with torch.cuda.stream(self.stream):
            while self.n < ring.n:
                self.stream.wait_stream(main)
                ring.read(self.n, self.x)
                self.graph.replay()
                self.stream.synchronize()
                self.n += 1

    def rebuild(self, ring):
        self.stream.wait_stream(torch.cuda.default_stream(self.device))
        with torch.cuda.stream(self.stream):
            snap = ring.snapshot()
            for v in state_tensors(self.state):
                v.zero_()
        self.n = max(0, snap.n - ring.L)
        self.catch_up(snap)
        return self.state

    def swap(self, live_flat, live_state, live_gen, live_aflat=None):
        t0 = time.perf_counter()
        torch.cuda.default_stream(self.device).wait_stream(self.stream)
        live_flat.copy_(self.flat)
        if live_aflat is not None:
            live_aflat.copy_(self.aflat)
        for dst, src in zip(state_tensors(live_state), state_tensors(self.state), strict=True):
            dst.copy_(src)
        live_gen.set_state(self.gen.get_state())
        return (time.perf_counter() - t0) * 1e3
