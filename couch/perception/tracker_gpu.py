import ctypes
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import torch

from couch.perception.tracker import matching_scale


def kernel(device):
    src = Path(__file__).with_name("tracker.cu")
    arch = "sm_{}{}".format(*torch.cuda.get_device_capability(device))
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    out = src.parents[2] / "binaries" / f"tracker_{tag}_{arch}.dll"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        vc = Path("C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat")
        nv = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe")
        cmd = out.with_suffix(".bat")
        cmd.write_text(f'@call "{vc}" >nul\n"{nv}" -shared -O3 -arch={arch} "{src}" -o "{out}"\n')
        r = subprocess.run(["cmd", "/c", str(cmd)], capture_output=True)
        if r.returncode:
            raise RuntimeError(
                f"nvcc failed ({r.returncode}):\n{r.stderr.decode(errors='replace')}{r.stdout.decode(errors='replace')}"
            )
    lib = ctypes.CDLL(str(out))
    fn = lib.track
    fn.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 6
    )
    fn.restype = None
    return fn


class GPUTracker:
    def __init__(self, cfg, R, C, device):
        if R * C > 1024:
            raise ValueError("Tracker patch grid exceeds 1024")
        self.cfg, self.R, self.C, self.t, self.fn = cfg, R, C, -1, kernel(device)
        self.n = n = cfg["max_targets"] + cfg["max_hazards"]
        self.tpl = torch.zeros(n, 128, device=device)
        self.scale = torch.tensor(matching_scale(cfg.get("matching_scale", np.ones(128, np.float32))), device=device)
        self.s = torch.zeros(n, 16, device=device)
        self.hist = torch.zeros(n, 50, device=device)
        self.counters = torch.zeros(4, device=device)
        self.ring = torch.zeros(cfg["F_ring"], R * C, 128, device=device)
        a = cfg["reacquire"]
        self.params = torch.tensor(
            [
                cfg["window"],
                cfg["softmax_temp"],
                cfg["lost_thresh"],
                cfg["lost_ticks"],
                cfg["changed_ticks"],
                a["min_sim"],
                a["margin"],
                a["neighbourhood"],
                cfg["changed_global_max_below"],
                cfg["edge_patches"],
                cfg["area_thresh"],
            ],
            device=device,
        )
        self.host = np.zeros((n, 16), np.float32)
        self.area_hist, self.counts = np.zeros((n, 50), np.float32), np.zeros(4)
        self.commands = torch.zeros(n, 3, dtype=torch.int64, pin_memory=True)
        self.templates = torch.zeros(n, 128, pin_memory=True)
        self.centers = torch.zeros(n, 2, pin_memory=True)
        self.queued = [torch.zeros_like(x, device=device) for x in (self.commands, self.templates, self.centers)]
        self.applied = torch.zeros(n, dtype=torch.int64, device=device)
        self.sync(self.host, self.area_hist, self.counts, self.t)

    def set_scale(self, scale):
        self.scale.copy_(torch.as_tensor(matching_scale(scale), device=self.scale.device))

    def update(self, F, tick):
        if F.device != self.tpl.device or tick.device != F.device or torch.cuda.current_device() != F.device.index:
            raise ValueError("Tracker inputs and current CUDA stream must use the tracker device")
        for dst, src in zip(self.queued, (self.commands, self.templates, self.centers), strict=True):
            dst.copy_(src, non_blocking=True)
        self.fn(
            F.data_ptr(),
            self.tpl.data_ptr(),
            self.s.data_ptr(),
            self.hist.data_ptr(),
            self.counters.data_ptr(),
            self.R,
            self.C,
            self.n,
            self.params.data_ptr(),
            self.scale.data_ptr(),
            self.ring.data_ptr(),
            len(self.ring),
            tick.data_ptr(),
            *(x.data_ptr() for x in self.queued),
            self.applied.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        self.ring.index_copy_(0, (tick % len(self.ring)).reshape(1), F[None])
        return self.tpl.half(), self.s[:, :8], self.s[:, 8].to(torch.uint8)

    def clear_all(self):
        self.commands[:, 1] = 2
        self.commands[:, 0] += 1

    def set(self, j, template, center, t_sent):
        self.templates[j].numpy()[:] = template
        self.centers[j].numpy()[:] = center
        self.commands[j, 1:] = torch.tensor([1, t_sent])
        self.commands[j, 0] += 1

    def sync(self, state, hist, counts, t):
        self.host, self.area_hist, self.counts, self.t = state.copy(), hist.copy(), counts.copy(), t
        self.cx, self.cy, self.area, self.lost = self.host[:, :4].T
        self.last_dir, self.active, self.low = self.host[:, 4:8], self.host[:, 8], self.host[:, 9]
        self.absent, self.reacquired, self.changed, self.conf = self.host[:, 10:14].T
