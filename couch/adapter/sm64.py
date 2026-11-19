from pathlib import Path

import numpy as np
import yaml

from couch.adapter.base import Ack, ActionSpec, Frame, stick_dir
from couch.adapter.sm64_process import STRICT_EXE, Sm64Process
from couch.configs import load

BUTTONS = "A B Z START C_UP C_DOWN C_LEFT C_RIGHT D_UP D_DOWN D_LEFT D_RIGHT L R".split()
PAD_BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
MASKS = np.array([0x8000, 0x4000, 0x2000, 0x1000, 8, 4, 2, 1, 0x0800, 0x0400, 0x0200, 0x0100, 0x0020, 0x0010])
SPEC = ActionSpec(factors=[("stick_l", "grid", 25), ("btn", "tap_hold", 14)], names={"btn": BUTTONS})
BOOT = yaml.safe_load((Path(__file__).resolve().parent / "sm64_boot.yaml").read_text())["steps"]
MAG = (0, 40, 127)


def boot_buttons(buttons):
    return PAD_BUTTONS if tuple(buttons) == PAD_BUTTONS + ("R",) else buttons


def body_seed(seed, body, legacy_boot):
    return (int(seed) + int(body) * (0x10000 if legacy_boot else 0x9E3779B1)) & 0xFFFFFFFF


def stick_xy(cell: int) -> tuple[int, int]:
    ux, uy, ring = stick_dir(cell)
    return round(MAG[ring] * ux), round(MAG[ring] * uy)


def frame_ns(frame_id: int) -> int:
    return frame_id * 100_000_000 // 3


class Sm64:
    brief = load("sm64")["brief"]
    action_spec = SPEC
    native_fps = 30
    realtime = False

    def __init__(
        self,
        instance_dir,
        seed,
        executable=STRICT_EXE,
        framebuffer=(320, 240),
        tick_hz=10,
        visible=False,
        exclusive=True,
        gpu=None,
        legacy_boot=True,
    ):
        if 30 % tick_hz:
            raise ValueError("tick_hz must divide 30")
        self.repeat = 30 // tick_hz
        self.proc = Sm64Process(
            instance_dir, seed, executable, framebuffer, visible, exclusive=exclusive, gpu=gpu
        )
        self.frame = None
        self.pending = 0
        self.cmd = 0
        self._acks = []
        self.native = None
        self.proc.start()
        if legacy_boot:
            self._boot()
        else:
            self._send(0, 0, 0, 1)
        self.get_frame()

    def _boot(self):
        for step in BOOT:
            for _ in range(step["repeat"]):
                self._send(0, 0, step["action"]["buttons"], step["action"]["chunk_len"])
        for _ in range(3):
            self._send(0, 0, 0x8000, 3)
            self._send(0, 0, 0, 30)
        self._send(0, 0, 0, 30)

    def _send(self, sx, sy, buttons, repeat):
        bursts = [1] * repeat if self.native is not None else [repeat]
        for n in bursts:
            self.proc.send_act_frame(sx, sy, buttons, n)
        self.pending += len(bursts)

    def get_frame(self) -> Frame:
        while self.pending:
            rgb, tick, _ = self.proc.recv_frame()
            self.pending -= 1
            if self.native is not None:
                self.native.append(rgb.copy())
            self.frame = Frame(tick, frame_ns(tick), rgb)
        return self.frame

    def set_pad(self, a, tap_frames: int = 2) -> int:
        self.get_frame()
        a = np.asarray(a)
        sx, sy = stick_xy(int(a[0]))
        held, tapped = int(MASKS[a[1:] == 2].sum()), int(MASKS[a[1:] == 1].sum())
        bursts = [(held | tapped, tap_frames), (held, self.repeat - tap_frames)] if tapped else [(held, self.repeat)]
        for buttons, n in bursts:
            if n:
                self._send(sx, sy, buttons, n)
        self.cmd += 1
        apply_ns = self.frame.capture_ns
        self._acks.append(Ack(self.cmd, apply_ns, apply_ns + tap_frames * 100_000_000 // 3 if tapped else None))
        return self.cmd

    def acks(self) -> list[Ack]:
        out, self._acks = self._acks, []
        return out

    def close(self) -> None:
        self.proc.close()

    @property
    def telem(self) -> bytes:
        return self.proc.telem
