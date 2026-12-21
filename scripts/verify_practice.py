"""Audit ACTFRAME sends, bridge acknowledgements and recorded pre-action frames."""

import hashlib
import json
from pathlib import Path

import numpy as np

from couch.adapter.base import CELLS
from couch.adapter.sm64 import BUTTONS as NATIVE
from couch.adapter.sm64 import MASKS, stick_xy
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS


class _Socket:
    def __init__(self, sock, sent):
        self.sock, self.sent = sock, sent

    def __getattr__(self, name):
        return getattr(self.sock, name)

    def sendall(self, packet):
        self.sock.sendall(packet)
        if packet != b"QUIT\n":
            command, *fields = packet.split()
            if command != b"ACTFRAME" or len(fields) != 4:
                raise ValueError("unexpected practice packet")
            self.sent.append(tuple(map(int, fields)))


class Trace:
    def __init__(self, n, horizon, start, step, streaming, *, record_inputs=False):
        self.record = range(start, horizon, step)
        self.streaming = streaming
        self.sent = [[] for _ in range(n)]
        self.replies = [[] for _ in range(n)]
        self.images = [hashlib.sha256() for _ in range(n)]
        self.inputs = [hashlib.sha256() for _ in range(n)] if record_inputs else None

    def _observe(self, i, t, frame):
        if t in self.record:
            self.images[i].update(frame)
        if self.inputs is not None and t < self.record.stop:
            self.inputs[i].update(frame[::4, ::4].tobytes())

    def __call__(self, sims):
        for i, sim in enumerate(sims):
            proc = sim.proc
            proc.sock = _Socket(proc.sock, self.sent[i])
            if not self.streaming:
                self._observe(i, 0, sim.frame.rgb)

            def receive(i=i, recv=proc.recv_frame):
                frame, tick, seq = recv()
                self.replies[i].append((tick, seq))
                self._observe(i, len(self.replies[i]) - int(self.streaming), frame)
                return frame, tick, seq

            proc.recv_frame = receive

    def save(self, path):
        data = dict(rgb_sha256=[h.hexdigest() for h in self.images])
        if self.inputs is not None:
            data["inputs_sha256"] = [h.hexdigest() for h in self.inputs]
        for name, rows in (("sent", self.sent), ("replies", self.replies)):
            if len(set(map(len, rows))) == 1:
                data[name] = np.asarray(rows, dtype=np.int64)
            else:
                data.update({f"{name}_{i}": np.asarray(row, dtype=np.int64) for i, row in enumerate(rows)})
        with (path / "wire.npz").open("xb") as file:
            np.savez_compressed(file, **data)


def check_wire(pads, sent, replies, streaming):
    n, ticks, width = pads.shape
    if (
        width != len(BUTTONS) + 1
        or not n
        or not ticks
        or pads.dtype != np.uint8
        or (pads[..., 0] >= CELLS).any()
        or (pads[..., 1:] > ACTION_MASK).any()
    ):
        raise ValueError("invalid practice commands")
    extra = int(streaming)
    if sent.shape != (n, ticks + extra, 4) or replies.shape != (n, ticks + extra, 2):
        raise ValueError("missing or extra practice sends or replies")
    if extra and not ((sent[:, 0] == [0, 0, 0, 1]).all() and (replies[:, 0] == [3, 2]).all()):
        raise ValueError("incorrect streaming startup")
    masks = MASKS[[NATIVE.index(k) for k in BUTTONS]]
    expected = np.empty((n, ticks, 4), dtype=np.int64)
    expected[..., :2] = np.array([stick_xy(i) for i in range(CELLS)])[pads[..., 0]]
    expected[..., 2] = pads[..., 1:] @ masks
    expected[..., 3] = 3
    if not np.array_equal(sent[:, extra:], expected):
        raise ValueError("transmitted controls differ from practice log")
    t = np.arange(ticks)
    if not (replies[:, extra:] == np.column_stack((5 + extra + 3 * t, 2 + extra + t))).all():
        raise ValueError("incorrect native frame or action sequence")


def verify(path):
    path = Path(path)
    if not (path / "wire.npz").is_file():
        raise ValueError("missing ACTFRAME trace, cannot verify delivery")
    run = json.loads((path / "run.json").read_text())
    n, ticks, streaming = run["starts"], run["ticks"], run.get("streaming_start", False)
    with np.load(path / "actions.npz") as log:
        pads, start, step = log["plans"], log["start"].item(), log["step"].item()
        if (
            run.get("horizon", ticks) != ticks
            or log["seeds"].shape != (n,)
            or pads.shape[:2] != (n, ticks)
            or type(streaming) is not bool
            or (type(start) is not int or type(step) is not int or step <= 0 or not 0 <= start < ticks)
            or run["body_hours"] != n * ticks / 36000
        ):
            raise ValueError("practice accounting mismatch")
    with np.load(path / "wire.npz") as wire:
        if not {"sent", "replies", "rgb_sha256"}.issubset(wire.files):
            raise ValueError("incomplete practice trace")
        check_wire(pads, wire["sent"], wire["replies"], streaming)
        recorded = wire["rgb_sha256"].tolist()
        input_hashes = wire["inputs_sha256"].tolist() if "inputs_sha256" in wire else None
    movie = np.load(path / "rgb.npy", mmap_mode="r")
    samples = range(start, ticks, step)
    if (
        movie.shape[:2] != (n, len(samples))
        or movie.dtype != np.uint8
        or ([hashlib.sha256(row).hexdigest() for row in movie] != recorded)
    ):
        raise ValueError("recorded RGB differs from bridge observations")
    if run.get("record_inputs") or input_hashes is not None:
        inputs = np.load(path / "inputs.npy", mmap_mode="r")
        if (
            inputs.shape != (n, ticks, 60, 80, 3)
            or inputs.dtype != np.uint8
            or [hashlib.sha256(row).hexdigest() for row in inputs] != input_hashes
            or movie.shape[2:] != (240, 320, 3)
            or not all(np.array_equal(x[start::step], y[:, ::4, ::4]) for x, y in zip(inputs, movie, strict=True))
        ):
            raise ValueError("recorded inputs differ from bridge observations")
    hashes = {}
    for key in ("actions.npz", "wire.npz", "run.json"):
        with (path / key).open("rb") as f:
            hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        verified=True,
        starts=n,
        ticks=ticks,
        policy_pads=n * ticks,
        body_hours=run["body_hours"],
        streaming_start=streaming,
        extra_neutral_packets=n * int(streaming),
        wire_sends=n * (ticks + int(streaming)),
        wire_replies=n * (ticks + int(streaming)),
        policy_frames=3 * n * ticks,
        recorded_images=n * len(samples),
        last_recorded_tick=samples[-1],
        last_reply_native_tick=2 + int(streaming) + 3 * ticks,
        sha256=hashes,
        rgb_sha256=recorded,
        inputs_sha256=input_hashes,
    )
