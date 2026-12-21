"""Compare a completed controller tape with native RT6 action histories only."""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from couch.adapter.base import CELLS
from couch.adapter.history import RECORD
from couch.adapter.sm64 import BUTTONS as NATIVE_BUTTONS
from couch.adapter.sm64 import MASKS, stick_xy
from couch.adapter.sm64_senses import BUTTONS

BITS = MASKS[[NATIVE_BUTTONS.index(b) for b in BUTTONS]]
TYPES = dict(pads=np.uint8, capture=np.int64, sequences=np.int64, latency=np.float64, late=np.bool_)


def _latency(values):
    finite = values[np.isfinite(values) & (values >= 0)]
    if not finite.size:
        return {}
    return dict(zip(("p50", "p95", "p99", "max"), np.percentile(finite, [50, 95, 99, 100]).tolist(), strict=True))


def _slot(directory, slot, pads, capture, sequences, latency, late):
    ticks = len(pads)
    failures = set()
    if not np.array_equal(sequences, np.arange(2, ticks + 2)):
        failures.add("submission sequence")
    if (capture <= 0).any() or (capture[1:] <= capture[:-1]).any():
        failures.add("capture order")
    if not np.isfinite(latency).all() or (latency < 0).any():
        failures.add("invalid latency")
    if late.any():
        failures.add("late submission")
    if (pads[:, 0] >= CELLS).any() or (pads[:, 1:] > 1).any():
        failures.add("invalid pad")

    files = list(directory.glob("*.rt6"))
    raw = b""
    if len(files) != 1:
        failures.add("expected one RT6 log")
    else:
        try:
            raw = files[0].read_bytes()
        except OSError:
            failures.add("unreadable RT6 log")
    if not raw or len(raw) % RECORD.size:
        failures.add("empty or truncated RT6 log")

    # Sequence 1 is the neutral arming packet. Native frames may repeat any held sequence.
    seen = set()
    captures = set()
    previous = previous_end = previous_sent = 0
    frames = len(raw) // RECORD.size
    records = RECORD.iter_unpack(raw[: frames * RECORD.size])
    for frame, rec in enumerate(records, 1):
        magic, version, size, index, seq, start, end, sent, x, y, mask, reserved = rec
        if (magic, version, size, index, reserved) != (b"S64A", 6, RECORD.size, frame, 0):
            failures.add("native frame header")
        if not sent <= start <= end or start <= previous_end:
            failures.add("native time order")
        if seq not in (previous, previous + 1) or not 1 <= seq <= ticks + 1:
            failures.add("native sequence order")
        if (seq == previous and sent != previous_sent) or (seq != previous and sent <= previous_sent):
            failures.add("native send time")
        if seq == 1:
            if (x, y, mask) != (0, 0, 0):
                failures.add("non-neutral startup")
        elif 2 <= seq <= ticks + 1:
            t = seq - 2
            pad = pads[t]
            if pad[0] >= CELLS or (x, y, mask) != (*stick_xy(int(pad[0])), int(pad[1:] @ BITS)):
                failures.add("pad mismatch")
            if seq != previous:
                if int(capture[t]) not in captures or sent < int(capture[t]):
                    failures.add("unmatched capture")
                if (sent - int(capture[t])) / 1e6 != latency[t]:
                    failures.add("latency mismatch")
                if seq == sequences[t]:
                    seen.add(seq)
        captures.add(end)
        previous, previous_end, previous_sent = seq, end, sent
    if len(seen) != ticks:
        failures.add("missing commands")
    return dict(
        slot=slot,
        clean=not failures,
        submitted=ticks,
        delivered=len(seen),
        missing=ticks - len(seen),
        late=int(late.sum()),
        native_frames=frames,
        latency_ms=_latency(latency),
        failures=sorted(failures),
    )


def verify(root: Path) -> dict:
    """Audit sequence coverage, payloads and capture-to-send times. Check fleet deadlines separately."""
    root = Path(root)
    failures, slots = [], []
    ticks, latency_ms = 0, {}
    try:
        with np.load(root / "tape.npz", allow_pickle=False) as tape:
            arrays = {k: tape[k] for k in TYPES}
        n_ticks, n_slots = arrays["capture"].shape
        if not n_ticks or not n_slots:
            raise ValueError("empty tape")
        for key, dtype in TYPES.items():
            shape = (n_ticks, n_slots, len(BUTTONS) + 1) if key == "pads" else (n_ticks, n_slots)
            if arrays[key].shape != shape or arrays[key].dtype != dtype:
                raise ValueError("invalid tape array")
    except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile):
        failures.append("missing or invalid tape")
    else:
        ticks, latency_ms = n_ticks, _latency(arrays["latency"])
        sims = root / "sims"
        if {p.name for p in sims.glob("sim*") if p.is_dir()} != {f"sim{i}" for i in range(n_slots)}:
            failures.append("unexpected simulator directories")
        for i in range(n_slots):
            row = _slot(sims / f"sim{i}", i, **{k: v[:, i] for k, v in arrays.items()})
            slots.append(row)
            if not row["clean"]:
                failures.append(f"sim{i}")
    totals = {k: sum(row[k] for row in slots) for k in ("submitted", "delivered", "missing", "late")}
    return dict(clean=not failures, ticks=ticks, slots=slots, failures=failures, latency_ms=latency_ms, **totals)
