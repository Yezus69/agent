import struct
from pathlib import Path


RECORD = struct.Struct("!4sHH5QbbHI")


class History:
    def __init__(self, path, sticks, masks):
        self.path, self.sticks, self.masks = Path(path), list(map(tuple, sticks)), list(map(int, masks))
        self.last = None

    def read(self, frame, capture, sequence):
        previous = self.last
        first = previous["frame"] + 1 if previous is not None else 1
        if frame < first - 1:
            raise ValueError("action history frame regressed")
        records = []
        if frame >= first:
            with self.path.open("rb") as stream:
                stream.seek((first - 1) * RECORD.size)
                raw = stream.read((frame - first + 1) * RECORD.size)
            if len(raw) != (frame - first + 1) * RECORD.size:
                raise ValueError("action history is incomplete")
            prior = previous
            for expected, values in enumerate(RECORD.iter_unpack(raw), first):
                magic, version, size, index, seq, start, end, sent, sx, sy, buttons, reserved = values
                if (magic, version, size, index, reserved) != (b"S64A", 6, RECORD.size, expected, 0):
                    raise ValueError("invalid action history record")
                if not sent <= start <= end or (prior is not None and (start <= prior["capture_ns"] or seq < prior["seq"])):
                    raise ValueError("action history time or sequence regressed")
                if buttons & ~sum(self.masks):
                    raise ValueError("unknown executed button")
                pad = [self.sticks.index((sx, sy))] + [int(bool(buttons & mask)) for mask in self.masks]
                if (prior is None and seq != 1) or (prior is not None and seq not in (prior["seq"], prior["seq"] + 1)):
                    raise ValueError("noncontiguous executed action sequence")
                if prior is not None and seq == prior["seq"] and (pad != prior["pad"] or sent != prior["client_ns"]):
                    raise ValueError("held action changed without a new sequence")
                prior = dict(frame=index, seq=seq, applied_ns=start, capture_ns=end, client_ns=sent, pad=pad)
                records.append(prior)
            latest = records[-1]
        else:
            latest = previous
        if latest is None or latest["capture_ns"] != capture or latest["seq"] != sequence:
            raise ValueError("RGB and action history disagree")
        start = previous["capture_ns"] if previous is not None else latest["capture_ns"]
        chain = ([previous] if previous is not None else []) + records
        segments = []
        for j, item in enumerate(chain):
            end = chain[j + 1]["applied_ns"] if j + 1 < len(chain) else capture
            lo, hi = max(start, item["applied_ns"]), min(capture, end)
            if hi > lo:
                segments.append(item | {"start_ns": lo, "end_ns": hi, "duration_ns": hi - lo,
                                        "iterations": int(start < item["capture_ns"] <= capture)})
        complete = previous is not None and capture > start
        if complete and (not segments or segments[0]["start_ns"] != start or segments[-1]["end_ns"] != capture or
                         sum(s["duration_ns"] for s in segments) != capture - start):
            raise ValueError("action history interval has a gap")
        self.last = latest
        return dict(version=1, generation=self.path.name, from_frame=previous["frame"] if previous is not None else frame,
                    to_frame=frame, from_ns=start, to_ns=capture, complete=complete, segments=segments)
