import argparse
import json
import time
from pathlib import Path

import numpy as np

from couch.adapter.history import RECORD
from couch.adapter.sm64 import stick_xy
from couch.adapter.sm64_rt import RtGame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng, intervals, sent = np.random.default_rng(641027), [], {1: (0, 0, 0)}
    game = RtGame(a.out / "sim", 641027, prefix=(0, 0), gpu=2, start=False)
    read = game._read
    delay = [False]

    def stalled(size):
        if delay[0]:
            delay[0] = False
            time.sleep(0.6)
        return read(size)

    game._read = stalled
    try:
        game.start()
        for j in range(60):
            frame, meta = game.newest()
            interval = game.history.read(meta["frame_seq"], meta["capture_ns"], meta["applied_action_seq"])
            intervals.append(interval)
            if j == 15:
                delay[0] = True
            if j % 13 != 0:
                for _ in range(3 if j == 30 else 1):
                    x, y = stick_xy(int(rng.integers(25)))
                    button = 0x8000 if rng.integers(2) else 0
                    game.act(x, y, button)
                    sent[game._seq] = (x, y, button)
            time.sleep(0.1 if j != 40 else 0.35)
        time.sleep(0.15)
        _, meta = game.newest()
        intervals.append(game.history.read(meta["frame_seq"], meta["capture_ns"], meta["applied_action_seq"]))
        source = game.sim.proc.action_log
        raw = source.read_bytes()
        raw = raw[:meta["frame_seq"] * RECORD.size]
        records = list(RECORD.iter_unpack(raw))
        assert len(records) == meta["frame_seq"]
        assert all(sent[r[4]] == (r[8], r[9], r[10]) for r in records)
        assert set(r[4] for r in records) == set(sent)
        complete = [i for i in intervals if i["complete"]]
        assert len(complete) > 40
        assert all(sum(s["duration_ns"] for s in i["segments"]) == i["to_ns"] - i["from_ns"] for i in complete)
        mixed = sum(len({tuple(s["pad"]) for s in i["segments"]}) > 1 for i in complete)
        assert mixed > 10
        gaps = [i for i in complete if i["to_frame"] - i["from_frame"] > 6]
        assert gaps and all(len(i["segments"]) == i["to_frame"] - i["from_frame"] + 1 for i in gaps)
        (a.out / "intervals.json").write_text(json.dumps(intervals, indent=2))
        report = dict(native_frames=len(records), submitted_sequences=len(sent), applied_sequences=len({r[4] for r in records}),
                      complete_intervals=len(complete), mixed_intervals=mixed, largest_observation_gap_frames=max(i["to_frame"] - i["from_frame"] for i in complete),
                      dropped_rgb=game.dropped_frames, source=str(source), terminal_tail="right-censored at last observed capture",
                      max_segment_ms=max(s["duration_ns"] for i in complete for s in i["segments"]) / 1e6,
                      limits=["Single-process bridge validation, no fleet learner or frozen gameplay comparison.", "Artificial reader stall and held input are instrument fault injection, not an H5 benchmark."])
        (a.out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        game.close()


if __name__ == "__main__":
    main()
