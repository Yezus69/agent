import json
import os
import sys
import time
from pathlib import Path


def rows(p, key):
    out = []
    if p.exists():
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if key(r):
                out.append(r)
    return out


def main():
    R, pid, seen_reads, first_done = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    while True:
        for arm in ("full", "plain"):
            lg = R / f"{arm}.log"
            if lg.exists() and "Traceback" in open(lg, errors="replace").read():
                print(f"STOP-RULE crash: traceback in {arm}.log")
                return
            play = rows(R / arm / "log.jsonl", lambda r: "tick" in r)
            learn = rows(R / arm / "learn.jsonl", lambda r: r.get("phase") == "learner")
            if len(play) >= 15:
                base = sorted(sum(r["press"].values()) for r in play[9:15])[3]
                last3 = play[-3:]
                if len(play) >= 18 and all(sum(r["press"].values()) > 1.5 * base for r in last3):
                    print(f"STOP-RULE runaway: {arm} press sums {[round(sum(r['press'].values()), 3) for r in last3]} above 1.5 x {base:.3f}")
                    return
                if all(r["stick_entropy"] < 1.2 for r in last3):
                    print(f"STOP-RULE entropy: {arm} stick entropy {[r['stick_entropy'] for r in last3]}")
                    return
            if len(learn) >= 3:
                for k in ("imag_cam_minus_none", "pawr_cam_minus_none"):
                    v = [r.get(k) for r in learn[-3:]]
                    if all(x is not None and x > 0.3 for x in v):
                        print(f"STOP-RULE hack: {arm} {k} {v}")
                        return
                if any(isinstance(v, float) and v != v for v in learn[-1].values()):
                    print(f"STOP-RULE nan in {arm} learner row")
                    return
            for r in play[-1:]:
                w = ((r.get("progress") or {}).get("judge") or {}).get("s2", {}).get("s2_weekly")
                if w is not None and w >= 78:
                    print(f"STOP-RULE codex meter {w}")
                    return
        if not first_done and all(len(rows(R / a / "log.jsonl", lambda r: "tick" in r)) >= 15 for a in ("full", "plain")):
            print("EVENT first window: 15 live minutes in both arms")
            return
        reads = rows(R / "watch_curve_s9001" / "watch.jsonl", lambda r: True)
        if len(reads) > seen_reads:
            print(f"EVENT frozen read landed: {len(reads)} reads on seed 9001")
            return
        if (R / "full" / "meta.json").exists() and (R / "plain" / "meta.json").exists():
            print("EVENT training ended in both arms")
            return
        try:
            os.kill(pid, 0)
        except OSError:
            print("EVENT the run's process ended")
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
