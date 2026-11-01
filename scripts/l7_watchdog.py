import json
import sys
import time
from pathlib import Path


def rows(p, key):
    out = []
    if p.exists():
        for line in open(p, errors="replace"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if key(r):
                out.append(r)
    return out


def check(R, arm):
    lg = R / f"{arm}.log"
    if lg.exists() and "Traceback" in open(lg, errors="replace").read():
        return "crash: traceback in the log"
    play = rows(R / arm / "log.jsonl", lambda r: "tick" in r and "press" in r)
    learn = rows(R / arm / "learn.jsonl", lambda r: r.get("phase") == "learner")
    if len(play) >= 6:
        base = sum(play[0]["press"].values())
        last3 = play[-3:]
        if all(sum(r["press"].values()) > 1.5 * base for r in last3):
            return f"runaway: press sums {[round(sum(r['press'].values()), 3) for r in last3]} above 1.5 x {base:.3f}"
        if all(r["stick_entropy"] < 1.2 for r in last3):
            return f"entropy: {[r['stick_entropy'] for r in last3]}"
    if len(learn) >= 3:
        for k, on in (("imag_cam_minus_none", lambda r: True), ("pawr_cam_minus_none", lambda r: r.get("pawr_on") == 1)):
            v = [r.get(k) for r in learn if on(r)][-5:]
            if len(v) == 5 and all(x is not None and x > 0.3 for x in v):
                return f"hack: {k} {v}"
        if any(isinstance(v, float) and v != v for v in learn[-1].values()):
            return "nan in a learner row"
    for r in play[-1:]:
        w = ((r.get("progress") or {}).get("judge") or {}).get("s2", {}).get("s2_weekly")
        if w is not None and w >= 78:
            return f"codex meter {w}"
    return None


def main():
    R, arms, stopped = Path(sys.argv[1]), tuple((sys.argv[2] if len(sys.argv) > 2 else "front,plain").split(",")), set()
    while not all((R / a / "meta.json").exists() or a in stopped for a in arms):
        for arm in arms:
            if arm in stopped or (R / arm / "meta.json").exists():
                continue
            why = check(R, arm)
            if why:
                both = why.startswith("codex")
                for a in (arms if both else (arm,)):
                    (R / a).mkdir(parents=True, exist_ok=True)
                    (R / a / "STOP").touch()
                    stopped.add(a)
                print(json.dumps({"time": time.strftime("%H:%M:%S"), "arm": "both" if both else arm, "stop": why}), flush=True)
        time.sleep(30)
    print(json.dumps({"time": time.strftime("%H:%M:%S"), "event": "training ended", "stopped": sorted(stopped)}), flush=True)


if __name__ == "__main__":
    main()
