"""Two bodies under one coach: how far did each come after how much practice?

python -m reflex.pair RUN OTHER [EVERY million decisions]        level: what the game itself tells of its progress, the mean over whole fresh tries"""
import json
import sys

import numpy as np

from reflex.look import HOME


def curve(run):
    rows = [json.loads(x) for f in ("learn_all.jsonl", "learn.jsonl") if (p := HOME / run / f).exists() for x in p.read_text().splitlines()]
    out = []
    for r in rows:
        tries = r["stars"][0] if r.get("stars") else {}
        if tries.get("tries", 0) >= 20 and "level" in tries:
            out.append((r["played"] / 1e6, tries["level"], tries["truth"], tries["tries"]))
    return np.array(out).reshape(-1, 4)


if __name__ == "__main__":
    runs, step = sys.argv[1:3], float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    rows = [curve(r) for r in runs]
    print("million decisions (hours of the game) | " + " | ".join(f"{r}: level, won" for r in runs))
    for a in np.arange(0, max(x[-1, 0] for x in rows if len(x)) + step, step):
        cells = []
        for x in rows:
            here = x[(x[:, 0] >= a) & (x[:, 0] < a + step)]
            n = here[:, 3].sum() if len(here) else 0
            cells.append(f"{(here[:, 1] * here[:, 3]).sum() / n:.2f}  {100 * (here[:, 2] * here[:, 3]).sum() / n:.0f}% ({int(n)} tries)" if n else "-")
        print(f"{a:5.1f}-{a + step:.1f} ({(a + step) * 1e6 / 36000:.0f} h) | " + " | ".join(cells))
