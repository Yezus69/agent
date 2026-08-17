"""Drill run report: does the frontier move, and does trying help?

Reads a drill run's metrics.jsonl + intents.jsonl and prints the
numbers that decide the session: peak axis over time, ratchets,
banks per attempt, attempts per anchor, and scene concentration.
Behavior is the scoreboard; this is its ledger.

Usage:
  python scripts/core/ge/drill_report.py --out runs/ge/<drill-run>
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    out = Path(arg("--out"))
    rows = []
    for line in open(out / "metrics.jsonl", encoding="utf-8"):
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    drill_rows = [r for r in rows if "drill_peak" in r]
    if not drill_rows:
        print("no drill metrics in this run")
        return 1

    # frontier trajectory: wall-clock minutes -> peak axis value
    print("== frontier (drill_peak by wall minutes) ==")
    last = None
    for r in drill_rows:
        p = r.get("drill_peak")
        if p != last:
            print(f"  {r['wall_s']/60.0:6.1f} min  peak={p}  "
                  f"ratchets={r.get('ratchets', 0)} banked={r['banked']}")
            last = p
    final = drill_rows[-1]
    print(f"  final: peak={final.get('drill_peak')} "
          f"ratchets={final.get('ratchets')} banked={final['banked']} "
          f"legs={final['legs']} arrivals={final['arrivals']} "
          f"deaths={final['deaths']} giveups={final['giveups']}")

    # scene concentration: fraction of env-samples in each scene
    conc = collections.Counter()
    for r in rows:
        for s in r.get("env_scenes", []):
            conc[s] += 1
    tot = sum(conc.values()) or 1
    print("\n== time share by scene ==")
    for s, n in conc.most_common(6):
        print(f"  {s:>6}: {100.0*n/tot:5.1f}%")

    # per-anchor drill ledger from events
    ev_path = out / "intents.jsonl"
    adopts = collections.Counter()
    ratchets = []
    peaks = []
    rejects = []
    revals = []
    attempts = []                 # (anchor, att, dur, banks, best)
    if ev_path.exists():
        for line in open(ev_path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("event") != "drill":
                continue
            kind = r.get("kind")
            if kind == "adopt":
                adopts[r.get("anchor")] += 1
            elif kind == "ratchet":
                ratchets.append((r.get("env"), r.get("anchor"),
                                 r.get("axis")))
            elif kind == "peak":
                peaks.append((r.get("axis"), r.get("anchor")))
            elif kind == "reject":
                rejects.append((r.get("anchor"), r.get("axis_rec"),
                                r.get("axis_now")))
            elif kind == "reval":
                revals.append((r.get("anchor"), r.get("axis_rec"),
                               r.get("axis_now")))
            elif kind == "attempt":
                attempts.append((r.get("anchor"), r.get("att"),
                                 r.get("dur"), r.get("banks"),
                                 r.get("best")))
    print(f"\n== ratchets ({len(ratchets)}) ==")
    for env, anc, ax in ratchets[-12:]:
        print(f"  env {env} -> a{anc} axis={ax}")
    print(f"== peaks ({len(peaks)}) ==")
    for ax, anc in peaks[-12:]:
        print(f"  axis={ax} a{anc}")
    print(f"== rejects ({len(rejects)}: recorded -> settled) ==")
    for anc, rec, now in rejects[-12:]:
        print(f"  a{anc}: {rec} -> {now}")
    print(f"== revals kept ({len(revals)}: recorded -> settled) ==")
    for anc, rec, now in revals[-12:]:
        print(f"  a{anc}: {rec} -> {now}")

    # THE LEARNING CURVE: does trying the same anchor more make the
    # attempt better? Group attempt events by anchor, compare early
    # vs late attempt best-axis and bank rate.
    if attempts:
        print("\n== within-anchor learning (attempt -> best axis) ==")
        by_anchor: dict = collections.defaultdict(list)
        for anc, att, dur, banks, best in attempts:
            if anc is not None and att is not None:
                by_anchor[anc].append((att, best or 0, banks or 0))
        for anc, rows_a in sorted(by_anchor.items()):
            if len(rows_a) < 3:
                continue
            rows_a.sort()
            firsts = [b for _, b, _ in rows_a[:len(rows_a)//2]]
            lasts = [b for _, b, _ in rows_a[len(rows_a)//2:]]
            f_avg = sum(firsts)/max(1, len(firsts))
            l_avg = sum(lasts)/max(1, len(lasts))
            bank_n = sum(k for _, _, k in rows_a)
            print(f"  a{anc}: {len(rows_a)} attempts, best "
                  f"{f_avg:.0f} -> {l_avg:.0f} "
                  f"({'+' if l_avg >= f_avg else ''}"
                  f"{l_avg - f_avg:.0f}), banks {bank_n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
