---
id: Q3-C0-terra
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: gpt-6.1-terra, given 120 of C0-a's own recorded thinker prompts with the same text and the same four frames, answers about as fast as gpt-6.1-sol did, with no 429 lockout, and its targets agree with Sol's in kind (point or edge) and place; a looked-at sheet of 12 pairs shows whether its targets sit on the thing it names and are reachable.
falsifier: As an instrument it fails on a traceback, a replayed prompt whose frames differ from the recorded ticks, more than 5 percent failed calls, a 429 lockout, or the meter rising more than 2 points. It has no pass bar, since it informs the owner's choice of thinker before C1 and changes nothing in Q3.
primary: answer time p50 and p90 (Terra and Sol on the same prompts), failed calls and 429s, point and edge shares, kind agreement, pixel distance where both chose points, and the 12-pair sheet's count of targets on the named thing and reachable, for each model
effect: none
base_rate: Sol's recorded answers on the same prompts (C0-a window a - 1,066 answers, p50 7.7 s, p90 10.9 s, 0 failed)
base_rate_source: R060
exposure_body_hours_per_arm: 0
max_hours: 0.4
codex_budget_pct: 2
arms:
  - name: replay
    what: scripts/replay_thinker.py on Q3-C0a-base's runs a and b, 120 asks sampled (seed 0) from the filmed bodies 0-3, whose 15/10/5/0-s frames are stored exactly, gpt-6.1-terra at medium effort with the same base and developer instructions and answer schema, at most 4 calls in flight across processes with starts 1 s apart, capped at the meter plus 2 points; run after C0-a has ended
p_success: 0.6
stop: runs to completion (about 5 minutes); stop for a crash, a 429 lockout or the cap
trace: the run log under runs/lab/Q3-C0-terra/
command: |
  R=/home/yezus/agent/runs/lab/Q3-C0a-base/20261026-123710
  ~/venvs/gpu/bin/python scripts/replay_thinker.py $R/a $R/b --model gpt-6.1-terra --n 120 --points 2 --out ../terra > ../terra.log 2>&1
---

## Why

The owner raised gpt-6.1-terra as a possible thinker between Luna and Sol (queued in `lab/ideas.md`, 7f6b145); he picks the
thinker before C1. Luna failed on sense of place as the couch player (FAILED.md, "gpt-6-luna as the couch player"), so the
sheet asks that question directly: for each of 12 pairs, is each model's target the thing it names, and is it reachable from
where the body stands. Answer time and 429s matter because Sol was throttled by day (R056, R058, R059).

## What it cannot show

- How Terra plays: its answers are not executed here, and a replay cannot show what the body would have done next.
