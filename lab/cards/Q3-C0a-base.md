---
id: Q3-C0a-base
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: Played from power-on in real time with nothing learning, the thinker-led parent (gpt-6.1-sol on the D008 brief and the time-zero notebook, read-only, setting carried targets with tries; f5's frozen hands at 10 Hz; the f5_sol head between answers) reaches the castle in a larger share of reads than R045's thinker-off f5_sol (11 of 32), Q3's band rule names an obstacle, and every 10 Hz boundary is met with the thinker's calls in flight (H5, C0-b).
falsifier: As a read it has no pass bar (it sets the obstacle and the size). As an instrument it fails on a traceback, a Codex call to another model, a read that writes to its notebook copy, a frame given to the thinker at the wrong age, a window with answer age p50 over 20 s or over 5 percent failed calls (void, re-run), or for C0-b on capture-to-pad or fleet p99 at or above 100 ms or more than 1 percent of boundaries held in any process-minute from minute 2.
primary: share of the 16 reads reaching each zone (grounds, door, castle, painting room, BoB, BoB 2 km, BoB 5 km, lawn) and the median time to each; the obstacle by Q3's band rule, with its visits, tries and passes per body-hour and passes per visit and per try; deaths per minute alive; the follow rate; answer age p50 and p90; frame-to-pad p99; Codex points per body-hour
effect: none (a base read; it chooses the obstacle and sets C2's size)
base_rate: R045 f5_sol thinker off, 32 x 20 min real time - castle 11/32, painting room 8/32, BoB 0/32; R053 clean Sol pointing, castle 7/16, BoB 0/16; couch1 1 of 8 into BoB within 40 min from an empty notebook (A37)
base_rate_source: R045
exposure_body_hours_per_arm: 10.7
max_hours: 1.8
codex_budget_pct: 22
arms:
  - name: frozen (q3_parent)
    baseline: q3_parent
    what: couch.agent.two from q3_parent (/home/yezus/agent/runs/lab/Q3-C0-rebind/20261026-111058/parent/parent.pt), --goals think, frozen (--frozen 1, a read - the notebook copy is read-only, REFLECT off, w 0, eps 0, programs off), two windows of 40 minutes from power-on run one after the other, each one real-time process of 8 bodies on cuda:0 with the fleet on GPU 2, fresh run directories with one empty save, new seeds 36001 and 36002, the R041 lives head live, at most 4 Codex calls in flight with starts 1 s apart, each window capped at the meter at its launch plus 11 points (22 in all)
p_success: 0.65
stop: runs to completion (about 85 minutes); stop only for a crash, a constraint breach, the cap (the window is then censored at that minute), or a first-window instrument failure
trace: the run logs under runs/lab/Q3-C0a-base/
command: |
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  P=/home/yezus/agent/runs/lab/Q3-C0-rebind/20261026-111058/parent/parent.pt
  H="--learner $P --learner-module couch.agent.two --goals think --points 11 --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --rt 1 --minutes 40 --device cuda:0"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../a $H --seed 36001 > ../a.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py --run ../b $H --seed 36002 > ../b.log 2>&1
---

## Why 8 bodies at a time, not 2 x 16 (R056, R058)

Q3 planned 32 thinker bodies at once. Today the Codex service answers about 5 concurrent turns: a burst of 8 calls got 3
HTTP 429 replies, and after a 429 the account refuses every call for 10 minutes (R056). The thinker now keeps at most 4
calls in flight across every process, starts them at least 1 s apart, and pauses 10 minutes after repeated timeouts (part of
the parent's manifest, R057). Answers take about 6-10 s, so 4 calls in flight serve about 0.5 answers a second; 8 bodies
then get an answer about every 16-20 s, the cadence Q3 designed for (every 10-20 s), while 32 bodies would get one every
minute or so. Q3's own fallback is windows of 2 x 8 bodies; here each window is one process of 8, and two windows give 16
reads (10.7 body-hours). H5 is measured at 8 bodies per process. Whatever this read uses is the thinker capacity C1 and C2
must use or re-measure.

## What runs (Q3, "The two-speed agent"; frozen by the parent's manifest)

- **The thinker** (gpt-6.1-sol, medium effort, short base instructions): each prompt holds the brief, the time-zero notebook,
  this body's own last 3 decisions with the hands' report on each try, its objective from the notebook, and the PLAY text
  (`player.HANDS`), with 4 frames 15, 10, 5 and 0 s old. It answers a point target or a screen edge, 1-5 tries, hint buttons,
  what success will look like, its verdict on the last try, and a note (discarded in a read). One call per body in flight;
  the next ask goes out when the body starts the last try of its answer, or at once after an edge, at most every 12 s, never
  while the screen is dark or a fade is unread, the least recently asked body first.
- **The hands** (f5's Dyn planner over 256 two-second chunks, every 0.1 s, never waiting): a try runs until success (feet
  within 12 px, grounded, steady 3 ticks; or a fade own sense reads as an arrival), stalled (within 40 px, still 2 s), gave
  up (20 s), died (a fade read as a death by the R041 lives head and the floor case), lost (the point left the frame) or a
  camera cut (a view change with no own camera press in the last 1.5 s). An answer that lands during a try waits for it. A
  fade, cut or restart after the ask drops the answer; a point that left the view becomes an edge (off frame) or is lost
  (not visible now); feet already on it start no try. Between answers the f5_sol head sets reflex goals, exactly as R045's
  hands. Half the candidates raise the hint buttons' press rate; nothing is masked.
- **Nothing learns:** w = 0 (the chunk head never touches the cost), eps 0, the notebook copy and the ledger are never written,
  REFLECT is off; only each body's last 3 decisions change.

## First window (protocol 4, within 5 minutes; checks instruments, never the result)

- the log shows `two_loaded` with the parent's manifest and notebook hash, no traceback;
- `two/asks.jsonl` grows and its frame ticks are 15, 10, 5 and 0 s before each ask (within 0.9 s);
- answers land (`th_answered` rising, failed calls under 5 percent, no 429 in the Codex log), tries start and end with
  own-sensed outcomes;
- the notebook copy's hash is unchanged; every call is the one model;
- per-minute `cap_99`, `rt_latency_p99` and held boundaries in the log; the meter's readings.

## How it is read (telemetry for evaluation only, after Q3-C0c-senses' card declares the try-outcome rule)

- `scripts/q3read.py ../a ../b`: zones and times to each, the obstacle by Q3's band rule (the first transition whose start zone
  at least half the reads reach and at most 40 percent of those pass; otherwise the fallback, the time from the deepest zone
  reached in over 40 percent of reads to the next), visits (an entry to the approach zone ending in a pass, a death, leaving,
  or 60 s without a pass), tries and passes per body-hour there and per try, time back, deaths per minute alive (telemetry
  and own sense, by goal age and pending answer), the follow rate, answer age at landing and at use, names (R043's rule on
  the target phrases), Codex points spent and per body-hour, and H5 per process-minute (C0-b).
- `scripts/ladder.py ../a ../b --hours wall` for the stage table and the design effect; a 12-life sheet looked at.

## What it cannot show

- Whether anything learns (nothing does here); C1's question.
- H5 at 16 bodies per process with the thinker running.
