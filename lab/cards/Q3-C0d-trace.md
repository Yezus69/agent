---
id: Q3-C0d-trace
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: With learning on in paced lock-step, the exact Q3 learner module (couch.agent.two from q3_parent, the thinker on) closes the loop for one thinker answer - ask frame, carried point, candidates, pads, own-sensed try outcome, the next prompt's report, stored rows, an update of the chunk head, a changed ranking - and carries one note of the thinker through a notebook rewrite, with own senses only and Route.oracle None.
falsifier: Any link breaks - the answer's carried point is not the ask-grid point Flow carried to the tick it landed, the try's rows are missing or labelled against the 2.2-s rule, the next prompt for that body lacks the try's report, no update follows stored rows, no probe's ranking changes after updates, a note never reaches a rewrite - or a traceback, a call to another model, the oracle set, or the meter rising more than 3 points.
primary: none (an instrument), so the links of one walked answer, one note through a rewrite, tries and answers per body-hour, rows and forced starts per body-hour, head steps, and points per body-hour in lock-step
effect: none
base_rate: none for this module; R046 closed the same kind of trace for Q2's climb learner
base_rate_source: R046
exposure_body_hours_per_arm: 2
max_hours: 0.5
codex_budget_pct: 3
arms:
  - name: learn (trace)
    what: couch.agent.two from q3_parent (/home/yezus/agent/runs/lab/Q3-C0-rebind/20261026-111058/parent/parent.pt), --goals think, learning on (notes, ledger, REFLECT every 10 minutes, eps 0.1 and 0.5 on near retries, the chunk head and twin training on cuda:1, w 0 until a gate), 8 bodies in paced lock-step at 10 Hz on cuda:0, fleet on GPU 2, 15 minutes, seed 35001 (outside every read list), the R041 lives head live, at most 4 Codex calls in flight with starts 1 s apart (R056), capped at the meter at launch plus 3 points
p_success: 0.7
stop: runs to completion (about 16 minutes); stop for a crash, a breach or the cap
trace: the run logs under runs/lab/Q3-C0d-trace/
command: |
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn --learner /home/yezus/agent/runs/lab/Q3-C0-rebind/20261026-111058/parent/parent.pt --learner-module couch.agent.two --goals think --points 3 --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 15 --device cuda:0 --learner-dev cuda:1 --seed 35001 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/q3trace.py ../learn --out ../trace.json > ../trace.log 2>&1
---

## What it walks (Q3 C0-d)

- **One answer end to end:** its ask (`two/asks.jsonl`: the frame ticks), the prompt (`two/prompts.jsonl`), the answer
  (`two/answers.jsonl`), where it was used (`two/applied.jsonl`: the raw point and the carried point, the tile with both
  frames), the try (`two/tries.jsonl`: start, end, own-sensed outcome, gap, camera flag), any forced start inside it
  (`two/forced.jsonl`, `two/forced.bin`: 256 candidates, both costs, the pick, the propensity), the pads sent (`trace.bin`),
  the next prompt for that body (its "hands:" report), the stored rows (`two/rows.bin`: tick, label, executed pads equal to
  `trace.bin`'s), the head's updates and a probe's ranking before and after (`two/learn.jsonl`).
- **One note through a rewrite:** a note in an answer, its line in `notebook/notes.jsonl`, the REFLECT call
  (`two/reflections.jsonl`), and the rewritten `notebook/notebook.md`.
- **Checked beside:** `Route.oracle` is None (no `--oracle`); every call is gpt-6.1-sol at medium effort; the meter's start
  and end; game body-hours per wall-hour.

## What it cannot show

- Real-time H5 and the thinker-led base rates: C0-a and C0-b.
- Whether the head learns anything useful: the gate at C1's marks.
