---
id: Q3-C0d-luna
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: With gpt-6-luna as the thinker (gpt-6.1-sol is throttled today, R056, R058, R059) the exact Q3 learner module, learning on in paced lock-step, closes the loop for one thinker answer - ask frame, carried point, candidates, pads, own-sensed try outcome, the next prompt's report, stored rows, an update of the chunk head, a changed ranking - and carries one note through a notebook rewrite, with no 429.
falsifier: Any link breaks (as Q3-C0d-trace's falsifier), a 429 or more than 5 percent failed calls, a call to a model other than gpt-6-luna, the oracle set, or the meter rising more than 3 points.
primary: none (an instrument), so the links of one walked answer, one note through a rewrite, answers, tries and rows per body-hour, head steps, Luna's answer latency and points per body-hour in lock-step
effect: none
base_rate: none for this module; R046 closed the same kind of trace for Q2's climb learner
base_rate_source: R059
exposure_body_hours_per_arm: 2
max_hours: 0.6
codex_budget_pct: 3
arms:
  - name: learn (trace, Luna)
    what: couch.agent.two from a parent the command binds (scripts/parent3.py --model gpt-6-luna with R054's time-zero notebook; otherwise as q3_parent), --goals think, learning on (notes, ledger, REFLECT every 10 minutes, eps 0.1 and 0.5 on near retries, chunk head and twin training on cuda:1, w 0 until a gate), 8 bodies in paced lock-step at 10 Hz on cuda:0, fleet on GPU 2, 15 minutes, seed 35002, the R041 lives head live, at most 4 Codex calls in flight with starts 1 s apart, capped at the meter at launch plus 3 points
p_success: 0.7
stop: runs to completion (about 17 minutes); stop for a crash, a breach, a 429 lockout or the cap
trace: the run logs under runs/lab/Q3-C0d-luna/
command: |
  ~/venvs/gpu/bin/python scripts/parent3.py --out ../parent --bodies 16 --model gpt-6-luna --notebook /home/yezus/agent/runs/lab/Q3-C0-parent/20261026-100300/parent/notebook > ../parent.log 2>&1 || exit 1
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn --learner ../parent/parent.pt --learner-module couch.agent.two --goals think --points 3 --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 15 --device cuda:0 --learner-dev cuda:1 --seed 35002 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/q3trace.py ../learn --out ../trace.json > ../trace.log 2>&1
---

## Why Luna here

Q3 freezes gpt-6.1-sol as the one thinker model. Today Sol answers 4-5 calls and then refuses every call with HTTP 429 for
10 minutes, alone on the account and capped at 4 calls in flight (R059); gpt-6-luna answered 8 of 8 realistic calls at once
in 5-9 s during Sol's lockout. This card traces the whole pipeline with Luna so C0-d's links are checked today. It does not
choose the model for Q3's arms: that is the owner's choice (keep Sol and run the reads off-peak, or switch every arm to
Luna before anything is read). The time-zero notebook is R054's (Sol's prior) for this trace only; a Luna arm would get its
own time-zero REFLECT.

## What it walks

As Q3-C0d-trace: one answer end to end (`two/asks.jsonl`, `prompts.jsonl`, `answers.jsonl`, `applied.jsonl` and its tile,
`tries.jsonl`, `forced.jsonl`/`forced.bin`, `trace.bin`, the next prompt's "hands:" report, `rows.bin`, `learn.jsonl`
updates and probes) and one note through a rewrite (`notebook/notes.jsonl`, `two/reflections.jsonl`, `notebook/notebook.md`),
by `scripts/q3trace.py`.
