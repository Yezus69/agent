---
id: Q3-point-learn
question: Q3
kind: learning
author: claude-opus-5-5 (D026 build)
charter: e33685e62074
hypothesis: Under gpt-6.1-terra's commands, a body that steers every tick toward the running step's target as found by a pointer learned online from Terra's own named things (2-3 per answer) completes more of Terra's steps that have a target and leaves the moat more often per moat body-hour than the same body whose steering pointer learns from points shuffled across answers, and the gap opens after learn's pointer gate opens and grows over checkpoints.
falsifier: learn's pointer gate never opens in 150 game-minutes (held-out hit within 32 px of the arm head minus its label-shuffled copy below 0.15, or the answer-clustered bootstrap 5th percentile at or below 0) - the pointer does not learn where Terra points; or, once it is open, learn's done share on graded steps with a target and its moat exits per moat body-hour are no higher than the twin's in the 15-minute windows after it opened.
primary: Terra's done share on graded steps with a target, and moat exits per moat body-hour (evaluator), learn vs the shuffled-pointer twin per 15-min window and over checkpoints; beside them per 5-min window the pointer's held-out hit (arm head, label-shuffled, phrase-shuffled, on frames with 1 vs 2-3 things), the gate, the confidence threshold and the share of ticks steered, and per 15-min window done share overall and by kind (swim to shore, exit water, run to a door ...), median seconds to leave the moat, castle -> painting room passes per visit, deaths per body-minute alive, points
effect: done share on target steps learn minus twin >= 0.08 after the gate opens (swim-to-shore and exit-water steps finish 0.10-0.13 today); moat exits per moat body-hour +25% (learn4 by this card's bodyread rules, 64.4 learn, 63.3 twin; learn2's 49-63 came from the older breakdown rules)
base_rate: Q3-body-learn2 (runs/lab/core-link/breakdown.json) - done share learn 0.222, twin 0.258; swim-to-shore and exit-water steps 0.10-0.13; 60% of Terra's steps start in the moat; moat exits 49-63 per moat body-hour by the breakdown's rules, median 30 s per moat episode; two thirds of hint points never reached the hands. Q3-body-learn4 by this card's bodyread rules (curves_final.json, R073) gives 64.4 exits per moat body-hour in learn and 63.3 in the twin, 15-min windows 46.6-73.5 and 46.6-83.2; Terra's done share per full window 0.22-0.27 in learn and 0.15-0.25 in the twin
base_rate_source: R069
exposure_body_hours_per_arm: 20
max_hours: 3
codex_budget_pct: 20
arms:
  - name: learn
    what: couch.agent.body from runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt (f5 Dyn, foot and flow and the f5_sol reflex frozen; Terra's time-zero notebook, R066), --goals think, learning on (learn4's heads and gate unchanged; experiments cut from learn4's 0.3, and 0.5 on a failed kind, to 0.05 by --xp 0.05,0.05, because they fed heads whose gate never opened in 18 body-hours, R073, and would leave half of the moat's decisions unsteered; the pointer added), 8 bodies paced lock-step at 10 Hz on cuda:0 with training on cuda:0, fleet on GPU 2, from power-on, restart every 30 game-minutes with saves kept, 150 minutes, seed 36001, the R041 lives head, at most 4 Codex calls in flight across both arms, capped at the meter at launch plus 20 points shared by both arms
  - name: control
    what: the shuffled-pointer twin - identical (--shuffle 1), except its steering pointer trains on points drawn from other answers of the same arm in its last 30 game-minutes (phrase and tokens kept) and, as in learn4, every controller label is shuffled the same way; its Terra sees the true frames and outcomes; its pointer steers exactly when learn's pointer gate is open and its heads exactly when learn's head gate is open (--yoke learn's gate.json; point_gate.json beside it); its confidence threshold is set at learn's held-out coverage (point_gate.json), taken on its own held-out confidences; on cuda:1; no frozen arm tonight (D026, as D025), so the verdict rests on frozen real-time reads of both arms' last checkpoints afterwards
p_success: 0.4
stop: the planned read at 150 game-minutes; earlier only for a broken instrument at the 30-min first window (protocol 4), a constraint breach (frame-to-pad p99 at or above 50 ms is one), or spend (the run stops itself at the cap)
trace: lab/cards/Q3-point-learn.trace.md
command: |
  P=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  CAP=$(~/venvs/gpu/bin/python -c "from couch.agent.s2 import S2; s = S2(model='gpt-6.1-terra'); print(s.weekly + 20); s.close()") || exit 1
  export BODY_CAP=$CAP
  A="--learner $P --learner-module couch.agent.body --goals think --points 20 --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 150 --restart-every 30 --seed 36001 --xp 0.05,0.05"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn $A --device cuda:0 --learner-dev cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/drive.py --run ../twin $A --shuffle 1 --yoke ../learn/body/gate.json --device cuda:1 --learner-dev cuda:1 > ../twin.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/bodyread.py .. --out ../curves.json > ../curves.log 2>&1
  ~/venvs/gpu/bin/python scripts/pointsheet.py ../learn --out ../sheets_learn > ../sheets.log 2>&1
  ~/venvs/gpu/bin/python scripts/pointsheet.py ../twin --out ../sheets_twin >> ../sheets.log 2>&1
---

## Why (D026, the owner's override)

"Build the body that steers every tick to a pointer learned online from Terra's own points, with Terra pointing at 2-3 named
things per answer. Run 8 learning vs 8 shuffled-pointer, about 20 Codex points, and stop learn4 when it is ready."

- R072: a head on the store's DINOv3 PCA-64 tokens trained on 3,448 thinker points re-finds where the thinker points on held-out
  bodies 0.622 within 32 px (two-thinker agreement 0.646, prior 0.114), and on frames 12-30 s later 0.656 vs 0.183 for the stale
  pixel the body steers to today. Its phrase-shuffled copy scored the same: one obvious target per frame. Naming 2-3 things per
  answer gives the words-to-where contrast; the phrase-shuffled copy here is the diagnostic.
- Q3-body-learn2 (`runs/lab/core-link/breakdown.json`): 60% of Terra's steps start in the moat; swim-to-shore and exit-water steps
  finish 0.10-0.13; two thirds of hint points never reached the hands (stale, median 9.6 s ask to start, or carried off frame).
- 10-16: with true target geometry the planner reaches 99.8% of targets; with a pixel estimate the servo 67%, the planner 48%.
- Prior art (`scripts/lab.py prior pointer`, `grounder`): R072 (offline, the same head); 10-20 hybrid pointer (a student's
  visibility did not know whether the target was in view, AUC 0.46). Materially different: trained online from this run's own
  answers, several named things per frame, a held-out confidence threshold below which the body falls back to learn4, and the
  estimate is the planner's goal every tick, closed loop.

## What changes against learn4 (two changes; learn and the twin differ only in the steering pointer's labels)

1. The pointer and steering below.
2. Experiments at 0.05 on every kind in both arms (`--xp 0.05,0.05`, a281893), against learn4's 0.3 and 0.5 on a failed kind.

The learn-vs-twin contrast is untouched by the second change, because both arms run it. A comparison with learn4's numbers
carries both changes.

- Terra's answer adds `things` (2-3 things on the NOW frame, {name, x, y} in its pixels) and each step's `target` (one of those
  names or empty). Prompt and schema hashes are in the manifest (body_loaded line of each log).
- `couch/agent/point.py`: R072's head and loss, trained off the pad-loop thread on every named thing (the ask tick's tokens and
  the name's EmbeddingGemma-2 embedding), with a label-shuffled copy (points from other answers of the arm within 30 game-minutes,
  phrase kept) for the gate and a phrase-shuffled copy (phrases from other answers, points kept) as the word-reading diagnostic;
  at most 16 uses per training label on average (replay ratio); held-out bodies (i % 4 == 3) are never trained on.
- Gate every 5 game-minutes on the last 3,000 held-out things: open when n >= 30, gain >= 0.15 and the answer-clustered
  bootstrap 5th percentile > 0; open stays open. The confidence (softmax mass in the 3x3 cells around the argmax) threshold is the
  lowest one whose held-out precision within 32 px is >= 0.5 (at least 10 above it), recalibrated at every check. learn writes its
  coverage at that threshold (the share of its held-out things above it) into `point_gate.json`. The twin sets its threshold at
  the same coverage of its own held-out confidences, so once the yoke opens it steers on about the same share of target ticks.
  Its own calibration would give no threshold at all: its shuffled head never reaches precision 0.5.
- Steering, once open, every tick for a body whose running step has a target: the estimate on this tick's tokens, an EMA per body
  (alpha 0.5; a jump above 48 px is held one tick and taken when it repeats), used above the threshold as the planner's goal in
  place of the carried hint.
  - A greedy decision of a steered body always runs the planner's candidate, even if learn4's head gate opens and the head prefers
    another.
  - It re-plans toward the current target at the first steered tick at least 3 ticks (`--replan`) after its last plan, and sends
    the new plan's first pads. A tick below the threshold delays the re-plan to the next tick above it.
  - Experiments keep learn4's 2-s chunks with logged propensities at eps 0.05 on every kind (--xp; learn4 ran 0.3 and 0.5 on a
    failed kind, and swim-to-shore steps are mostly graded no).
  - `steer_exec` counts the ticks whose sent pad comes from a plan toward the steer target made at most 2 ticks before (`--replan` minus 1).
  Below the threshold, with no target, or before the gate opens, the body is learn4.

## Sizing

- Graded steps: learn4 graded 2,583 steps in 76 minutes (10.1 body-h) in its learn arm, so about 5,000 per arm in 150 minutes;
  if 60% have a target, 3,000. At a done share of 0.25 the unclustered standard error of a between-arm difference is 0.011;
  with 8 bodies per arm and a design effect of 3-4 it is about 0.02, so 0.08 is detectable at 80% power over the windows after
  the gate opens if it opens within the first 45 minutes.
- Moat exits: by this card's bodyread rules, learn4's final read (`runs/lab/Q3-body-learn4/20261026-181654/curves_final.json`,
  R073) gives 64.4 exits per moat body-hour in learn (11.3 moat body-h) and 63.3 in the twin (9.8 moat body-h). Its 15-min
  windows range 46.6-73.5 in learn and 46.6-83.2 in the twin (sd 9.9 and 12.1 over 9 windows). learn had 728 exits in 136
  minutes, so about 800 per arm in 150 minutes. +25% (16 per moat body-hour) is about 5 Poisson standard errors unclustered.
  Against the window spread (10 windows per arm, sd about 11) it is about 3.3.
- Pointer data: learn4 answered about 32 times a minute per arm; at 2.5 things per answer and 3/4 of bodies training, about 60
  training labels a minute, so R072's 2,586 labels by about minute 45 and the held-out n of 30 within about 2 minutes.
- Points: learn4 used about 4.6 points an hour for both arms (meter 11 -> 15 in 52 minutes); 150 minutes is about 12, under the
  20-point cap with longer answers.

## Reads

- First window (30 min, protocol 4): things per answer and the share of steps with a target; stored labels equal the store's
  tokens at the ask tick (things.jsonl sha); pointer updates run and its held-out hit sits beside its two shuffled copies; once
  the gate opens, steer share > 0, closed-loop re-plans fire and sent pads equal the logged ones (bodywindow); frame-to-pad p99
  under 50 ms; the sensors read true on a sheet (pointsheet); no telemetry in the agent.
- Every 5 min per arm (bodyread `point`): pointer hits, gate, threshold, steer share, and the executed steer share
  (`steer_exec_share`). Every 15 min per arm (bodyread `windows`):
  done share overall, on target steps and by kind, moat exits per moat body-hour and median seconds to exit, painting-room passes,
  deaths per minute, points. Training-time curves are diagnostics; the verdict rests on frozen real-time reads afterwards.

## What it cannot show

- Whether the pointer's words generalise beyond this game's first area: one seed, one notebook, one area dominated by the moat.
- Whether steering helps on steps whose target the pointer cannot see (below its threshold the body is learn4).
