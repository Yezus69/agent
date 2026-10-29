---
id: Q3-chooser4
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: With the stable habit and hindsight hands of Q3-practice6, letting the thinker choose which of the agent's own rarest remembered moments to practise (every 3 minutes it sees 12 thumbnails of them with the brief and picks one; the practice engine then favours routes to that moment, also where the frontier gate is shut; it never scores an outcome) makes the agent enter Bob-omb Battlefield from power-on more often than the same system choosing by rarity alone, because rarity alone almost never offers the painting jump (measured on practice6's memory - the course is the rarest candidate from painting-room views at most 2 percent of the time).
falsifier: In frozen lock-step reads from power-on (the agent with a frozen copy of its goal memory and its last pick, presses held at 0.75, no camera buttons, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's Bob-omb Battlefield entries before a first death in its last four checkpoints pooled are below 12 of 192, or do not exceed the rarity-only control's by at least 6; or its castle entries pooled fall below four times the start read's minus 20.
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, last four checkpoints pooled, learner (thinker picks) against control (rarity only); beside it the thinker's picks (chooser.jsonl, with the evaluator's zone of each picked moment, scored after the run), castle and painting-room reach, deaths, and practice-time course entries per 5 minutes.
base_rate_source: R212
base_rate: 0
effect: Q3-practice6 (rarity only) - frozen BoB 0-1 of 48 per read over 40 minutes with the commute kept (castle 38-40); practice-time course entries 0-1 per 5-minute window across 32 bodies.
exposure_body_hours_per_arm: 100
p_success: 0.3
codex_budget_pct: 3
max_hours: 2
stop: The cap (100 live minutes); earlier only for a crash, NaN losses, an idle learner, no goals set in the first 10 minutes, a Codex meter at the cap, a constraint breach, or a broken thinker sheet - in the first 15 minutes the saved sheets (learn/sheets/) and the thinker's reasons are looked at, and the run stops if its reasons name things the sheet does not show. Frozen-read numbers before the planned read are not a stop reason.
arms:
  - name: learn
    what: Q3-practice6's learn arm (R177 world model and actor frozen as the habit, separate hindsight hands, frontier gate at the 10th percentile) plus the thinker goal chooser (gpt-6.1-terra, medium effort, one call every 60 s for the whole arm, weekly cap 60 percent); both arms allow routes up to 90 s (practice6 30 s), since from the painting room only lives that walked to the far wall and jumped reach the course
  - name: control
    what: the same system without the chooser (goals by rarity alone), on cuda:1
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 learn's final weights read at the start with the same protocol, without a goal memory
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  A="--labels $L --seed 71 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.25 --old 0.3 --ratio 16 --envs 32 --minutes 100 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --practice 1 --practice-gate 0.1 --practice-far 900 --wm-freeze 1 --actor-wait 1000000000 --hs 1.0 --hands-pre 3000 --goal-p 0 --no-camera 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --chooser 1 --chooser-every 60 --chooser-cap 60 --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --ckpt $P/learn/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --practice 1 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Practice6 kept the commute and practised at the frontier, but its memory almost never offers the jump that matters: only
1-3 percent of painting-room moments led any life into the course, and rarity prefers obscure corners. A first-time player jumps
into the painting because the manual says paintings are doors to worlds. Here the agent's own thinker reads that manual and looks
at the agent's own rarest moments, and chooses which one the hands should practise reaching. It plans; it never judges an attempt.
The hands, the habit and the self-checked arrivals are unchanged.

**Q3-chooser amended 10-29 17:05 before launch, then relaunched as this card 17:40 (the owner's Codex go-ahead: "Yes you may
spend more than 2% of codex or even more if needed").** The thinker picks every 60 s (was 180 s) with the weekly cap at 60 percent
(was 40); games restart every 6 game-minutes as in R213. Q3-chooser had also set 15-minute lives on a training-supply number
(Q3-wander's control entered the course on 3.5 percent of painting-room visits against R213's 2.0); it was stopped during the
hands' pre-training (R215, NR) because R214's frozen reads point the other way - that control entered the course 4/528 from minute
30 against R213's 18/528. Why the faster picks: one real call through this exact path (the prompt, a 12-tile sheet, the PICK
schema, gpt-6.1-terra at medium effort) answered in 9.0 s for 12.8k tokens with the meter unchanged at 29 percent. Measured
on R213's goal memory with the evaluator's levels: the gate shuts 85 percent of painting-room views; from 13 percent of those shut
views a course moment is among the futures of matching memories; and three rarity rules the agent could compute itself (rarity of
the view, of the goal, and of what followed the goal) all send castle bodies back to rare grounds spots a third of the time or more.
Rarity alone cannot pick the painting; the thinker's pick, favoured also where the gate is shut, is what this card tests.

**Q3-chooser3 (10-29 18:30): the thinker's sheet repaired after R216 (BR).** Q3-chooser2 was stopped at 37 live minutes: its sheet
of the 12 rarest remembered moments was mostly castle-grounds views (outdoor views always look rare to a view memory) at 128x96
per tile, the thinker picked the course 3 times in 37 and its reasons named things the agent never reached (a penguin, the summit
boss), and no sheet was saved. Now each tile is 256x192 (stored at that size when the moment is remembered), a top row lettered
A-D shows four places the agent reaches in most of its lives (the densest view clusters) so the thinker can choose beyond them,
the question asks for progress "beyond what it already does", and every sheet is saved (learn/sheets/NNNN.jpg, numbered in
chooser.jsonl) for the first-window look. Everything else is Q3-chooser2.

**Q3-chooser4 (10-29 18:40): colours fixed after R217 (BR).** The sheet reached the thinker with red and blue swapped (frames are
RGB; the sheet flipped them before the Codex client flipped them again). The sheet now stays RGB, and a plumbing check sends a
pure-red frame through the sheet and the client's image writer. Everything else is Q3-chooser3.
