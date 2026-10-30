---
id: Q3-onelearner
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: R177's learner, trained only by the change per tick of a progress sense that learns gpt-6.1-terra's pairwise judgements of the agent's own frames (a death forfeits the life's positive progress; every 5 minutes the thinker re-judges the moments the policy was paid most for beside random own moments), makes frozen play from power-on enter Bob-omb Battlefield more often as training proceeds, while the same system with the thinker's answers shuffled across pairs does not.
falsifier: In frozen lock-step reads from power-on (48 bodies x 6 game-minutes, seed 9001, presses held at 0.75, plan 1) of the 5-minute checkpoints, the learn arm's Bob-omb Battlefield entries before a first death over its last four checkpoints pooled are below 48 of 192 (12 of 48 per read, the plan's bar); or they exceed the control's pooled entries by fewer than 6; or the learn arm's castle entries pooled fall below 116 of 192 (four times the start read's 34, minus 20).
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, last four checkpoints pooled, learn vs control (start read R220 - castle 34, painting room 23, course 0); beside it castle and painting-room reach, deaths, how far into the course and how near the Chain Chomp's post (ladder.py bob metrics), training course entries per painting-room visit (supply.py), the sense's held-out pair accuracy, and its ranking of the replication pairs.
base_rate_source: R220
base_rate: 0
effect: R177 read 0-5 of 48 in the course per checkpoint (last four 1, 0, 1, 3); the bar is 12 per read.
exposure_body_hours_per_arm: 80
p_success: 0.25
codex_budget_pct: 5
max_hours: 2
stop: The cap (100 live minutes); earlier only for a crash, NaN losses, an idle learner, a broken first window, the Codex meter at 80 percent (D031), or a constraint breach. First window at 10 minutes - a looked-at sheet of the newest frames with their sense values ranks them sensibly; paid progress per life stays within the evaluator's net stage gain (no loop); the learner and the sense update; no telemetry in the loop. Frozen reads before the last four are not a stop reason (R209).
arms:
  - name: learn
    what: R177's learn command (Q3-squirrel-practice5) from R177's final weights and replay with the replay's old rewards cleared, no stored play (--old 0; the stores' labels are the old reward), the progress sense pre-trained 400 updates on the bootstrap pairs (runs/lab/Q3-onelearner-boot - 1,000 random pairs, 500 rare-beside-random and 1,742 rare-beside-high-sense pairs of own captured moments), reward = change of the sense per tick, a death forfeits the life's positive progress, arrivals pay nothing, the thinker (gpt-6.1-terra, medium, the Step 1 prompt with three frames per moment) judges 16 pairs every 5 minutes, one sense update per 4 learner updates; 32 bodies, split learner on cuda:0
  - name: control
    what: identical, with the thinker's answers permuted across the pairs of each judged chunk (--judged-shuffle 1), on cuda:1
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's final weights; its read on this code is R220 (34/23/0/7), not repeated
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  B=/home/yezus/agent/runs/lab/Q3-onelearner-boot
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --clear-rewards 1 --judged-boot $B --ps-pre 400 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1 --ckpt $P/learn/learner.pt"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --minutes 100 --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --minutes 100 --judged-shuffle 1 --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Step 2 of lab/proposals/2026-10-29-one-learner.md, built because Step 1 passed every bar (R221: hub 0.92, in-course 0.89,
false preference 0.035, both orders 0.95). One learner (R177's), one reward (the progress sense). The new-scene reward that R177
farmed is gone: its +1 arrivals are cleared from the loaded replay and the stores that carry them are not sampled.

**How it would reach the Chain Chomp star (rule 6 of the proposal).** Course entries from power-on first (this card's bar); the
sense ranks the painting room above the lobby only 23 of 34 times in Terra's own answers (R221), so the painting jump is paid
mainly through course-versus-hub judgements. Inside the course the sense learns only from the policy's own paid moments against
random ones, so in-course progress toward the post is weakly supervised; the post itself (a precise act on an object) is Step 3
and nothing here is shown to solve it.

**Choices not spelled out in the plan (the owner, 21:55: "use your best judgement").** Sense: an MLP of 128 units on the world
model's state (h, z) at the last of a 32-tick observation window, its own AdamW optimizer with weight decay, Bradley-Terry with ties
(equal = 0.5), a tenth of each judged chunk held out and its accuracy logged. Its features are computed without gradient into the
world model (R208). The paid progress follows the sense smoothed per tick (factor 0.9, about 1 s) and is written, with returns
propagated as in R177, when it has moved at least 0.5 since the life's last payment - the sense jitters about 0.27 per tick (R223)
and per-tick differences paid mostly noise; payments still sum to the life's net change, so walking out and back pays nothing.
Dark frames pay nothing; at each weight publish the smoothed value is re-anchored by the new sense's shift, so a retrain pays no
jump. A death writes minus the life's positive progress at the sensed death row and stops the return there (the correction from
0b2d02d7). Ratio 16 with no stored play gives R177's own update target (R223: ratio 8 left the learner idle). Only deaths and
writes of at least 0.1 are replay focus events. Bootstrap (runs/lab/Q3-onelearner-boot, no telemetry in any choice): chunk 0 is
1,000 pairs of random own moments; random moments are almost never in the course (about 0.2 percent of the late
capture), so chunk 1 is 500 pairs of one of the rarest 1 percent of own moments - rarity measured on the agent's own visual tokens
(mean distance of a moment's token mean to its 10 nearest among 20,000 own moments) - beside a random own moment; chunk 2 is the
next 1,742 rarest own moments each beside a moment that the chunks 0-1 sense valued in its top 20 percent (castle and painting-room
scenes), because that sense ranked the course below them (R223). Live pairs are the
16 moments with the most progress paid in the preceding second (30 s to 5 min old) beside random own moments, one order each,
sides random.

**Amended 10-30 00:15, before launch, from Q3-onelearner-trace2 (its trace file).** (1) Bootstrap chunk 3: 853 pairs of moments
the chunks 0-2 sense valued in its top 10 percent and that look rarest within them (20 percent of those are course moments by the
evaluator's later check, against 0.2 percent of all moments) beside common moments of the same top 10 percent; the chunks 0-2 sense
ranked a random course moment above a random painting-room moment only 0.68 of the time. (2) The live judge's prompt adds one generic
sentence, "Use everything the screens show to tell where Mario is, including what the HUD displays.": on the trace's live pairs the
moments paid most were castle-grounds views that Terra took for the course 3 times in 6 against castle moments; with the sentence,
on the same images, those three are right (live pairs 13/20 -> 15/20) and the dev set did not get worse (hub 48/48, same 48/48,
course 47/48). Bootstrap labels keep the Step 1 prompt. (3) At launch, the learn arm's ps0.pt is scored on all 179,808 own moments
of the capture with the evaluator's zones (evaluation only): the run continues if a random course moment beats a random
painting-room moment and a random castle moment at least 0.80 of the time (the gate set in Q3-onelearner-trace2); otherwise it is stopped as a broken instrument.

**Amended 10-30 00:20, before the relaunch, after R225 (stopped at the gate before play).** The sense fitted the 67 bootstrap pairs
that compare a course moment with another stage (64 of 67; Terra put the course higher in all 67, only 10 of them against the
painting room) but did not generalise to the 345 course moments. Chunk 4: 800 pairs drawn among the moments the R225 sense valued
in its top 0.5 percent (moments may recur) - mostly painting-room and course scenes (by the evaluator's later check 693 and 167 of
899), so Terra orders exactly the comparisons that were missing. Everything else, including the 0.80 gate, is unchanged.
