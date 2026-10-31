# State (core, 2026-10-31 17:20): START HERE - this file, then result rows R280-R295

- **Owner 10-31 13:00: complete the hurt sense, add a danger sense, prove they work and improve play by reading the weights; no
  hour run until the complete system has no gaping holes.** Done this session except the last clause: pain is sensed and learned
  but does not yet improve play (R287, R289). Q4-up2 (the hour run with pain) is not written; it waits for the owner.
- **Why every hurt head on the state failed (R281, quarantined probe):** the world model's state drops the health display (74 percent
  of units, a 1-s fall at chance under water) while the frame's tokens carry it (99 percent, fall AUC 0.99).
- **Health sense (couch/agent/squirrel.py Health; R282, R284):** a small head over the 15 x 20 x 64 token grid reads the display's
  units (0-8, unknown), taught only by Terra's per-frame readings (scripts/hurt.py label; Terra 97.8 percent exact vs the game). A
  reading counts only at a confidence that is 99 percent right on Terra's validation frames (gate 0.99, stored in the head). Its
  weights look at the POWER meter: saliency peaks at the meter and blanking that 3 x 3 window costs 37 points (scripts/health_look.py).
  Held-out replays: 83 percent of losses caught (water 85), 81 percent of pains real. Live (R289): 86 percent caught, 88 percent real,
  3.4 false per body-hour, units 1.12 x true. Head: runs/lab/Q4-health2/20261031-141207/health/health.pt (16,272 Terra frames in
  runs/lab/Q4-health*/levels*). A one-second rule halved recall (R285); the 3-tick rule stays.
- **Pain (Pain rule; scripts/squirrel.py --health H --pain 1 --pain-k 10):** a lower reading held 3 confident ticks pays -0.125 per
  unit (a whole display = one death) at the tick it first held. Replay keeps a pain column; the 3-s credit ends at the death flag,
  not at any negative reward; Terra's relabel and the repay keep pain and deaths (both holes closed, tests fail if they return).
  Charged to the last 1 s of decisions: over 3 s it churned presses with no decision effect (R286); over 1 s no churn, and held-out
  decisions before hits became less likely at 1,000 offline updates (-0.117 vs -0.056 without pain), fading by 2,000 (R287).
- **Danger sense (danger head; R288, R291):** a small head on the state learns the pain of the next 3 s from the agent's own pain.
  Offline AUC 0.89 separating moments before a real hit from calm ones; trained live for 15 minutes 0.87 (critic 0.77 vs 0.70
  without pain). As part of the credit's potential it added nothing to decisions (R288), so it is a sense, not in the credit.
- **Live (R289, R290 correction):** both arms 15 minutes from q4_pay_learn, everything ran, no runaway, 491 pains none late. Play did
  not improve: frozen reads (seeds 9001-9002, 96 lives each) deaths 37 with pain vs 26 without, health lost 0.91 vs 0.80 units per
  body-minute, course 94 vs 95. Training-time loss was higher from the first 5 minutes (0.96 vs 0.78), before the credit was on.
- **The hole that remains (R291, R292):** the actor's update is 72 percent self-imitation and 4 percent imagination; pain reaches
  decisions only through the 1-s credit term at weight 0.05. Self-imitation is the anchor, not the blocker: with it off (owner's go,
  R292) the actor ran away to pressing buttons in every arm, pain or not (summed press probability 0.37 to 3.3-3.8, castle choices
  changing 20-35 times more) - R268's runaway at weight 0.05. It stays.
- **A lead (R293, owner's go):** counting each pain more in the 1-s credit only (--pain-c; replay, critic, danger head and
  self-imitation unchanged). 4 times fades like 1 time (the card's primary, VN). 10 times, read beside it, held through 2,000 offline
  updates: decisions before real hits -0.19 vs calm (interval -0.24 to -0.15), beyond its shuffled twin at 1,000-2,000 updates (-0.13
  at 2,000) and beyond no pain, presses 0.40 (no pain 0.41), route alignment 0.18 (0.16). Found in a read-beside arm.
- **Live, pain makes play worse (R294, R295 correction; R289 the same way):** with --pain-c 10, 15 live minutes, everything clean (live
  sense 88/88 percent, surgery verifies, no runaway), but frozen play on seeds 9001-9004 (192 lives per arm): deaths 82 with pain vs 57
  without (every seed), health lost 1.02 vs 0.81 units per body-minute (every seed), course 184 vs 178. Training-time loss was higher
  with pain from the first 5 minutes, before the decision credit was on, in both live runs - so the harm likely enters through pain in
  the replay's rewards (critic, self-imitation, reward head), not the 1-s credit. **Pain stays out of any long run.** Next candidates
  (owner's call): pain kept out of the rewards and read only by the 1-s credit and the danger head (tests the path in live play), or
  an offline diagnosis of what pain in the critic's returns does to self-imitation, or the hour run without pain.

## Before (10-31 morning, R267-R274)

- The 3-s sense credit (--pawr 0.05 --pawr-k 30 --pawr-warm 1000) moved held-out route decisions toward real height gain (R272) and
  traced live (R273); at 1 s it pays camera views and at 0.2 it churned (R268, R269). Terra's words do not carry the frontier (R267).
- Sense: Huber on Terra's within-review rating differences, reserve by within-life rise; boot pool runs/lab/Q4-up-boot/pool_rise2.
- R262 pay rule (records, Terra relabel, death -1.0); R237 SP Terra whole-life reviews (q4_parent); no learned policy took a star.
- How to use Terra (owner, 10-30): whole lives in time order, its own milestones, high effort, strict JSON schemas.

## What the system is

- One learner (couch/agent/squirrel.py; driver scripts/squirrel.py): world model + actor-critic; actor = imagination +
  self-imitation (0.05) + the 3-s sense credit (0.05, pain over its last 1 s); reward = records of the progress sense, Terra relabels
  of restart-born lives, a sensed death -1.0, pain -0.125 per unit lost; restarts every 6 game-minutes.
- Senses: progress (Terra reviews), lives/deaths (HUD reader), health (token head, Terra-taught), danger (state head, own pain).
- Offline tests: scripts/credit_offline.py (--health, --pain-k, --pain-shuffle, --hits) + credit_read.py; scripts/hurt.py (label,
  pick, fit, read, live); surgery.py now maps and reads the danger head and scores heads before real hits (evaluation only).

## Known holes (next)

1. Pain and danger do not steer decisions enough (above). 2. The critic cannot see the session's record (records pay is
   non-Markov to it); lives after a death are not relabelled. 3. Imagination is wrong-signed at the frontier, its reward head silent.
4. The idle map navigator (phi, prog, qout) is still in the code and checkpoints (75 references; remove in its own change).
5. The 15-minute upgraded learner dies more than the frozen copy (R273: 18; R289: 16-21 vs 5-12) while entering the course faster.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: Q4-pay runs/lab/Q4-pay/20261031-035531; Q4-up-trace runs/lab/Q4-up-trace/20261031-104827; Q4-pain-trace
  runs/lab/Q4-pain-trace/20261031-150137 (checkpoints, pain.jsonl, live_sense.json, watch/); offline cards runs/lab/Q4-pain-off*,
  Q4-danger-off; health labels and heads runs/lab/Q4-health, Q4-health2, Q4-health3; probe runs/lab/Q4-hurt-info (quarantined).
- Codex weekly meter 57 (cap 80, D031). Disk 913 GB free.
