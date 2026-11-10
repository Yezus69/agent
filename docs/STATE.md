# State (core, 2026-11-09 evening): one mechanism on held decisions (D062). Held pads put the frozen weights on the mountain's route (R517, R525: 2,748, past every record). A new learner (scripts/one.py Bouts), pooled over 160 bodies, changes play within an hour on a signal that replicates - and twice learned exactly what it was paid within seconds of a decision (the camera, R526; a press cost, R527) while reach stayed flat. Its credit is short-sighted; that is the open problem. RUNNING: O100-far to about 21:55

## The owner's direction (his words)

- 11-09 evening, D062: "Give your full attention to one architecture and the core learning problem. No more design docs, learn
  from past sessions mistakes, I want you to solve the damn problem." No LLM, judge or teacher (H7); same code for all stars and
  for Bloodborne; stars are the measure; results first, failures in one line.
- Odds given and kept: a learned new star in the session a few percent; a life on the summit plateau 0.07; a star 0.01-0.02.

## What was found today (evidence in runs/lab, sheets in runs/lab/bouts-2026-11-09)

- **The old play loop dithers.** Whole pad re-drawn every 0.3 s, a camera button 1.5 times a second, Mario still on 47 percent
  of course ticks; the planner adds nothing measurable to travel and halves the step rate.
- **Held pads reach the route (R517, R525).** Same frozen weights (O56 merged), no planner, no learning: 3.5-s holds put 2 of 70
  course lives above 1,600 after landing and one at 2,748, 2,677 from the summit; 1.5-s holds 5 of 151 (before: 1 in 680, none
  past about 1,760). The sheets show the route: the iron-ball trench, then the fenced path; lives end standing still or knocked
  off. Mean travel does not rise, deaths fall, the castle gets slower: the hold must be learned per place.
- **Rarity pay is biased in every embedding (R518, R519).** Beside place it over-pays first-person view (+0.2 to +0.9 SD) and
  under-pays fast movement; a fitted place net failed (O94). The frame's tokens pooled over the screen ('where', nothing fit)
  tell near from far ground at AUC 0.93 / 0.91; a life's smoothed peak in it ranks with true reach at 0.44-0.46.
- **One 32-body learner is too slow; the signal needs data and regularisation (R522-R525).** Agreement between groups of bodies
  on the credit is 0.02-0.05 per decision for 32 bodies and nothing was written in 30 minutes. Recomputed on one scale it is
  +0.06 at ridge 1 and +0.36 at ridge 100 with a 60-minute window.
- **The pooled learner learns, and learns the pay (R526).** Five processes as one: agreement across 20 groups rose to 0.25, the
  layer moved 0.43 -> 0.81 RMS in an hour; against the frozen twin the stick is held still on 3-4 percent of course ticks (from
  21), coins per body-hour 10-11 vs 5.2 - and first-person view doubled, holds shortened, reach flat (2 of 534 course lives above
  1,600). The shuffled twin took no step.
- **With the pay corrected it learned the correction (R527).** Pay sense as the lowest tenth of its last 20 s plus 0.0005 per
  button press: the camera stayed out (course camera-right 0.158 -> 0.058 of decisions), standing 39 -> 18-24 percent, idle
  10 -> 1-2 - and jumps fell fivefold, holds doubled, course time halved, reach worse than the frozen twin (2 of 576 course
  lives above 1,600 vs 3 of 131). The two changes went in together, so which kept the camera out is unread.
- **Only seconds-scale credit replicates.** Per-decision agreement reached 0.18-0.25; the minutes-scale and whole-life
  credit stayed within 0.01 of zero over 200 pooled body-hours, and no life ever qualified for imitation.
- **10-minute lives starve the course** (68 percent never reach it under mixed holds); runs now use 30-minute games.

## The mechanism (scripts/one.py: Bouts, Surprise, switch_chance; 19 plumbing tests in couch/tests/test_bouts.py)

- A decision is a drawn pad that is held; each hold draws its switch chance (--bout 0.09 --bout-spread 3.3), shifted by a
  learned tempo (net.fast_h, fast_hb) and by the critic's recent surprise (net.fast_v; nearly inert).
- Pay: a life's records on 'where' rarity against its own best and its peers' lives (--novelty-progress 1 --novelty-space
  where --novelty-top 100 --write-progress 1), coins 0.1, a star 50, deaths 0; the sense read as the lowest tenth of its last
  20 s (--pay-quantile 0.1). A press cost (--press-cost) exists and at 0.0005 swamped the slower pays (R527).
- Credit, three paths, each its own step: per held decision through the critic (--write-lam 0.8, fading per decision); over
  minutes without a critic (--write-long); selection among whole lives (--write-life: a life's choices credited with how much
  more it was paid than its peers - Price's equation as a policy gradient). Only the first has replicated so far.
- A step is written only as far as groups of bodies agree (four per process; mean pairwise agreement less its standard error,
  averaged 10 minutes; the ridge the groups agree on most, --write-ridges; plain gradient wins so far); a per-action and tempo
  bias; steps add up (--write-step per --write-window, --write-cap in all). --pool makes several processes one learner
  (write.policy_mark shows they match). A life 5 peer spreads above 50 peers is imitated once (--write-elite).
- Not in it: planner, practice engine, frontier memory, thinker. The trunk and pi head are frozen; the learner is the fast
  layer on top. Deep consolidation, a hold-level world model and search are queued in lab/ideas.md, not built.

## Running, and exactly what to do next

- O100-far (runs/lab/O100-far/20261109-201237, to about 21:55): pool far (far0-2, critic and traces at 0.9995 per tick, a
  200-s horizon, ONE_GAMMA) against pool near (near0-2, the 33-s critic), both paid records on the low-tenth sense and HUD
  with no press cost; hold frozen. Read at the end: scripts/climb_read.py (lives above 1,600 / 2,000 per course body-h, far
  vs near vs hold), scripts/move_read.py, and the weights by place of far0 and near0 (scratch read_weights.py pattern: C-up
  and camera in the course against the start's 0.120 / 0.157 / 0.158 - near0 says whether the low tenth alone keeps the
  camera out). Record R528.
- If far reaches further: continue it from its own state (the lead's net.pt for every process, each process's own
  writer.pt, novelty.pt and lives.jsonl) and run O98-read (frozen, weights only, point it at the lead) beside it; then the
  same frozen read on the real-time fleet (H5) before any claim.
- If neither moves reach: per-decision credit cannot carry minutes even through a longer critic. Next candidates, none
  built: a critic that is not linear in the frozen trunk state; credit over holds chained into a route (a hold-level world
  model and search, lab/ideas.md); or pay that arrives within seconds of real progress, which needs a sense of where the
  body is that the camera cannot move.

## How to run

- O100-far.md is the template. Three processes per GPU fit (about 100 ms per tick, 30 of them the learner's statistics).
- `lab.py stop` waits minutes; an arm that started after it listed the directories needs its own `touch <arm>/STOP`.
- Reads: climb_read.py, move_read.py, where_read.py (place sense vs true positions, evaluation only).

## Weights

- Start of every arm: runs/lab/O56-three/20261108-013218/merged (net.pt, writer.pt); trunk from O15-on ckpt_u471902.
- Learned layers: O97 (camera habit) runs/lab/O97-pool/20261109-172127/lead/net.pt; O99 (few presses, long holds)
  runs/lab/O99-pay/20261109-182810/lead/net.pt. Token statistics for 'where': runs/core/senses/token_stats.pt.

## Still true

- 1 of 120 stars, never learned; no rung passed. The boss on the summit is untouched; nothing has been within 2,000 of it.
