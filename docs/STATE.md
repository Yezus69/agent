# State (core, 2026-11-09 night, handoff): one mechanism on held decisions (D062). Held pads put the frozen weights on the mountain's route (R517, R525: 2,748, past every record). A new learner (scripts/one.py Bouts), pooled over 160-190 bodies, changes play within an hour on a signal that replicates - and three times learned what pays within seconds (the camera R526, a press cost R527, coins R529) while reach stayed flat or fell. Short-sighted credit is the open problem. RUNNING UNATTENDED: O102-reach, ends by itself about 00:10

## The owner's direction (his words)

- 11-09 evening, D062: "Give your full attention to one architecture and the core learning problem. No more design docs, learn
  from past sessions mistakes, I want you to solve the damn problem." No LLM, judge or teacher (H7); same code for all stars and
  for Bloodborne; stars are the measure; results first, failures in one line. He did not reply during the session.
- Odds given and kept: a learned new star in the session a few percent (none came); a life on the summit plateau 0.07 (none).

## What was found on 11-09 evening (R516-R529; sheets in runs/lab/bouts-2026-11-09)

- **The old play loop dithers.** Whole pad re-drawn every 0.3 s, a camera button 1.5 times a second, Mario still on 47 percent
  of course ticks; the planner adds nothing measurable to travel and halves the step rate.
- **Held pads reach the route (R517, R525).** Frozen O56 weights, no planner, no learner: 3.5-s holds put 2 of 70 course lives
  above 1,600 after landing, one at 2,748 and 2,677 from the summit; 1.5-s holds 5 of 151 (before: 1 in 680, none past about
  1,760). The sheets show the iron-ball trench and the fenced path; lives end standing still or knocked off. Long holds cost
  castle time; nothing has been within 2,000 of the summit.
- **Rarity pay is biased in every embedding (R518, R519).** Beside place it over-pays first-person view and under-pays fast
  movement; a fitted place net failed (O94). Pooled frame tokens ('where') tell near from far ground at AUC 0.93; a life's
  smoothed peak in it ranks with true reach at 0.44-0.46.
- **The learner needs many bodies (R522-R525).** One 32-body learner wrote nothing in 30 minutes. Five or six processes as one
  (--pool), a 60-minute window and the ridge chosen by replication (plain gradient wins) reach agreement 0.15-0.25 across
  20-24 groups; the shuffled twin takes no step.
- **It learns what pays within seconds, three runs in a row.** Mean-smoothed record pay: first-person view doubled (R526).
  Low-tenth pay plus 0.0005 per press: camera out, jumps cut fivefold, holds doubled, course time halved (R527). Low-tenth pay
  and a 200-s critic: coins 2.2 times the frozen twin's, course time 47 vs 27 percent, holds cut to 4-8 ticks, camera-left
  doubled (R529). Each time stick-still fell from about 20 to 3-6 percent of course ticks and idling to 1-2.
- **Reach never improved.** Pooled lives above 1,600: 2 of 534, 2 of 576, 4 of 904, against 1 of 96, 3 of 131, 4 of 107 for the
  frozen twins. The credit over minutes and by selection among whole lives stayed within 0.01 of zero in 600 pooled
  body-hours; no life qualified for imitation. The learner removes the long holds that carry a life up the route.

## The mechanism (scripts/one.py: Bouts, Surprise, switch_chance; 19 plumbing tests in couch/tests/test_bouts.py)

- A decision is a drawn pad that is held; each hold draws its switch chance (--bout 0.09 --bout-spread 3.3), shifted by a
  learned tempo (net.fast_h, fast_hb) and by the critic's recent surprise (net.fast_v; nearly inert).
- Pay: a life's records on 'where' rarity against its own best and its peers' lives (--novelty-progress 1 --novelty-space
  where --novelty-top 100 --write-progress 1 --pay-quantile 0.1), coins 0.1, a star 50, deaths 0; --press-cost exists.
- Credit, three paths, each its own step: per held decision through a linear critic on the trunk state (--write-lam 0.8,
  ONE_GAMMA sets its horizon); over minutes without a critic (--write-long); selection among whole lives (--write-life:
  Price's equation as a policy gradient). Only the first has ever replicated.
- A step is written only as far as groups of bodies agree (four per process; mean pairwise agreement less its standard error,
  averaged 10 minutes; --write-ridges), with a per-action and tempo bias; steps add up (--write-step per --write-window,
  --write-cap in all). --pool makes processes one learner (write.policy_mark shows they match). --write-elite imitates a life
  5 peer spreads above 50 peers; it never fired.
- Not in it: planner, practice engine, frontier memory, thinker. The trunk and pi head are frozen; the learner is the fast
  layer on top (net.fast_w, fast_w2, fast_b). Nothing deep learns yet.

## Running, and exactly what to do next

- O102-reach (runs/lab/O102-reach/20261109-221241, ends by itself about 00:10, nobody watching): frozen start weights, seven
  processes, holds of 1.5, 3.5 and 6.7 s. Read climb.json (lives above 1,600 / 2,000 / 3,000 per course body-h by hold
  length), make scripts/high_sheet.py sheets of the highest lives, record the result for card O102-reach.
- The next build, in order of what tonight's evidence points to: (1) a critic that can carry minutes - not linear in the
  frozen trunk state - trained on own held-decision play, feeding the per-decision credit that already replicates; (2) keep
  the long hold as the default in the course until credit can judge it (the learner cuts it for coins); (3) a sense of where
  the body is that the camera cannot move, before place pays anything again. lab/ideas.md has deep consolidation and a
  hold-level world model queued.
- Any claim about a learned layer still needs a frozen read from weights alone (O98-read is written; point it at the layer)
  and then the same read on the real-time fleet (H5).

## How to run

- O101-far.md is the template for a pooled learner; O102-reach.md for frozen holds. Three processes per GPU fit (70-100 ms
  per tick, 30 of them the learner's statistics). A pool under five processes cannot act (R528).
- `lab.py stop` waits minutes; an arm that started after it listed the directories needs its own `touch <arm>/STOP`.
- Reads: climb_read.py, move_read.py, where_read.py (place sense vs true positions, evaluation only). Weights by place: for
  recorded trunk states of each level, print still, press and tempo probabilities of a net.pt (star_windows hold the states).

## Weights

- Start of every arm: runs/lab/O56-three/20261108-013218/merged (net.pt, writer.pt); trunk from O15-on ckpt_u471902.
- Learned layers, each with its run's state: O97-pool (camera habit), O99-pay (few presses, long holds), O101-far (coins,
  short holds) under runs/lab/<card>/<stamp>/lead/net.pt. Token statistics for 'where': runs/core/senses/token_stats.pt.

## Still true

- 1 of 120 stars, never learned; no rung passed. The boss on the summit is untouched.
