# State (core, 2026-11-09 evening): one mechanism on held decisions (D062). Held pads put the frozen weights on the mountain's ball path (R517, past every record); a new learner (scripts/one.py Bouts) credits held decisions and is written only as far as groups of bodies agree; its signal is real and weak with 32 bodies (R522). RUNNING: O96-bout until about 17:55, then O97-pool

## The owner's direction (his words)

- 11-09 evening, D062: "Give your full attention to one architecture and the core learning problem. No more design docs, learn
  from past sessions mistakes, I want you to solve the damn problem." No LLM, judge or teacher (H7); same code for all stars and
  for Bloodborne; stars are the measure; he wants results first, failures in one line.
- Odds given and kept: a learned new star in the session a few percent; a life on the summit plateau 0.07; a star 0.01-0.02.

## What was found today (evidence in runs/lab, sheets in runs/lab/bouts-2026-11-09)

- **The old play loop dithers.** It re-draws the whole pad every 0.3 s, presses a camera button 1.5 times a second, and Mario
  stands still on 47 percent of course ticks; a minute ends 2,300 units from where it began after 8,900 walked. The planner adds
  nothing measurable to travel and halves the step rate (394 vs 900 steps per s).
- **Held pads reach the route (R516 misread at minute 12, corrected by R517).** Same frozen weights (O56 merged), no planner, no
  learning: holds of 1.5 s and 3.5 s each gave one life above 2,000 after landing (record before: about 1,760); the 3.5-s arm
  walked the dirt path among the rolling iron balls to 2,036 and within 2,805 of the summit (before: 3,855). Deaths fall fourfold;
  the castle gets slower; mean travel does not rise. The right hold differs by place, so the tempo must be learned.
- **Per-tick rarity pay is the wrong shape (R518, R519).** In every embedding read (trunk state, fitted place net, frame
  embedding, pooled tokens) rarity under-pays fast movement by 0.2-0.7 SD and over-pays first-person view by 0.2-0.9 SD beside
  place; the 11-09 rarity learners' weights raised first-person view and camera-right. A fitted time-contrast place net failed
  (O94). What holds: the frame's tokens pooled over the screen ('where', nothing fit) tell near from far ground at AUC 0.93 /
  0.91, and a life's smoothed peak in it ranks with the true rarity of the ground the life reached at 0.44-0.46. So rarity pays a
  life's records only.
- **The learner's signal replicates, weakly (R521, R522).** Agreement between independent groups of bodies on the credit:
  0.02-0.04 per decision in the learn arms, at or under zero in the shuffled twin.

## The mechanism (scripts/one.py: Bouts, Surprise, switch_chance; flags --bout, --write-*, --pool; 16 plumbing tests)

- A decision is a drawn pad that is held. Each hold draws its switch chance (--bout 0.09 --bout-spread 3.3: 0.3-3.7 s), shifted
  by a learned tempo logit (net.fast_h) and by the critic's recent surprise (net.fast_v; nearly inert so far).
- Pay: a life's records on 'where' rarity (--novelty-progress 1 --novelty-space where --novelty-top 100 --pay-smooth 0.99
  --write-progress 1), coins 0.1, a star 50, deaths 0. Lives are 10 game-minutes from power-on (--restart-every 10).
- Credit, three paths, each forming its own step: per held decision through the critic (--write-lam 0.8 fades once per later
  decision, not per tick); over minutes without a critic (--write-long 1800); selection among whole lives (--write-life 1: a
  life's choices credited with how much more it was paid than its peers' lives - Price's equation as a policy gradient).
- A step is written only as far as groups of bodies agree (mean pairwise agreement less its standard error, averaged 10
  minutes), steps add up (--write-step per window, --write-cap in all). Several processes learn as one through --pool.
- Not in it: planner, practice engine, frontier memory, thinker. The trunk and pi head stay frozen: the learner is the fast
  layer on top (net.fast_w, fast_w2, fast_h). Making the deep network absorb it is the next build, not done.

## Running, and exactly what to do next

- O96-bout (runs/lab/O96-bout/20261109-161027, to about 17:55): learn, learn2 (60-min window), shuf, hold (frozen), hold03
  (R517's command, new seed), hold07, tick (the learner on the old per-tick pay). Read with scripts/climb_read.py (per-window
  lives above 1,600 / 2,000 / 3,000), scripts/move_read.py, and the run logs' write.agree*, logit_rms. Record R523.
- Then O97-pool (card written): five processes as one learner (160 bodies, 20 groups) + hold + shuf, 100 minutes.
- Then a frozen read of the learned layer (H7): the learner's net.pt against the start under the same holds, --write 0,
  --bout-gate 0, a new seed; then the same on the real-time fleet (H5) before any claim.

## How to run

- Every card: --frozen 1 --plan off --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt <net.pt> --write-from <writer.pt>
  --write 1000 --write-lam 0.8 --write-cap 3.0, plus the hold, pay and credit flags above (O96-bout.md is the template).
- Seven processes fit: two per 4090, three on the PRO 5000, 60-110 ms per tick. Do not run tests beside a live run.
- A broken trace: touch <arm>/STOP if an arm started after `lab.py stop` listed the run directories.
- Reads: climb_read.py, move_read.py, where_read.py (place sense against true positions, evaluation only).

## Weights

- Start of every arm today: runs/lab/O56-three/20261108-013218/merged (net.pt, writer.pt); trunk from O15-on ckpt_u471902.
- Token statistics for 'where': runs/core/senses/token_stats.pt (from O18-dense's replay).

## Still true

- 1 of 120 stars, never learned; no rung passed. The boss on the summit (grab from behind, throw three times) is untouched.
- In the course the start policy holds the stick still on 41 percent of decisions near the post and presses Z on 23 percent:
  the post habit is what the learner has to unlearn.
