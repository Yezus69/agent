# Handoff for an independent review (2026-11-02, end of session 1): does "one" match the owner's vision?

The owner (11-02 15:14): "dont launch 4 hr run just yet, you context is getting full and i want independent next session to review
your work and to see if it aligns with my vision and the one plan you designed." The 4-hour run O3-run was stopped at 1.5 minutes
(D053, R355). Review first; relaunch only on the owner's word.

## The owner's vision, in his words (this session)

- "we need to build an agent that will eventually get all stars ... we do NOT want to build brittle and fragile system. Simpler
  system always wins out against complex ones ... our agent cannot just get one star, we cannot hypertune the code or rewards for
  one star, we are after a general learner and ALL stars."
- "a complete system is where all parts are working together and training and not multiple frozen weights trained in the past. The
  system needs to keep learning and improving that what long runs are ... adding frozen things inherently doesn't improve the
  system, baring Dino ... Same thing with Terra, when long runs happen its needs to be in the run ... Learning = Backprop ... We
  need a simpler more unified system that all works together to maximize useful information flow and correct learning signals."
- "we need to scale (scaling laws are real) ... Planning by search is def needed we all plan and search. simple idea but very
  powerful. wm should have long horizon that actually helps and matters given our compute ... i am okay with digit readers being
  fixed ... dont forget our system needs to LEARN."
- "trim repo down to its core ... 49,000 lines of python is excessive ... we also dont want pointless tests. we need to keep the
  brain surgery stuff."
- Memory: feedback-unified-learning-system-2026-11-02, project-one-system-2026-11-02.

## The plan and what exists

- Design: lab/proposals/2026-11-02-one.md (v1 unified, v2 scale + search + long horizon). STATE: docs/STATE.md.
- Code (Python now ~13.6k lines, from 49.3k; tag pre-core-trim-2026-11-02 holds the rest):
  - couch/agent/one.py (~560 lines): Net (conv encoder over frozen DINOv3 PCA tokens -> causal transformer, 25.6 s, ALiBi -> heads:
    choice, 2 cross-fitted values, pay, death, pain, progress, senses; Dyn 0.3-s chunk dynamics; Dec token decoder), Cache/step/
    prefill (serving = training), plan (64 own-policy candidates x 10 chunks, score = imagined pay + min-value, softmax with a 0.05
    floor, Terra buttons as proposals on half the candidates with importance weights), Ring (replay with exact returns), train_loss
    (every part in one backprop), keep/res_windows (reserve), Health/Pain senses.
  - scripts/one.py: teacher / fit / eval (offline kickstart) and the live loop (players, senses, Terra Thinker, learner process,
    memory rebuild after reloads). scripts/one_surgery.py: model surgery. couch/tests/test_one.py: 18 tests.
  - Kept old: scripts/squirrel.py + couch/agent/squirrel.py (L9's baseline reads and the teacher pass), measurement scripts.
- Data: runs/core (baselines incl. one_o1_s = the fitted 28M start; L8/L9 replays; readers; Terra notebook and bar; saves; o1/).
  Everything else in runs/ was deleted on the owner's override (D051, D052).

## Evidence (all in lab/results.jsonl)

- R349: offline on own L8/L9 replays, the 28M net beat the 122M one on every held-out gate at equal time (M undertrained: 36k vs
  52k updates); vs the 10-24 JEPA: executed-vs-shuffled AUC 0.84 vs 0.61 at 5.1 s, 0.84 vs 0.77 at 2.1 s, 0.79-0.80 vs 0.84 at 0.9 s.
- R350: the fitted 28M net walks from power-on near L9 (castle 17 policy / 20 with search vs L9 24 of 32; frontier 5 / 7 vs 8).
- R353 (surgery of 20 live minutes): every part changed; value-return correlation 0.32 -> 0.89; world-model 5.1-s AUC 0.84 -> 0.90;
  progress sense vs Terra's ratings within lives -0.01 -> 0.48.
- R354 (the exact long-run command, re-run after fixes): clean; Terra's suggested button stays a proposal (A presses 0.12-0.18);
  corr(advantage, change in log-prob of the executed pad) 0.31 (top fifth +0.46 nats, bottom fifth -0.76).
- Bugs found by these traces and fixed: R345 silent untrained teacher; R346/R347 player plumbing; R351 zoom bounds; R352 Terra's
  boost leaking into the policy through search (A 0.16 -> 0.52); the surgery's part list; the planner choosing by noise.

## Judgement calls a reviewer should challenge

1. Live size 28M, not 122M (the owner asked for scale; M lost at equal time because it was undertrained). Is a longer offline fit of
   M, or M live, the right next step?
2. The policy's update is mostly the KL to the stored played/search distribution (pull 0.37) with the outcome term at 0.08 (R354).
   Is search distillation plus a weak outcome term the right balance?
3. Planning: 3 s of imagination in 0.3-s chunks, policy-prior candidates, min of two values at the end, on half the bodies (an A/B
   with the policy alone). Is the horizon long enough; should every body plan?
4. World-model losses: frame-token reconstruction, latent consistency over 17-step unrolls, heads trained on imagined states against
   real outcomes; value/pay/death gradients reach the trunk, the policy's do not.
5. Terra: reviews lives of 20 s or more (24 per 2 min), relabels records above its carried bar, zooms, names events (1.0) and buttons;
   lives never reviewed never train the actor and critic (the world model learns from all rows).
6. Pay: Terra records/events, coins 0.1, stars 50, deaths 0.1, pain 0.0125 per health unit; restarts every 20 game-minutes.
7. Frozen: DINOv3 + its PCA projection, the digit/health readers (owner OK). Everything else learns.
8. The control arm (Terra off) costs one 4090 and half the fleet (charter: thinker on and off).

## Known gaps

- H5: the planner and cached memory are not wired to the real-time fleet; all reads are lock-step.
- H6 risks: judge prompts and button text name Mario; the scalar normalisers use SM64 constants.
- AGENTS.md's "Where things are" names deleted files (only the owner edits it).
- squirrel stays until the L9 baseline reads are re-hosted; drift over hours is untested.
- Codex meter 86 (the owner resets it); the long run needs about 20%.

## To relaunch after review

`scripts/lab.py launch O3-run` (card lab/cards/O3-run.md, trace lab/cards/O3-run.trace.md; verdict by grow_verdict.py --learn learn
--against start,control --base start inside its command). If the review changes code, re-run O2-trace first (its exact command).
