# Next session: close the holes on the climb's critical path, then one sized live run (written 10-31 ~00:45)

Read AGENTS.md, docs/STATE.md, this file, then lab/proposals/2026-10-30-six-links.md (link-4 section at its end). Verify every
number by its R id before building on it.

## The owner's words (10-31 ~00:40)

"i am after results next session. i am looking for a breakthrough where agent gets its first star. we need to fix all the wholes
before next live runs. the principle Compute should only go into a system with no known holes." Earlier the same night: "before
wasting compute try to fix 4", "i dont want to build a brittle agent that gets stuck and doesnt get more than 1 star ... it needs to
keep improving with more experience". Asked whether the principle should become a charter rule, he answered "Keep it as guidance" (10-31): it guides the plan; do not write
it into the charter or memory as his rule unless he says yes.

## Where things stand (facts with ids)

- Rung B1, Q4 open (climb past where the agent stops). Best frozen play: course 179/192, path start 12/192, real spiral climbs 0/192
  (R241, R250; scripts/frontier.py). No learned policy has taken a star or grabbed King Bob-omb.
- The frontier is the white slope below the mountain path (R250). Built and traced, not run for learning: the frontier engine
  (records pay, Terra hindsight relabel, protected frontier memory; R250, R251; card lab/cards/Q4-F1.md).
- Link 4 diagnosed and fixed offline (R252): the actor's credit had no information about which choices work; --pawr 0.2 credits
  real decisions by the progress sense's 10-tick change against a baseline head. Reviewed by two independent agents
  (runs/lab/Q4-L4-design/review/); one fatal flaw found and fixed (bootstrap telescoping).

## Known holes, in the order to close them (each: fix, offline measurement with a bar fixed first, result row)

On the climb's critical path - close all before any live run:
1. **--pawr has never trained.** Write an offline card (kind offline, no game): train from q4_c1_learn on C1's and F1-trace's
   replays for a few thousand updates with --pawr 0.2 against --pawr 0 and a shuffled-sense control; bars: held-out route choices
   move toward height-gaining actions (R252's measure, pooled), pot converges as a regression (no telescoping), castle and course
   choices barely move. Watch the hillside, where the sense falls with height.
2. **Danger is invisible until 11.7 s after a death; hits are not sensed.** The HUD reader has a health output that is ignored
   (couch/configs/sm64.yaml health: ignore). Validate it on C1's frames against telemetry health (evaluation only), and if it
   reads drops reliably, add an immediate cost per health drop. General (any game with a health bar); needed for the iron balls
   (6 of 8 route deaths) and later the boss.
3. **Imagination is wrong-signed at the frontier (R247) and cannot predict action effects beyond about 0.3 s (R252).** Decide by
   measurement: shorten its horizon, give it the sense-change reward on that horizon, or lower its weight; surgery must show its
   share and sign at frontier states.
4. **Deaths are read as negative rewards** inside --pawr (safe only with --pay records and --death-cost > 0, enforced). Carry the
   replay's dead flag through sampling instead.
5. **The critic cannot see the records payment state** (the session high), so self-imitation's baseline is biased under records.
   Feed it, or move self-imitation onto the potential credit.
6. **What the memory keeps** is chosen by Terra's absolute peak, which drifts across reviews (it kept slope lives rated like the
   path start). Measure its zones (telemetry, evaluation only) and fix the selection if it keeps the wrong lives.
7. **Q4's primary counts crevice-ledge sits as climbs** (8 of 11 so far). Propose amending it to scripts/frontier.py's real spiral
   climbs - the owner's decision.

Known, not on the climb's path, on the star's:
8. The fixed 0.75 random hold blurs timing (grab and throw) and imagination ignores it - a learned commitment length.
9. Terra sees one frame per 3.75 s - zoomed reviews of frontier moments at several frames per second.
10. The state remembers about 3 s, so places alias (link 3) - Terra's hindsight pay bypasses it for reviewed stretches only.
11. The boss's precise acts have never been learned (B0 never run).

## The run after the holes close

A 15-minute trace of the exact command, then one hour of the complete system (frontier engine + --pawr + whatever 2-6 add), learn vs
shuffled control, frozen reads on several seeds, D038 surgery at 10 minutes and the end. Primary fixed on the card before it runs:
real spiral climbs in frozen play above the frozen copy's 0/192, with path-start reach beside it.

## Odds, with their basis (judgement)

- Holes 1-7 closed with measurements next session: about 0.6 (each is an offline build-and-measure; 1 and 2 are the largest).
- Real spiral climbs in frozen play from the one-hour run, if the holes close: about 0.25 (the credit points the right way offline;
  per-batch signal is weak; the climb is out of the sense's sample until reviewed).
- First star next session: below 0.02 - it needs the climb, the summit and three timed grab-and-throws on King Bob-omb, none ever
  learned. A first star is the right goal; the next evidence toward it is the climb.

## Do not repeat (this session)

- A design looked right offline with its value head untrained; the run would have trained it into cancelling the signal. Test
  learned parts at their fixed point, not their initial state.
- A pass bar set at the measure's ceiling (realized 1-s height); size bars from the measured explained variance.
- A noisy number reported as a finding (self-imitation -0.21); report against a null before calling it a direction.
- The charter guard blocks bash text containing "torch.optim" or ".backward(" and inline Python next to scripts/lab.py: edit
  optimizer lines with the Edit tool, write helpers to the scratchpad, call lab.py in its own command.
