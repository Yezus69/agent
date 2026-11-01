# Handoff 2026-11-01 (second session of the day): the frontier system, what broke and what holds

Read first: this file, docs/STATE.md, results R308-R313, lab/cards/L8-run.md.

## What the owner asked (D046) and what was done

- **Stop paying the commute** - done and measured (R308): records above the agent's own typical session peak (`--pay bar`) pay the commute
  nothing; the bar is re-read on the current sense from stored states whenever weights change.
- **Terra on the frontier** - done: relabel above a percentile of recent lives' peak ratings, every reviewed life (`--relabel-bar`);
  review frames dense on each life's furthest part (`--judge-dense`); zoom live (2 per round, about 26 per hour, 0 failures); Terra's own
  finer notebook (`--judge-rubric-fine`: the gate in 8-10 milestones with each pound and the stake sinking, King Bob-omb in 14, each red
  coin its own).
- **Sign of life on short runs before long ones** - L7-trace, L7-trace2, L7-run (1 h, VN), L8-trace, L8-run (1 h, see R313).

## The three things this session found (each measured, each general)

1. **Removing the commute's pay removes the actor's re-fitting, and the agent forgets the walk** (R309, R311). The world model's state
   drifts under the actor by KL 0.2-0.7 per hour on fixed windows (scripts/drift.py). L3's system survives because self-imitation on
   commute pay keeps re-fitting the actor (its actor moves 0.24 to cancel a 0.19 state drift). Without that pay nothing re-fits; a trust
   region (KL to a slow actor) makes it worse by holding the actor while its inputs move. **Replay imitation** (`--bc`) re-fits the actor
   to its own replayed decisions with no pay and keeps the walk (R312: frozen course 47/48, 2 deaths vs the parent's 46, 8). This is the
   charter's core problem 4 ("keep what it learned") in a concrete, measured form.
2. **The progress sense cannot drive pay near the median.** It rates the dead-end hillside (2.0) too close to the plateau (2.5); a
   progress bar at the 50th percentile paid the hillside (R312). Terra separates them inside a life (plateau +7, hillside -1). So: the live
   bar stays high (75th percentile, only clearly high states) and Terra's relabel carries the in-course route (50th percentile).
3. **Exposure, not the act, limits the gate star.** In about 190 stored body-hours the agent stood on top of the Chain Chomp's stake for
   3.5 s and pressed jump-then-Z within 300 units 6 times; its press rates beside the stake equal those elsewhere. It spends 0.7 s per
   body-hour within 300 units. A pound needs many more visits to the stake, and the Chomp bites (23 wedges per body-minute there).

## The command of record and how to read it

- lab/cards/L8-run.md (front arm): `--pay bar --bar-q 75 --relabel-bar 50 --judge-dense 24 --judge-zoom 2 --judge-rubric-fine 1
  --judged-front-by peak --pain-c 1 --death-cost 0.5 --kl-actor 0 --bc 0.2` on D042's full build, from q4_pay_learn.
- Score: `scripts/l7_signs.py <run> --frozen front60_s9001 --l8 1` (five bars; frontier = within 1,000 of the post or the mountain's
  foot, slope or climb, per course life, evaluation-only telemetry). Drift: `scripts/drift.py --run <arm> --parent <ckpt>`.

## Next, in order (each gated)

1. Read R313 (L8-run). If the route held and frontier reach rose, a 3-hour run of the same arm with frozen reads every hour on seeds
   9001-9004 (the owner's go; his reset credits if the Codex meter needs them - it was about 66 of 80 at 05:00).
2. Exposure at the stake: if lives reach the post area more but no pound comes, the next lever is the act's exposure (how long lives stay
   within reach of the stake), not more pay. Candidates to think through before building: a learned hold (`--learn-keep`, R301) so
   jump-then-Z can be two fresh choices 0.3-0.5 s apart; entropy only where the agent's level beats its bar.
3. Retention beyond an hour: watch the drift (scripts/drift.py) on every long run; replay imitation should keep the total change below the
   state-only change, as in L3's system.

## Do not repeat

- A trust region on the actor does not stop behaviour drift when the world model's state drifts (R311); measure with drift.py.
- Watchdog meters must count only rows where their term acts (L7-run's plain arm was stopped on warm-up rows).
- `pgrep -f` in a wait loop matches its own command line; wait on files instead.
- Bars with a plain arm need the plain arm to survive the run; a one-arm card should judge its own trend and frozen reads.
