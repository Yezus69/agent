---
id: Q1
rung: B0
status: superseded
opened: 2026-10-25
closes_by: superseded on 2026-10-25 by the owner (D014); the progress question replaces it once it is red-teamed
---

# Q1: can a learner here improve a precise, object-relative act from its outcomes, and is the sense or the learner the block?

**Superseded (D014).** The owner replaced Q1 with a progress question: does the agent's gameplay progress from power-on improve
with its own experience? The landing-skill plan below is kept for the record; no learning card under Q1 launches.

Q1 separates two of the review's readings (REPORT §5.1, §5.5):
- **A. The outcome sense.** A learner paid by the true outcome improves, but no sense built from the agent's own pixels carries
  that outcome.
- **C. The learner.** Given plentiful attempts and the true outcome, per-attempt success still does not rise.

**B** (the learning order, transfer) and supply at the stake cannot be read off the stake. Q2 (rung B2) reads them after a
positive here.

The outcome class, landing on top of a raised surface, was chosen by us because the stake needs it. It is an instrument of this
diagnosis. A positive licenses the mechanism (credit from a sensed outcome to the chunk that caused it), not a landing reward in
the agent. The outcome enters the learner as one class of a general set of self-sensed outcomes; the code names no object or
surface.

Prior art leans toward C:
- x1K, with telemetry-gated landing labels, got 6.1% vs 5.4% per jump, with a CI crossing 0.
- The 10-24 pilot's three try families landed at 0.10, 0.08 and 0.09 per attempt (runs/s5/pilot/RESULT.md).

## Steps (each one a card in `lab/cards/`; the order matters)

**C0. Instruments** (kind: instrument, at most 2 h each). These run while Q1 is still only proposed.
- Fix the route scorer's `before_death` (`scripts/drive.py:42`, R026).
- Freeze the evaluator's definitions before any arm runs:
  - an attempt is an airborne onset;
  - a success is a landing supported for at least 0.5 s on a step or object at least 60 u above the take-off floor;
  - slopes do not count, and neither do lifts reached without jumping;
  - check the definitions on a contact sheet of 24 random successes and 24 random failures that someone has looked at.
- Compute the base rate offline with these definitions from `runs/s5/pilot/clean` (telemetry for scoring; provisional 48 of 575
  attempts, 0.08 [0.05, 0.10] per attempt). Record it as a result row; that R### is every later card's `base_rate_source`.
- On the exact launch command, show that planned jumps on land occur at the rate C2 needs (about 40 attempts per body-hour), and
  that per-body decision latency at the planned body count is at most 100 ms (H5). This is a few body-minutes on the fleet.

**C2a. Ceiling** (kind: learning; needs the owner's yes to open question (a), the H1 diagnostic exception). The C2 learner is
paid by C0's telemetry outcome (the oracle).
- Arms: the oracle; an oracle-shuffled arm (the same outcomes, permuted across attempts); frozen `f5_dyn`.
- `f5_dyn` runs on `core` through `couch/agent/hands.py`, its thinker-off live path restored on 10-25 (D013): the distilled
  pointer's screen goals, the Dyn planner, and random chunks when idle. It is checked against the 10-23 audit before any arm runs.
- The oracle arm's weights are quarantined: never a baseline, a parent or a result artefact.
- If the oracle does not rise against both controls, and the instrument checks passed, the verdict is **C**. C1 and C2b then do
  not run.
- If the owner declines the exception, skip C2a and run C1 then C2b. A flat C2b is then UP for A versus C, not a verdict.

**C1. Sense** (kind: offline, only after C2a rises or is skipped). Can the agent tell from its own pixels that it landed on top
of a raised surface, anywhere except the stake?
- Training labels come from the agent's own senses, or from Luna or Sol labels of its own clips (not the local Qwen, R027).
- Telemetry never trains it, never selects which clips are labelled, and never sets the threshold. The threshold is fixed on the
  label source's own validation split before telemetry scores the held-out bodies once.
- Data: only stores whose controller appears in neither PROVENANCE list, split by body.
- Report precision and recall at that threshold, a shuffled-label twin, and a contact sheet of 24 random positives that someone
  has looked at. There is no pass bar.
- Budget: 10 GPU-hours and 2 working days. At the deadline, the best sensor so far becomes C2b's paying sense. A shortfall is
  UP or BR for that design, never reading A.

**C2b. Learn from own senses** (kind: learning). Arms: own (paid by C1's sensor), own-shuffled, frozen `f5_dyn`.

For both C2a and C2b:
- **Primary:** per-attempt success of frozen checkpoints on new seeds, read with the planned number of attempts.
- **Report beside it:** attempts, successes and deaths per body-hour, course entries (retention), and, in C2b, the sensor's
  precision against telemetry in each window (a falling precision means the learner is gaming its sensor). More successes per
  hour from more jumping is not a rise in per-attempt success.
- **Start from power-on** (owner, 10-25, D013). Bodies reach raised surfaces with their own controller: no delivery chain, no
  thinker goals, no placement. Getting there is part of what the learner must improve.
- **Size by power, clustered by body.** An attempt is a jump from land, scored by `scripts/landings.py` (R030). From power-on,
  frozen `f5_dyn` lands on raised surfaces 0.0015 times per jump (5 of 3,391, about 850 jumps and 1.25 landings per body-hour,
  audit23 re-scored), all after walking into the castle or BoB and none on the castle grounds. The pilot's sites gave 0.038.
  - From power-on a 3x rise needs about 9,000 jumps per arm with a body design effect of 1.7 (about 10 body-hours).
  - A 1.5x rise needs about 90,000 (about 100 body-hours).
  - A card names the effect it is sized for.
- **Thinker off.** No reading depends on it. The final frozen read includes one arm paced in real time on the real-time fleet,
  with latency (H5).
- **The card names the update and the choice it changes**, and says what differs from x1K and from the pilot's try families.
- **In the first window**, beside protocol 4: on held-out forced chunks from the same state, the learner's landing estimate ranks
  the chunk that landed above those that did not, and does so above the shuffled twin.

## Readings (each against both controls)

- C2a up and C2b up: the loop closes on a self-sensed precise act; Q2 becomes B2 (transfer to the withheld stake).
- C2a up and C2b flat: **A**. The outcome sense is the block, measured by learning; the next question is the sense, with the
  oracle arm as its yardstick.
- C2a flat: **C**. The learner or credit is the block.
- Any arm with a failed instrument: BR, not a verdict.

## Forecast (author's judgement, settled by the results)

- P(the C2a oracle rises 1.5x against both controls) = 0.35. Basis: x1K's near-oracle per-jump CI crossing 0, the pilot's equal
  families, and the 10-17 rule, offset by cf2's forced-row water ranking.
- P(C2b rises, given that C2a rose) = 0.4. On-top sensors so far reached precision 0.13-0.56.
- These were written for the pilot's sites. D013 starts C2 from power-on, where raised landings are 25 times rarer; each C2 card
  states its own forecast for the effect it is sized for.

## Budget and rules for this window

- **Time.** C0 takes about 1 day (Codex 0%). C2a takes 1-2 days, about 8 fleet-hours plus learner time and frozen reads (Codex
  0%). C1 takes 2 days (Luna or Sol labels capped at 2% of the weekly meter). C2b takes 1-2 days.
- **The stake is withheld.** It is never a goal, a label or a deliberate practice site. Data is never filtered by telemetry; the
  evaluator counts and reports training-time stake landings.
- **Nothing outside Q1 launches**, apart from instruments for it, bug fixes and what the owner asks for that does not change it.
- **New ideas** go to `lab/ideas.md` and are read at each verdict.
- **Changes of direction** need pushback, then queue or the owner's override (AGENTS.md, "Working with the owner").
- **Opening the window.** The owner opens it by saying "ratify Q1". It means that until C2a's verdict (about 3 days), new
  directions go through queue or override, and the deliverable is a classified answer (A or C) with numbers, not a star. While Q1
  is proposed, C0 runs; nobody waits for him.
