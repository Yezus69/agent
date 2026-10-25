---
id: Q1-C2a-trace
question: Q1
kind: instrument
diagnostic: oracle
author: claude-opus-5-5 (session b16d96a9, C2a setup under D013)
charter: e33685e62074
hypothesis: On C2a's training command (lock-step, 16 bodies per arm, the oracle and the oracle-shuffled arms side by side) the landing learner gets online outcomes identical to the offline evaluator's, stores them as labelled states, updates, and changes some of the planner's choices, fast enough to train on tens of body-hours per wall-hour.
falsifier: Any of these. A traceback in either arm. The oracle arm's online successes (plans.jsonl kind outcome) differ from scripts/landings.py on the same telemetry, apart from attempts in the last 15 s of the run. Zero updates in either arm. Zero stored positives in the oracle arm while the offline evaluator counts 3 or more raised landings in its training bodies. Below 16 game body-hours per wall-hour per arm (slower than real time).
primary: online versus offline outcome agreement; stored positives, updates, held-out positives and changed choices per arm; game body-hours per wall-hour; jumps and raised landings per body-hour
effect: none (an instrument)
base_rate: R032, restored f5_dyn from power-on, 1.5 raised landings per body-hour (0.0017 per jump)
base_rate_source: R032
exposure_body_hours_per_arm: 0
max_hours: 1
codex_budget_pct: 0
arms:
  - name: oracle
    what: couch.agent.land from runs/hands/f5/dyn.pt with a fresh landing head, --oracle on (telemetry raised landings, quarantined), lock-step unpaced, 16 bodies, eps 0.05, 30 min, seed 4101, hands and trainer on cuda:0
  - name: shuffled
    what: the same with --oracle shuffled (the arm's own outcomes drawn at random across its attempts), seed 4102, cuda:1
p_success: 0.75
stop: runs to completion (30 min plus boot and scoring); stop only for a crash or a constraint breach
trace: the run logs under runs/lab/Q1-C2a-trace/
command: |
  set -e
  L="--learner /home/yezus/agent/runs/hands/f5/dyn.pt --learner-module couch.agent.land --frozen 0 --resume 0 --point 0 --judge none --film 4 --gpus 2 --hz 0 --eps 0.05 --envs 16 --minutes 30"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../oracle $L --oracle on --device cuda:0 --learner-dev cuda:0 --seed 4101 > ../oracle.log 2>&1 &
  P1=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../shuffled $L --oracle shuffled --device cuda:1 --learner-dev cuda:1 --seed 4102 > ../shuffled.log 2>&1 &
  P2=$!
  wait $P1
  wait $P2
  for A in oracle shuffled; do ~/venvs/gpu/bin/python scripts/landings.py ../$A --sheet 12 --seed 4; done
---

## The learner (couch/agent/land.py, f1ddead + bcb103c)

- **The choice it changes:** which of the Dyn planner's 256 candidate chunks the restored `f5_dyn` executes. Each
  candidate is rolled through Dyn's GRU from the current state. A small head reads the imagined trajectory (start, maximum
  and end hidden states), and the planner's cost drops by 200 px times its predicted probability of a raised landing.
- **Starting point:** the head starts flat (a constant 0.0025), so the parent's choices are unchanged until it learns.
- **The update:** every state is labelled 10 s later. The label is 1 if a raised landing took off within the 2-s chunk
  window that followed it. The features are Dyn's trajectory for the pads actually sent.
  - States whose window crosses a reset are dropped.
  - Every fourth body is held out for the ranking check.
  - Negatives are kept at 5% with importance weights, so the estimate stays calibrated.
  - A background thread trains a copy and syncs it every 50 steps.
- **The outcome** is `scripts/landings.Stream`, the frozen evaluator run online (H1 diagnostic exception, D004/D007, this
  card is `diagnostic: oracle`). The shuffled arm draws its outcomes at random from its own past attempts, which keeps the
  rate and breaks the link to the chunk. Both arms' weights are quarantined.

## What this run must show (protocol 4 and the trace C2a needs)

- **The learner updates.**
- **Its gradient depends on the action:** the features are the executed chunk's imagined trajectory.
- **The decisive action can fire:** jumps from land.
- **The outcome sense reads true:** online successes equal the offline evaluator's, and the evaluator's sheet is looked at.
- **No telemetry in the loop** beyond the declared oracle labels.
- **Speed:** lock-step speed sets C2a's training budget.

The log provides one real positive end to end for the learning card's trace: state, sent pads, outcome, stored row,
update and changed choice.

## What differs from x1K and the pilot's try families

- **The outcome:** x1K scored chunks with a model trained on telemetry-gated labels and learned offline; it got 6.1% versus
  5.4% per jump, with a CI crossing 0. Here the true outcome arrives online, for the arm's own executed chunks, from power-on.
- **Start and site:** the pilot's families were hand-picked chunk programs started near a thinker-chosen stake waypoint.
  Here every planner choice everywhere is in play, and no site is chosen (D013).
