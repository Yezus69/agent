---
id: Q1-C0-example
question: Q1
kind: instrument
author: model or person who wrote this card
charter: paste the output of `scripts/lab.py charter`
hypothesis: one sentence, causal
falsifier: the result that would show the hypothesis false
primary: the gameplay rate that decides it, with its unit
effect: the change to detect, e.g. 0.08 -> 0.12 per attempt
base_rate: events per body-hour of the primary event, measured
base_rate_source: R### of a result recorded by an earlier card
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
arms:
  - name: learn
    what: the system under test
  - name: frozen
    baseline: f5_dyn
  - name: control
    what: the shuffled twin, and exactly what is shuffled
p_success: 0.5
stop: instrument failures only before the planned read; the planned read time
trace: lab/cards/Q1-C0-example.trace.md
command: |
  ~/venvs/gpu/bin/python scripts/drive.py ...
---

Kinds:
- **`instrument`** checks that a measurement or an action path works, or makes a film the owner asked for. It needs a falsifier
  and `max_hours` (at most 2). It needs no control and no prior trace: its run log is the trace that later cards on the same
  command cite. Its results never pass a rung.
- **`offline`** uses existing data and no game time. It needs a falsifier, a control and a committed trace.
- **`learning`** needs:
  - an exposure sized by a power calculation for `effect` (20 expected primary events per arm is only a floor);
  - a `base_rate_source` that is an R### recorded by an earlier card (not one of the seeded review rows);
  - a frozen arm with a baseline from `lab/baselines.json`;
  - a control arm;
  - a committed trace.

Write `command` as a block scalar (`command: |`), because YAML cuts plain values at ` #`.

The trace of a learning or offline card walks one real example step by step: observation, chosen pad, executed pad, outcome,
stored row, sampled target, update, changed choice. It cites the instrument run's log under `runs/lab/`. Write it after looking
at the data, not before.

After an owner override (`scripts/lab.py decide --override ... --who owner --quote ...`), launch with
`scripts/lab.py launch <card> --override D###`. This skips the question, sizing and arms checks. The snapshot, the committed
card and the record stay.
