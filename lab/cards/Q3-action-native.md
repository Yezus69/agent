---
id: Q3-action-native
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The strict native bridge emits the input-only history from the actual application boundary before RGB publication, and all executed pads and durations survive held input, queued commands and a stalled image reader.
falsifier: A submitted sequence is lost or its recorded raw pad differs, history and RGB frame/capture disagree, a mixed interval is collapsed, any contiguous duration sum fails, or artificial image backlog loses action records.
primary: Exact native sequences and pads matched to submissions; complete interval duration sums; old-pad tails, mixes and gaps across a0.6s image-reader stall.
base_rate: R094 CPU path65passes1skip; native execution not yet tested.
base_rate_source: R094
effect: Validate one native bridge after visual validation and before another learner fleet; no gameplay competence or H5 claim.
max_hours: 0.05
codex_budget_pct: 0
p_success: 0.9
stop: Sixty probe observations plus drained queued commands, first failure or3minutes. One native process, no placement/restore, no model or learner; no telemetry read.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m scripts.action_history_native --out ../native > ../native.log 2>&1
---

Run only after the fresh visual reference instrument passes. The process starts naturally, preserves its ordinary save and records input probes only. Probe pads are generic seeded stick/button variations, not a game solution or demonstration. The artificial backlog tests transport loss without pausing the simulation. Every native record remains in its UUID file. The final ongoing pad has a censored tail, not an invented termination duration. A learning fleet still requires a duration-aware trace, sensor admission, exposure/power and frozen/control comparisons.
