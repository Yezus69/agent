---
id: Q3-goal-objective-check
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Explicit own evidence of a newly completed objective reaches persistent goal credit even when general progress is unknown, without rewarding fade arrival, death resets or unchanged clips.
falsifier: An eligible event is discarded, paid twice or lost on continuation; an unchanged clip, contradictory grade, arrival alone or death/reset supplies a positive target; postboundary images replace the exact preboundary clip.
primary: Independent actual Body lifecycle and retained Selector tests, plus existing goal and provider regressions. Synthetic event fixtures prove wiring only, not visual event accuracy or gameplay improvement.
base_rate_source: R137
p_success: 0.8
codex_budget_pct: 0
max_hours: 0.25
stop: Tests finish or fail. Launch only after the active frozen real-time read ends.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ~/venvs/gpu/bin/python -m pytest -q tests/test_goal_objective_review.py tests/test_goal_control_review.py tests/test_goal_local_review.py tests/test_motion_control.py
---

The prior code recorded objective_event but mapped only progress into value; it also excluded every faded attempt. No objective event was observed, so this defect did not explain R137's null supply. The repair permits an evidence-bearing new-event claim with forward/unknown progress and a changed exact clip. Contradictory unchanged/backward claims remain unconfirmed. A resolved nondeath fade may offer only its already retained preboundary images; its arrival/progress alone never pays. Death, reset and unresolved fades remain censored. Previously credited events remain in replay after later deaths. Repeated grades for one attempt cannot duplicate credit. This is attempt deduplication, not a guarantee that the visual model recognizes event identity across distinct attempts. A pending objective target permits the background update to consume a partial batch; the first achievement need not wait for fifteen more readable outcomes. Ordinary rows keep the existing batching, and frozen selectors never update.

The model's assertion remains a fallible own sense, not evaluator truth. No event is named by game or object in the learner; no evaluator telemetry, HUD threshold, route or new human label is introduced. Old rows and sufficient statistics remain unchanged; future rows record the new reward rule. The first actual objective and its visual precision remain unproved.
