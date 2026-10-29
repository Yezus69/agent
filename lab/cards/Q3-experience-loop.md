---
id: Q3-experience-loop
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Precommitting a visible prerequisite and judging its exact short attempt supplies useful feedback before any star, and that feedback can teach ordered actions in one shared goal-conditioned controller while the thinker retains what the attempts enable next.
falsifier: Fewer than six admitted positive attempts across at least two bodies in five game-minutes, fewer than80percent visually correct conditions among inspected admitted positives, a positive identical-frame control, action/observation misalignment, any loss of actual sequence order, no goal-conditioned motor update after a positive, disconnected executed reactive inference, or frozen parent mutation. Neither a completed arbitrary movement nor a falling loss establishes progress toward a star.
primary: Correct local-condition completions per complete attempt and per body-minute, with unknown/interrupted/already-satisfied counts; actual whole-sequence outcome learning and successful-prefix motor credit; a trace into subsequent actual goal-conditioned pads. This is a core-loop instrument, not a rung or learning-speed claim.
base_rate_source: R137
base_rate: 0.28095
effect: Earlier own play contained59 reported completions in210 graded attempts, but zero positive ultimate-progress grades and no completion-to-motor updates. Require at least six admitted visible prerequisite completions from two bodies and one complete observation-to-feedback-to-shared-weight-to-deployed-pad trace. These stricter local conditions may expose a lower supply; report it without extending the run.
exposure_body_hours_per_arm: 0.333333
p_success: 0.3
codex_budget_pct: 2
max_hours: 0.2
stop: Exactly3000 ticks per body, five game-minutes paced at10Hz, followed only by bounded pending grading and checkpoint saving. Earlier only for runtime/instrument failure, a constraint breach or absolute Codex meter5 (meter3 before launch). No extension from losses or broad completion claims. A failed feedback-supply gate ends this candidate without longer training.
arms:
  - name: learn
    what: R177 continuing visual world model and base controller retained exactly; append one shared goal-conditioned residual motor and full-sequence outcome network. Four bodies choose among two thinker experiments and four imagined reactive-policy futures. Every admitted attempt supplies one outcome; only actions before first visible success supply motor imitation. Eight replay updates per admitted attempt.
  - name: control
    what: A matched internal twin starts from identical appended weights and receives the same experience, update count and goal/action inputs, with outcome labels sampled independently from accumulated attempts. It does not supply training play; its frozen programs-off behavior is the planned later comparison.
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 remains immutable and continues real-time base navigation between async thinker calls. The appended network's immutable birth state is preserved for the planned programs-off comparison. No baseline or prior learned state is deleted.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  ~/venvs/gpu/bin/python scripts/experience.py --run ../learn --ckpt "$P" --device cuda:0 --learn-device cuda:1 --search-device cuda:2 --gpus 2 --envs 4 --minutes 5 --seed 651029 --cap 5 --programs 1 --trial-ticks 30 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/ladder.py ../learn --out ../gameplay.json > ../gameplay.log
  ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../learn --out ../gameplay.jpg
---

This addresses the owner's explicit instruction to build the feedback-before-star and action-sequence loop end to end.
No unrelated continuation, OCR or novelty experiment is included. Proposed Q3 and the charter are unchanged.

The thinker sees only the brief, recent pixels and its own attempt history. It commits skill, an observable state condition,
why it is a useful prerequisite, the next proposed prerequisite, and two bounded controller experiments. These are hypotheses,
not developer-written game solutions. The engine compiles generic pad durations only. The existing seven-button controller
surface is explicit; no silently dropped thinker button is permitted. There is no teleportation, restore, route, or telemetry
label. Evaluator telemetry is written separately and scored only after play.

The intended source of feedback is a visibly achieved local condition, even when ultimate-objective progress is unknown.
Each isolated attempt is graded in forward and reversed image order, without its pads, arm or predicted scores. Framewise
condition observations must agree under reversal; success requires initially false and two successive true observations.
The first observed true frame ends motor credit. Unknown, already-satisfied and interrupted conditions give no label. First
four attempts also receive identical-frame controls. An80tick grace allows delayed own-sensed deaths to censor only attempts
overlapping the original event interval; later unrelated failure cannot erase an earlier success.

One whole actually executed sequence trains one outcome, rather than spreading one grade across unrelated decisions. Actual
pre-success observations and ordered pad press/releases train one shared goal-conditioned motor network. Negative trials teach
the outcome model and update the thinker's own memory; unknown ultimate progress does not suppress local competence learning.
The next-enabled observation remains separate and is returned to the thinker along with the evidence, so it can revise the
proposed prerequisite chain. No local completion is silently converted into an ultimate game reward.

The learned world model searches four policy futures. Their fixed random draws are retained; during a learned trial the motor
recomputes each pad from the newest real observation at10Hz with those draws. Search is a forecast, and only the actual sequence
is a training target. The thinker and learner run in background workers; the base controller keeps playing during calls.
Every selected controller state, its hash, noise, proposed and actual pads, features and exact frames are retained. Checkpoints
include motor/outcome weights, optimizers, own experience, shuffle state, word embeddings, birth comparator and notebook history.

Prior distinctions: R073 copied2–15s grades onto1s chunks; here one complete actual sequence gets one condition outcome.
R137–R153 updated only the high-level selector, discarding motor credit for59 completed subgoals; here those local outcomes
reach shared motor weights. Prior GCSL on undirected behavior failed repeatedly; this uses precommitted directed experiments,
and imitation is restricted to observed successful prefixes. This difference is a hypothesis, not proof of generalization.

Independent real-data plumbing: runs/reviewer_20261029/experience/. Includes exact frame/pad alignment, full-sequence Q versus
first-success motor prefix, no blocking learner lock in admission, surfaced worker exceptions, and reactive inference under
fixed noise. No synthetic learning task is used. Look at admitted positive clips before interpreting any rate.

If supply and wiring pass, a separate frozen card compares birth, learned and shuffled controllers on new bodies with thinker
programs disabled, a fixed30tick trial horizon independent of any thinker program, and identical notebook snapshots. It also
reports final programs-on play. Only that comparison can speak to learned execution. This paced lock-step instrument is not
an H5 result, a learned skill, a first-star result, or a demonstration of general-game transfer.
