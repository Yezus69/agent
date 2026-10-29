---
id: Q3-experience-continuous
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Continuous goal-conditioned hands and causal windows that include the preceding same-goal actions supply reliable prerequisite feedback and teach ordered actions before a star.
falsifier: Fewer than six unique causally valid positives across two bodies in five game-minutes, fewer than80percent visually correct inspected positives, any admitted outcome whose initiating automatic interaction predates its credit window, a positive identical control, incorrect action/clock/frame continuity, directed control below80percent after firstgoal, or a positive row absent from its claimed update batches or subsequent deployed motor.
primary: Unique visible prerequisite completions per all completed windows and per body-minute, labeled coverage and causal precision, continuous goal-control coverage, exact successful-prefix-to-motor-to-pad trace. Core-loop instrument only.
base_rate_source: R186
base_rate: 0.1
effect: At least six clean successes in20body-minutes from at least two bodies instead of R186 two; directed control at least80percent instead of19percent. No learning-speed or star claim from this supply gate.
exposure_body_hours_per_arm: 0.333333
p_success: 0.3
codex_budget_pct: 3
max_hours: 0.25
stop: Exactly3000ticks per body at10Hz then bounded pending grading/save; earlier only runtime/instrument failure, constraint breach or absolute Codex meter8 (last observed5). Max2pending grades per body; archive excess windows without grading or learning. No failed-supply extension.
arms:
  - name: learn
    what: Continue R18635own rows and280updates with its shared motor/outcome, optimizers, embeddings and notebook. Quarantine R187 causal-contaminated state. After first assigned goal, reactive weights continue it between asynchronous thinker plans in3s windows. Thinker experiments remain available only for new plans.
  - name: control
    what: Continue R186 outcome-shuffled twin on exactly the same batches, input sequences and update count. Each batch contains the newly admitted row; shuffle supplies independent empirical outcome targets.
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 base/model and appended immutable birth comparator preserved. Frozen programs-off comparison remains gated on feedback supply.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  E=/home/yezus/agent/runs/lab/Q3-experience-loop/20261028-215237/learn/experience.pt
  ~/venvs/gpu/bin/python scripts/experience.py --run ../learn --ckpt "$P" --experience "$E" --device cuda:0 --learn-device cuda:1 --search-device cuda:2 --gpus 2 --envs 4 --minutes 5 --seed 651031 --cap 8 --programs 1 --trial-ticks 30 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/ladder.py ../learn --out ../gameplay.json > ../gameplay.log
  ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../learn --out ../gameplay.jpg
---

R187 is BR: two of five accepted outcomes had door-opening initiations before the credited sequence. The other three were
visually correct, but even raw5/58 failed the supply gate. The system controlled a committed goal for only18.9percent of play;
median plan age6.4s exceeded the2–5s control interval. Its own successful outcomes could be undone by base play between trials.
Uniform replay also did not guarantee a trace's named new row actually entered any of its eight updates.

This is one integrated revision of the core attempt/sense/credit/change loop. It keeps the same learned model, shared motor
and outcome architecture. New thinker plans replace goals at window boundaries; fast weights retain the current goal during
judging and planning. Same-goal contiguous windows prepend up to20actual steps from the preceding window. Every original
observation, executed pad and deployed clock is retained. Resets, deaths and changed conditions prevent the prepend.
The precommitted goal's initial visual reference stays fixed across same-condition windows, preventing a continuing relative
change from being recounted against a moving reference. Agreed false-to-true onset brackets deduplicate overlapping windows.
Earlier context images and an explicit began-before-credit answer censor already-triggered automatic effects; unknown censors.
These remain the agent's own visual judgments, with an independent human-readable contact-sheet audit as evaluation only.

The newly admitted row is included in every one of its eight updates, and exact minibatch IDs are saved. Successful-prefix
imitation uses each action's original clock, including a carried prefix. No post-success action becomes a positive motor label.
Full actually executed sequences train Q. The learned world model still proposes futures on new thinker goals; continuity
windows sample the current reactive controller directly and are explicitly marked as having no imagined proposal/search.
The measured imagined-versus-executed mismatch remains a limitation, not a claimed model-based planning success.

Four bodies can issue more windows than graders can service. Pending grades are capped at two per body; ungraded windows
remain in attempts/archive and in the primary denominator. Planning memory is a compact rendering of exact own outcomes;
full evidence remains on disk.18model-call workers and10backgroundworkers avoid forcing a slow call into the10Hz body loop.
The first four new windows retain identical-image controls. All old weights/data remain; no R187 label is manually corrected.

Prior: R073 broad grades were copied onto unrelated chunks; this credits exact same-goal action sequences with timing retained.
R137 local completions did not update the hands; R186 proves that path now executes but supply fails. Earlier M1 learned
termination collapsed(4terminations/7.2h); this card does not claim learned termination or reliable skill chaining. Fast
attainment/termination remains a limitation to be tested through actual programs-off play, not replaced with a hand skill.
No Q3 or charter change, external gameplay, savestate, placement or telemetry-based reward/selection is introduced.
