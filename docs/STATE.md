# State (branch `core`, 2026-10-27, after motor-credit diagnosis)

Read `AGENTS.md`, then `lab/QUESTION.md`. History: `runs/review_2026-10-25/{REPORT,CATALOGUE}.md` and the lab ledgers.

## Current status

- All registered runs and evaluation queue PID 2093513 are stopped. No restart or new run is queued.
- Owner: "its 8:27 am, we dont want to waste tokens and compute, check on the run and kill it and report the numbers".
  We stopped the live frozen read immediately and retained checkpoints, replay, saves, notebook, logs and films.
- Q3 remains proposed, not ratified; D025/D026 authorized the completed experimenting-body/pointer work.
  Charter unchanged. No learned policy has a recorded star; no B1 or transfer claim.
- Total observed shared meter: 25 ->38 training ->42 evaluation, 17 points of the approved 28-point ceiling.

## Latest gameplay evidence

- **R085 PP:** Q3-point-learn completed 150 minutes x8 bodies per arm (about20 body-hours each), seed36001.
  Source `runs/lab/Q3-point-learn/20261027-043820`, frozen commit `a7dfcffb19a0`; both final checkpoints retained.
  Training diagnostics: water exits97.67 versus57.19 per water body-hour; target yes31.1% versus12.3% of graded steps.
  Final pointer held-out hit59.27%, label-shuffled10.57%, phrase-shuffled26.93%; learner1234 pointer updates.
- **R086 UP:** frozen real-time read stopped by owner. Source `runs/lab/Q3-point-read/20261027-070851`.
  Parent and75-minute checkpoint each completed40 minutes x8; final and shuffled each retain39 minutes x8 of telemetry.
  Final arms lack `meta.json` and have an unscored tail. Thinker-off pair never started. Evaluation exposure21.067 body-hours.
- Frozen water exits per water body-hour: parent194/2.7292=71.08; middle240/2.0864=115.03;
  final300/2.4225=123.84; shuffled119/3.9177=30.37. Counts use complete saved telemetry.
- Frozen target yes/graded: parent104/686=15.2%; middle172/536=32.1%; final254/641=39.6%; shuffled51/474=10.8%.
  Grading coverage80.7%,66.3%,75.9%,62.2%. Confirmed yes/all target steps12.2%,21.3%,30.1%,6.7%.
- Final-minus-parent exit-rate95% body-bootstrap interval +34.39..+70.53/hour; final-minus-shuffled +76.28..+110.16.
  Middle-to-final +8.81/hour, interval -9.82..+29.12: increasing point estimates do not establish continuing improvement.
- Castle-room retention: parent17/140 visits, middle15/71, final12/50, shuffled0/55; intervals are wide, retention unresolved.
  Parent/middle ran in an earlier wall-time block than final/shuffled. All use new seed39001 and the same R066 notebook.
- All frozen arms kept weights/memory frozen. Command-action gate w=0 throughout; pointer pw=0 parent,1 other arms.
  The result supports pointer-assisted navigation only. It does not establish autonomous motor learning or another game.
- Worst steady per-minute capture-to-pad p9930.04ms, fleet55.12ms; no steady held-boundary increments. Zero recorded stars.
  Reviewer independently matched counts/exposure and confirmed all registered processes gone. No observed H5 breach.
- Root inspected six graded sequences and six pointer pairs in `stopped_sheets_learn`: real exits to dry ground, ongoing
  failures, and confidently misplaced absent targets. See `stopped_comparison{,_contrasts}.json` for body counts and intervals.

## Preserved state and engineering repairs

- Active learner is `couch.agent.body`; legacy `two` still refuses training continuation.
- R076/R077 continuation preserves weights, optimizer, replay, words, RNG and gates in `learner.pt` and `body/final.pt`.
  Resume requires original run, compatible source/configuration/devices, notebook, ordinary game saves and budget cap.
  `body/ckpt_*.pt` are frozen-only. Replay capacity remains finite. No emulator restore is allowed.
- R081 SP instrument: consequence outcomes at t+10/t+20 use only exe[:9]/exe[:19]; frames precede that tick's pad send.
  35 targeted checks passed, including old-boundary mutations, live-loop ordering and continuation. R080's broad CPU run
  timed out after58 passing tests in unchanged pointer tests; it remains incomplete. This is not causal-control evidence.
- R079 SP instrument: frozen Body cannot update shared Skills from grades or sensed arrivals/deaths; nine checks passed.
- R083/R084 scorers: six final checks passed, including body-clustered counts, absent/empty arm rejection and completed
  metadata exposure. Films can read open-episode snapshots; `pointsheet.py --until T` bounds sampled exposure.
- Repairs are later than the training snapshot. The old consequence shortcut remains a limitation of its learned heads;
  those heads never controlled play. Frozen read used the repaired read-only behavior for every arm.
- Baselines `q3_parent` (legacy Sol/two) and `q3_body_parent` (unchanged R066 Terra/body) are both retained permanently.
  Parent is `runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt`; all baselines remain in `lab/baselines.json`.

## Remaining limits and record

- **R087 SP instrument:** CPU-only retained-checkpoint audit, 4 falsifier tests and independent integration passed;
  `runs/lab/Q3-motor-audit/20261027-092327/{audit,review}.json`. No game, updates or thinker calls; nothing running.
- All 344 held randomized labelled decisions executed first 10 selected pads, none all 20 scored pads. Permuting only the
  unexecuted second half changed the model's preferred candidate 268/344; model-input sensitivity, not a gameplay effect.
- 33,196 labels came from 2,916 step verdicts (median 12 decisions/verdict, 5.8s to outcome); 80.27% were >2.2s earlier.
- C/R prediction gradients cannot reach Q's choice parameters; Dyn stays frozen. State-only held loss 0.5164 versus
  with-action 0.5206 and within-state candidate-permuted 0.5183: no useful action contribution established, only 2 held bodies.
- Fixed land.auc tied ranks: identical scores formerly yielded AUC 0 or 1 by row order. Corrected Q rank AUC 0.4815 versus
  shuffled 0.5293 still fails. Historical ledger numbers retained. Prefix/credit repairs require a measured action/outcome
  definition; merely truncating every plan to 10 is insufficient because pointer steering replans at 3 ticks.
- Internal pad history records submitted pads; real-time acknowledgments can differ. Lock-step training avoids late holds.
- Reactive actions can correlate with earlier outcomes; prediction is not causal action credit. No useful Q/R/D motor
  choice established (final learn Q ranking AUC0.483 vs shuffled0.530, w=0 after2513 body updates).
- Visible-target calibration does not establish correctness after targets leave view. A second game remains untested.
- Queue state is now `stopped_by_owner` in the training run's `evaluation_queue.json`; its history and versions are retained.
- Source changes are committed on core; owner pushes. Existing untracked extern/sm64-port content was untouched.
- Read `lab/ideas.md` at verdicts and run `lab.py prior` before proposing work. No next gameplay experiment is queued.
