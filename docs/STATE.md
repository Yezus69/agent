# State (branch `core`, 2026-10-27, after motor-credit repair instrument)

Read `AGENTS.md`, then `lab/QUESTION.md`. History: `runs/review_2026-10-25/{REPORT,CATALOGUE}.md` and the lab ledgers.

## Current status

- All registered runs and evaluation queue PID 2093513 are stopped. No restart or new run is queued.
- Latest owner request: fix executed-action credit, including interruptions, and test visual consequences before another fleet.
  Completed instruments only; checkpoints, replay, saves, notebook, logs and films retained. No gameplay restart queued.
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

- **R087 SP instrument:** actual first 10 selected pads matched in all 344 held randomized examples, none all 20 scored pads.
  Median grade delay 5.8s; state-only loss 0.5164 versus with-action 0.5206. Fixed tied AUC: Q 0.4815 versus shuffled 0.5293.
- **R088 BR:** exact t/t+4/t+10 target/body triplets fail: 0/12 clearly correct, 6 wrong, 3 absent, 3 uncertain; even 3/12
  optimistic is below 10/12. All 12 motion-stress triplets invalid. Source `runs/lab/Q3-motor-sense/20261027-095148/sensors`.
- **R091 SP instrument:** `runs/lab/Q3-motor-credit/20261027-101036/{tests.xml,review.json}`; 52 tests, 20.38s, exit 0.
  Synthetic useful choices 50% frozen ->100% learned; shuffled 50%, 256 updates each. No real-label update or gameplay gain.
- Opt-in `--motor-credit 1` adds `couch.agent.credit`: actual 1/2/3/9-pad windows, target-relative visual prediction feeding
  choice costs, interrupted sequences preserved, abandoned suffixes excluded. New mode retains but bypasses old C/Q/R/D
  updates/gates/choice. Existing trained weights, optimizers, replay and words remain identical; new state resumes exactly.
- Body now consumes latest acknowledged pads. Unknown durations, reset/lost targets and unvalidated senses censor rows.
  RT also requires `action_intervals_complete()` attestation; current RtFleet cannot supply full interval history, so RT
  motor rows are censored. Latest acknowledged pad alone cannot identify all inputs during that interval (R090 BR).
- Sensor validation and motor control remain OFF; current invalid visual rows cannot enter motor replay or train the head.
  Synthetic fixture checkpoints are not gameplay parents. No new game, real-data optimizer, thinker call or timing run.
- R089 BR fixed a direct replan no-grad entry; R090 BR exposed the RT-duration assumption despite 51 passing tests.
  Final R091 includes their regressions. GPU continuation and concurrent H5 latency of the new mode remain unmeasured.
- Visible-target calibration does not establish correctness after targets leave view. A second game remains untested.
- Queue state is now `stopped_by_owner` in the training run's `evaluation_queue.json`; its history and versions are retained.
- Source changes are committed on core; owner pushes. Existing untracked extern/sm64-port content was untouched.
- Read `lab/ideas.md` at verdicts and run `lab.py prior` before proposing work. No next gameplay experiment is queued.
