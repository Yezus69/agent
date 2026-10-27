# State (branch `core`, 2026-10-27)

Read `AGENTS.md`, then `lab/QUESTION.md`. History: `runs/review_2026-10-25/{REPORT,CATALOGUE}.md` and the lab ledgers.
The biological-learning synthesis and reuse audit are in `docs/BIOLOGICAL_LEARNING.md`; research alone claims no gameplay gain.

## Where the project stands

- No learned policy has taken a star. Own-experience learning worked for frequent, self-sensed events (R001-R010).
  Precise acts at the Chain Chomp post came from authored code (R012, R013).
- Charter ratified 10-25 (D011). Q2 closed (R049 UP, R052 VN). Q3 remains proposed, not ratified: thinker on with a
  nonblocking 10 Hz controller. D025/D026 explicitly authorize the experimenting body and online steering-pointer trials.
- D026's **Q3-point-learn is running** from frozen commit `a7dfcffb19a0`, launched 2026-10-27 04:38 Chicago:
  `runs/lab/Q3-point-learn/20261027-043820`. Eight learning vs eight shuffled bodies, 150 minutes, absolute meter cap 45
  (25 at launch +20). Planned finish about 07:10 Chicago; stop only for a broken instrument, breach or spend.
- Its 30-minute instrument window passed (`first_window.json`): observation hashes 532/532 and 814/814; recorded pads
  match sent pads in 15,403 and 15,417 sequences. Eight planned-chunk interruptions per arm all cross the t17999 restart.
  Per-minute frame-to-pad p99 <=29.6/31.94 ms; 471/556 body updates and 236/359 pointer updates; meter 28.
- First-hour training diagnostics (`curves_60.json`), NOT a gameplay verdict: water exits 427/4.484 water body-h
  versus 277/4.328 (about 95.2 versus 64.0/hour); target grades yes 180/619 versus 157/1154. Missing grades differ sharply
  between arms (at minute 51, 58% versus 87% of target steps graded). Inspected film includes confidently misplaced absent targets.
- `Q3-point-read` is QUEUED behind training: parent, 75-minute learn, final learn and final twin, 8x40 minutes each,
  real-time/new seeds/common immutable R066 notebook; then parent/final thinker-off 8x20 minutes each. Off policies share
  parent Dyn/reflex by construction, so that pair checks retention/identity, not autonomous learned control.
- Owner approved "Allow up to 8 extra evaluation points" in this Codex chat. Evaluation cap 53; training stays at 45.
  Read card has the exact quote and scope. Expected read completion about 08:50 Chicago, then film inspection and verdict.
- Queue PID 2093513: the training run's `continue_eval.py`; live state `evaluation_queue.json`, history/log beside it.
  It waits for this exact training run, checks source against `69bafdd`, then uses `lab.py launch Q3-point-read`.
  Training stop: p99>=50 ms, crash or its 3-hour deadline. Read stop from minute 2: capture/fleet p99>=100 ms, held
  boundaries>1% per minute, missing counters, traceback, or 2-hour deadline. Eight guard fixtures passed. It rescans final
  logs and requires all six completed outputs plus full telemetry. Final status is pending film review/verdict, never auto-SP.
- Frozen reads remain limited diagnostics: low power and parent/middle versus final timing confounded with thinker service.
  `q3_body_parent` registers unchanged R066; older baselines remain. No B1 claim from this read.

## Active body and recent repairs

- `couch.agent.body` is the active controller; legacy `couch.agent.two` still refuses training continuation.
- **Lifetime continuation (R076, independently rerun R077):** full `learner.pt` and `body/final.pt` preserve weights,
  Adam, replay, words, RNG and gates. `body/ckpt_*.pt` are frozen-only. Resume in the original run with matching devices,
  configuration, notebook, current ordinary game saves and cap via a launch card and `--resume 1`. No emulator restore.
  Live ten-minute checkpoints in the current run contain replay and optimizer state. Replay capacity remains finite.
- **Future-pad repair (R081 SP instrument):** consequence outputs at t+10/t+20 use only exe[:9]/exe[:19], since exe starts
  at t+1 and the outcome frame precedes that tick's send. Update, held-out loss and ranking share this path; parameter shapes
  are unchanged. 35 targeted tests passed, including legacy and one-tick mutations, live-loop ordering and continuation.
  R078 was a test-capture failure; R080 timed out after 58 passing tests, in unchanged pointer tests. No gameplay gain claimed.
- **Frozen memory repair (R079 SP instrument):** read-only Body no longer updates shared Skills from grades or own events.
  Nine checks passed, including another body's unchanged prompt and mutable-training controls. All frozen reads need this fix.
- These repairs are later commits than the running learning snapshot. Its consequence scores remain diagnostic; do not claim
  they demonstrate causal motor learning. The repairs have not been silently inserted into its run.
- Films support saved open episodes and `pointsheet.py --until T`. R083/R084 scorer checks pass (6 tests on final run):
  requested arms, exact body exposure, clustered intervals, missing grades, missing/empty data rejection, final metadata ticks.

## Prior Q3 evidence and reused components

- C0-a (R062 PP), Sol: door 15/16, castle 11/16, BoB 1/16; follow rate 25/801 (3.1%), 57% of tries lost the target.
  H5 p99 <=52.8 ms; 0.375 points/body-hour. R063: carried target correct on 3/24 tiles; six door wipes misread at zero lives.
- The old painting-room circle was wrong. Evaluation now uses level 6, x < -3300; R045 room counts used the flawed zone.
- D023 selected Terra after R064 (2.6x faster than Sol); D024 requested a command link; D025 authorized the experimenting body.
  R068-R070 were broken launches; R073 UP had no verdict gate in 18 body-hours/arm. D026 added the learned steering pointer.
- R066 is Terra's own time-zero notebook from the D008 brief, with course/star names reported. R074 traced the pointer loop;
  R072's earlier single-point grounder did not use words. Current prompts request 2-3 distinct named things per answer.
- `two`'s `q3_parent` baseline is Sol; `body`'s `q3_body_parent` is R066/Terra. Both retain frozen f5 Dyn/foot/flow and the
  clean f5_sol reflex (R043). Programs off in these trials; no thinker-authored controller supplies the measured behavior.
- Fleet adapters: SM64 lock-step and real-time protocol v5; ViZDoom exists but has not trained. Frozen DINOv3 PCA-64 tokens.
  Admitted senses: R041 lives, coins, Dyn foot and fade/death rules (R044/R046). No hit head or telemetry-derived reward.
- Evaluation only: `ladder.py`, `q3read.py`, `bodyread.py`, `landings.py`; gameplay telemetry never enters learning or gates.

## Remaining limits

- Body's internal pad history records submitted pads; real-time acknowledgments can differ. Lock-step training avoids late
  holds. Frozen real-time reads must report latency; do not claim this is repaired by the consequence-window fix.
- Within-window reactive actions and aggregate outcomes can still correlate with earlier events. Prediction is not causal
  action credit. Q/R/D score offered chunks whose later execution can be replaced; no useful motor credit is established.
- Confidence calibrated on visible ask-frame targets does not establish correctness when the target leaves the screen.
- Launch snapshots omit the extern submodule; use existing strict binaries. Owner-quote authentication uses Claude transcripts,
  so it cannot authenticate this Codex chat. `test_close_quits_and_releases_lease` is flaky. Never delete runs or learned state.
- Use `scripts/lab.py prior` before a new idea. Retention and frozen new-seed gameplay rates, with denominators, remain the bar.
