# State (core, 2026-10-28): R190 negative; no better player demonstrated

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; these were C0 instruments, not B1/H5 passes.
No experiment is running. No learned policy has taken a star. No new checkpoint is promoted. All evidence/state remain.

## Owner request and work done

- Owner explicitly requested useful feedback before a star and action-sequence learning, with no unrelated repair experiments.
- Added couch/agent/experience.py and scripts/experience.py. Thinker commits a visible prerequisite, why it may be useful,
  the next step and two experiments from manual/own play. No developer route, placement, savestate or telemetry label.
- Own before/after observations train one whole actually executed sequence outcome; only the prefix through confirmed
  success teaches one shared goal-conditioned motor. A learned hold/change output learns exact executed-pad likelihood.
- Same-goal continuous windows retain preceding2s actual pads/features/clocks. Fixed goal-reference, explicitretain_goal,
  earlier context and onsetdedup address reversal/pre-trigger/recounting defects. Max2pendinggrades/body; overflow retained.
- Every admitted row enters all8attributed batches. Models/optimizers/replay/notebook persist; one newhold output migrated
  every oldweight/moment exactly. Previouspad is captured before fallback act() mutatesit; imagination/live draw agree.
- R177 base actor/worldmodel stay frozen in this candidate. Worldmodel searches on new thinker plans; continuous windows
  use reactive weights. The driver is paced lock-step, not H5. Same-game basic prerequisites only; no transfer demonstrated.

## Evidence and current verdict

- R186 VN:2successes/61attempts; supply gate6fails. R187 BR:5/58 with2pre-triggerdoor credits; its weights quarantined.
- R188 VN:5clean/372windows,96.73percent goalcontrol. Firstpositive update changes39/360laterpads. Supply gate stillfails.
- R189 PP:14accepted outcomes,12clean full-window acquisitions across4bodies in20body-minutes;245totalrows/1960updates.
  Firstclean439 trains50-step Q/33-step motor prefix; update changes47/180laterpads including12hold choices. Supply gatepasses.
  Exclude458 from complete takeoff credit(alreadyairborne) and536 from meaningfularrival(visibility clauseonly).
- R190 VN: frozen new bodies,8×5game-minutes/arm; same finalnotebook; no training, no thinker programs in offarms.
  Raw judgepositive start5/mid11/final12/shuffled15/birth10/programson11. All below20eventfloor; no useful advantage.
  Final−start completionrateCI[-.05,.375]; final−shuffled[-.3,.125] perbody-minute. Middle1158 is a definite judgefalsepositive.
- Castle beforefirstdeath: start0/mid3/final2/shuffled2/birth5/programson1/legacy7 of8. Painting0/1/1/1/4/1/4.
  Course entries0 andstars0 in every arm. Final fails original-navigator retention, even with teacherprograms on.
- Water exits/hour inwater: start32.98/mid161.67/final64.53/shuffled131.12. Final−midCI[-142.59,-51.43].
  Finalwateroccupancy51.1percent versus start40.9/shuffled20.6. Local exits often lead straight back into water.
- All6selected/fullnetwork hashes and source notebook/checkpoint hashes unchanged; no admissions. All7gameplay sheets and
 32clips inspected.328sampled neuralpads/previouspads reconstruct. Legacy3001rawticks; first3000 still7castle/4painting/2exits.
- Play exposes the remaining core failure: local attainment is not preserved or composed into useful objective progress.
  Six of eight reviewed finalwaterexits return to water before windowend; a castlebody stays corner-pinned for3minutes.
  Changed weights/pads do not establish a better game player. No fast attainment/termination or reliable skillchain exists.

## Files and retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt; listed in lab/baselines.json.
- Candidate(unpromoted): runs/lab/Q3-experience-actuation/20261028-225904/learn/experience.pt plus .json/.words.pt.
  Baseactor/worldmodel parent above;245own rows,1960updates, shuffled twin, immutable birth and notebook all retained.
- Frozen read: runs/lab/Q3-experience-frozen/20261028-232130; core_read.json, gameplay.json and all seven arm sheets.
  read_core.py reproduces primary body counts/bootstrap. No plot dependency installed; tables/JSON are the evidence.
- Review: runs/reviewer_20261029/experience; frozen_review_summary.json, frozen_primary.json, frozen_pad_audit.json,
  actuation_credit.json, actuation_runtime.json, earlier causal/continuity/hold migration checks and looked-at clips.
- Cards Q3-experience-{loop,anchor,continuous,actuation,frozen}; frozen.trace.md records one exact real observation→pad→
  outcome→row→update→laterpad trace. No synthetic learning task was used. No question/charter change or new queued idea.
- Prior unrelated R183–R185 prediction/continuation repairs are negative and remain in FAILED.md/result ledger.
  Original driver scripts/squirrel.py and retained baselines are unchanged by this candidate. Owner pushes commits.
