# State (core, 2026-10-29 05:15): curiosity-type drives hijacked live (R193-R198); nothing running

- R198 VN (latest): with the camera removed, learning progress still made the lineage worse (castle 37 -> 18 -> 11 of 48,
  drownings 6 -> 33 -> 43); its written-back pay moved into the water over the run (water 1.37 -> 4.76 vs land 1.47 -> 2.74
  per 1000 ticks), highest just before drownings. The camera was not R197's main cause: the drive builds its own trap.
- Conclusion for the next session: novelty, contingency and learning progress are exploration bonuses; as the only positive
  drive each is hijacked within 15-20 minutes. A task-relevant valuation must anchor the learner (the brief's goal judged by
  the thinker on own clips and distilled into a fast critic, or the game's own progress markers), with curiosity small and
  gated by learned survival risk. Q3-progress-nocam's saved replays (learn and twin) hold the progress write-backs.

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; everything below is a C0 instrument, not a B1 pass.
No learned policy has taken a star. No checkpoint is promoted. All evidence and learned state remain.

## The owner's request (10-29 ~02:00) and the answer being tested

- Request: a general super-learner that learns from its own experience with dense signals, no teacher or judge, no water
  trap, that could reach the Chain Chomp star, bosses and other games; brain surgery each run; all GPUs; better Mario in
  frozen play, not losses. Motor-preparation video supplied (docs/BIOLOGICAL_LEARNING.md covers it).
- Answer under test: keep the only lineage that ever improved (R174-R177: world model, exact returns written back, critic,
  self-imitation of decisions that beat it, practice by restarts) and replace its brittle scene-fade reward with general
  self-sensed drives. Three candidate drives were measured on R177's own recorded play before any live run.

## Verdicts of 10-29 (details in docs/FAILED.md and lab/results.jsonl)

- R193 VN: a never-seen place frontier pays new views of known places (about 9 in 10 pays) and water more than time, even
  with an efference gate on own camera presses and a width-pooled reafference place sense. Single views alias places here.
- R195 VN: button contingency (executed A/B/Z vs none, against the observed future) fires on jumps, not on grabs, dialogs,
  doors or pound landings (AUC 0.249); a world model credits its buttons only for effects it already predicts.
- Learning progress offline (scripts/lp_audit.py, R177 ckpts u71737 -> u73936 on fresh rows, 8 ticks): water -0.00041,
  grounds -0.00025, castle +0.00059, door +0.0014, interactions/dialogs +0.00126. Plain prediction error is highest in water.
- R194 BR: lowering --old shrank the replay-ratio budget below the resumed lineage's online updates; learner idle.
- R196 BR: with the old reward removed and progress not yet ready, the actor collapsed onto the camera in two minutes.
- R197 VN: learning progress paid from update 0 (seeded old snapshot), written back as reward: frozen castle before death
  35 -> 23 -> 10 of 48 and deaths 7 -> 33 -> 62 by about 18 minutes; camera rose to C_LEFT 0.43 in frozen play. The drive
  is farmed through the camera indirectly: a turned view shows content the model then learns, and that learning pays.
- Pattern across the record: every drive computed from the screen (RND, view clusters, place novelty, learning progress)
  was farmed through the agent's own camera, its cheapest lever over its own pixels.

## Stopped 04:57: Q3-progress-nocam (R198)

- Same as R197 with the agent's camera buttons removed in both arms (couch/agent/squirrel.py nocam: acting, search,
  imagination; reads too) and progress pay halved to 0.008. learn on cuda:0, twin on cuda:1, frozen reads on cuda:2.
- Read: scratchpad fw.py prints play, learner, surgery and watch rows; runs/lab/Q3-progress-nocam/<ts>/watch/watch.jsonl.
- Falsifier: castle before death more than 8 below the start read after minute 20, deaths above twice the start's, or no
  course gain. After the run: `~/venvs/gpu/bin/python scripts/lp_geography.py <arm dir>` maps where progress paid.
- If progress makes a better player without the camera: the general fix is a drive computed on a camera-invariant world
  state (not a camera ban). If it still degrades the player: pixel learning progress itself is wrong for control.

## Code added 10-29 (all flags off by default)

- couch/agent/drives.py: Place2, place_loss2 (reafference positives), Gate, Look, Frontier (unused after R193).
- couch/agent/squirrel.py: --lp, --lp-lag, --lp-every, --lp-pay, --lp-init, --anchor, --actor-wait, --no-camera;
  lp_step (fresh-row targets, camera windows pay none, write-back positive only: a negative reward means death in Replay).
- couch/agent/surgery.py live_credit: value by lag before own deaths and pays in the live replay (learner, every 5 min).
- scripts: drives_audit.py, lp_audit.py, lp_geography.py, contingency_audit.py. Replay audits join telemetry one tick
  earlier now (frame x[R] shows telemetry R-off-1; novelty_audit.py fixed too).

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- R197 weights and logs: runs/lab/Q3-progress-practice/20261029-035947 (stopped; not promoted).
- Contingency audit: runs/contingency_audit_20261029. Drives audit: runs/lab/Q3-drives-audit/20261029-033304.
