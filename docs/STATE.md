# One on SM64

**25/96 first-course entries versus 12/96 for the same network before controller calibration.** Two independent six-minute, real-time seed sets used 48 starts each. Only the START and R readouts changed, using the agent’s own old and new controller experience. Course exposure averaged 28.48 seconds per start versus 7.76. The paired entry difference was +13.54 percentage points [3.13, 23.96]. Neither seed set added a saved star. The tested weights, ordinary optimizer, replay, two confirmed objective counts and one-star native game file are together in [the resumable calibrated checkpoint directory](../runs/lab/One-power/20261118/final96-replication/resumable-u36820-context/). [Paired results](../runs/lab/One-power/20261118/final96-replication/pooled.json)

**0 new stars after 96 body-hours of native practice and 24 body-hours of frozen exams.** First-course entry on matched six-minute starts was 3/48 for the parent, 3/48 after 24 hours, and 6/48 after 96 hours. The corresponding shuffled controls reached it on 6/48 and 11/48 starts. From power-on the final learner reached the grounds on 41/48 starts versus 23/48 for its parent and 39/48 for shuffled credit. The final learner met every controller deadline. [Exam, denominators and films](../runs/lab/One-power/20261118/practice96/exam/REPORT.md)

The cumulative learner at update 36,820 resumes from `runs/lab/One-power/20261118/resume/net.pt` with its game file, optimizers, two genuine objective episodes and ordinary replay retained. Use the matching coverage recipe `--reach-tau 1.956314 --reach-pay 0.02 --reach-lr 0`. Confirmed visible counter totals now keep one rehearsal example per attained count in addition to the bounded ordinary and older unlabelled memories. Both known acquisitions survive a reload with ordinary capacity one. [Resume evidence](../runs/lab/One-power/20261118/resume/provenance.json)

Separating the two critic targets reduced ordinary held return error from 4.55 to 0.052. After 84 matched updates on 4.8 further body-hours of own play, the separated-target controller reached the first course on 3/48 frozen starts, the original loss on 8/48 and their common parent on 9/48. Neither continuation earned a new star. The ordinary learner keeps its original loss. [Frozen comparison](../runs/lab/One-power/20261118/consolidate/RESULT.md)

**1/120 saved, two distinct historical pickups.** The second pickup was on Princess’s Secret Slide under an earlier steering aid. The player selected “Continue, Don’t Save.” Both screen-confirmed acquisitions now train the current shared policy from its own replay. The resumed checkpoint at update 35,115 preserves both episodes, the original ordinary replay and both optimizers. [Checkpoint and recovery verification](../runs/lab/One-power/20261118/recovered/)

One now begins at the actual title in both fleets and controls START and R. Use `--legacy-boot` to reproduce the earlier scripted opening. A new real-time exam used the earned one-star file, 32 bodies and a 180-second cap per start. Mean time to the grounds was 138.22 seconds for the parent, 104.66 after 44 online updates, 104.62 after 234, and 130.12 for shuffled credit. The final paired difference from shuffle spans zero. Castle entries were 2, 4, 4 and 3. No new stars were saved. [Frozen gameplay and denominators](../runs/lab/One-power/20261118/online_exam/results.json)

The default raw learner accepts tapes from the corrected session-aware HUD reader. Screen-confirmed awards can enter rehearsal before the life ends. Checkpoints now record each tape’s settled position and unused update budget so reopening a recording cannot count it as new play. The first run from an older checkpoint starts this accounting. [Replay checks](../runs/lab/One-power/20261118/replay_meter/result.json)

To retain a fixed policy’s play, pass `--frozen 1 --record-tape`. Its states, actual control probabilities and delivered pads go to the run’s `tapes/` directory. A real-time transition is eligible for credit only when the game acknowledges the corresponding command. The archive keeps a native-resolution PNG when the objective reading changes. A confirmed gain also has an entry in `events.jsonl`. Normal actors share a host lease during lockstep collection and take it exclusively during real-time play. Run older archived actors in a separate time window.

## Earlier scripted-start measurements

**1/120 saved.** The evening's 120 frozen six-minute power-ons earned zero new stars. After 49.42 body-hours of replay, the final policy reached the course on 10/24 starts, its frozen parent on 12/24, and the reward-shuffled control on 12/24. None passed the wall in six eligible visits across all five arms. The two seeds and few encounters leave the change in crossing skill unresolved. The parent remains the baseline. [Exam and films](../runs/lab/One-executed-credit/20261118/curve/exam/RESULT.md)

The ordinary player met every 10 Hz deadline in a separate 12-body, one-minute cold-start check. It submits the pad before replay bookkeeping and warms inference before the game starts. The p95 from frame capture to pad was 15.7 ms. All 7,200 learned decisions were measured. [Native receipts and matched comparison](../runs/lab/One-executed-credit/20261118/dispatch/first_tick.json)

The learner now keeps ordinary decisions after screen-confirmed objective gains and preserves its reference policy when resuming the same reward objective. An older checkpoint starts the reference at its loaded policy. The frozen visual world model can distinguish some button effects in later play, particularly camera changes. Forecast-based choices have yet to demonstrate higher subsequent native reward. The ordinary policy still has no text-brief input. There is no measured probability for completing all 120 stars. [Reward trace](../runs/lab/One-objective/20261118/replay.json) · [Resume check](../runs/lab/One-prior/20261118/resume/result.json) · [Reward under randomized goal offers](../runs/lab/One-bouts/20261118/prior-support/offer-result.json)

## November 18 before 17:44

The persistent save holds one of 120 stars, Behind Chain Chomp's Gate. No new star. On November 18 One was given three
things and one of them survived its measurements: a memory of places that says how far from power-on a frame lies and is
not fooled by the moat. The follower built the same afternoon (reach a remembered view, follow a stored life) steers a
short fork and nothing more, and is set aside. Paying the plain learner for depth on that memory was started twice and
shows nothing: pilot10 (pay 0.03 a hop, a control actor beside it) could not be read and was stopped at minute 32; pilot11
(pay 0.1 a hop within a life, all 96 bodies) was stopped at minute 6 on the owner's order at 17:44, when my odds for all 120
stars stood under 2 percent, unchanged by the day. Nothing is running. Whether depth pay makes a body get further is untested. Everything is under `runs/lab/One-reach/20261118/` ([NOTE.txt](../runs/lab/One-reach/20261118/NOTE.txt)
is the run log, `solid/RULE.txt` the log of the offline reads); results R714-R722 in the ledger. Built with Astra
(GPT-6.2 Astra through the Codex CLI), which wrote the exam, the physical readers and the audits that ended the follower
and the first depth signal.

The morning's work (reach as an exploration pay, the recurrent-memory bug of the rewrite and its fix, the corrected frozen
parent: 309 barred-wall visits, 57 past, 10 on to the slope, nearest 4,931 units from King Bob-omb in 48.4 body-hours) is in
this document at commit 56761635 and in R709-R713.

## What was measured on November 18 (afternoon and evening)

- The state One learns from keeps what the stick did for about a second (R714).
- The follower (R717-R720, R722). Frozen, real time, physical arrival within 100 units, commanded minus the other goal:
  at a fork (the view another body reached 1-4 s after a matching start) +0.19 against -0.01 untrained (+0.198 [0.120,
  0.303]), +0.28 on references 300+ units apart; already +0.16 after pilot3's 28 minutes and not clearly higher three hours
  later. An own earlier view: flat (+0.003 [-0.068, +0.075]). Following a stored life live (pilot9, 126 body-hours): 0 of
  287 stored tips beyond the barred wall reached in order; from outside the tip +0.32 points [-1.23, +1.90] over watched
  bodies; re-finding the life after a miss chose a frame over 300 units away four times in ten; the stored life's own pad,
  copied twice as often, changed arrival by nothing. pilot9 failed the pass line written for it.
- Why nothing moved at the wall (pilot8): a stored life that crosses it was in an actor's five-minute memory half the time
  on one actor and a tenth on another, a slope life never; a body at the wall was handed a crossing life 20 times in 82;
  handed one, it passed 5 times in 21 against 54 in 306 for free bodies.
- Travel depth, the signal pilot7-pilot9 used to choose which stored life to follow, pointed into the castle moat: its top
  1 percent lay wholly in the grounds and courtyard, two thirds under water (R721). A frame that matches nothing counted a
  tick; FAILED.md records the same sink for appearance novelty and temporal-distance novelty.
- The view as a witness of place (R721). By the 300-unit yardstick written first, nothing One computes recognises a second
  visit beyond the wall (view, trunk state, step embedding, mean token, late interaction over patches). At the resolution
  of an area it does: a view cosine of 0.80 matches 44 percent of frames beyond the wall with 94 percent of matched pairs
  within 600 units; 0.904, used until then, matches 3 percent.
- The place memory (`couch/agent/atlas.py`). Replayed over all of pilot9 with three actors sharing one store: the deepest
  1 percent of frames is 80 percent in a course in the first ten minutes and 99.5 percent after (beyond the wall 72.5
  percent against 1.4 percent of all frames); median depth beyond the wall 71 hops, wall 59, courtyard 45, Whomp's
  Fortress 41, castle inside 25, grounds 12; under water 0.2 percent of the top. Half the frames beyond the wall carry a
  depth; on the slope 30 of 999. Astra's independent replay of the earlier ring version reproduces the ranking (85 and 90
  percent in a course). Open: the store does not settle (582,186 views after 50 minutes, one frame in ten still new), and
  the thresholds were chosen on this one run.
- What depth pay pays, on play it did not shape: on pilot9 a wall visit that passes 4.8 hops, one that turns back 1.05;
  live on pilot10's new seeds 1.5 against 0.32 on the control's store and 6.0 against 1.4 on the paid fleet's; under water
  0.4-0.8 hops a minute, standing still 0.6-0.8, a course 3.5-3.8. On the control (frozen parent, its own store) the
  deepest 1 percent of frames is 99 percent in a course, the wall and beyond over-represented.
- pilot10 (64 paid bodies at 0.03 a hop, one frozen control actor, stopped at minute 32): not readable. Actors with the
  same policy differed by more than any effect could be (wall visits a body 0.56, 1.19 and 2.06 in the first session) and
  the frozen control drifted between its own sessions as the paid actor did. A course life costs about 1.3-1.5 (a death
  and hits) and at 0.03 a hop the walk to the wall paid 1.0-1.7: that pay could not hold the habit of going there.

## The learner

Frames go through the frozen DINOv3 encoder and the frozen causal trunk with g6's recurrent memory; the plain policy is g6.
- `Atlas` ([the place memory](../couch/agent/atlas.py)): every distinct view any body has seen is stored once (nothing
  closer than a view cosine of 0.80 to a stored view is added). A stored view is reproduced once a frame of another life
  resembles it, and only reproduced views carry a depth: the count of hops from power-on by the shortest reproduced way,
  held within one hop of the body's own count so that a look-alike cannot be a wormhole. A view that never repeats is
  never counted and is the first overwritten. One store for all actors of a pool.
- `--deep-pay`: a body is paid for every hop deeper than the deepest its life has been, counted from the life's first
  read; a depth read after darkness sets that record and is never paid. The learner treats a life as an episode, so
  nothing after a death or a reset is credited to what came before. The plain learner (V-trace on g6, with its vault of
  the 32 best-paid lives) learns from that, coins, stars, deaths and hits. Depth is written beside the telemetry (`deep`).
  A full store keeps a tenth of its room for views waiting to be reproduced and otherwise drops the reproduced view
  longest unseen, the deepest tenth excepted.
- Kept in the code and off: `Goal` and `Flow` (the follower: reach a view from memory, plan with a model of what a held
  pad does to the view), stored-life following with its arms, and reach (the morning's pay; its head is still an input of
  the policy).

## Not done

No run has yet shown bodies getting further because of anything learned today. A policy at this learning rate makes about
2,700 updates in 50 minutes on top of g6's 34,881, so the run that could move the course yardstick is hours long, and it
is judged by frozen checkpoints against the frozen parent in one exam with several actors an arm, not by a control actor
beside the learner. The store's eviction is coded and unit-tested, not yet seen at scale. Depth sees places, not the game's other progress: a hit, a
grab, a counter. The slope and everything above it have almost no depth yet because almost no body has been there twice.

## Running One

Latest launcher: [pilot11/launch.sh](../runs/lab/One-reach/20261118/pilot11/launch.sh) (segments: `MIN`, `SEG`, and `CK` to
continue from its own checkpoint; learner on cuda:1, actors on cuda:0 and cuda:2, through `capped`). Reads of a paid run:
`pilot10/sessions.py`, `pay_live.py`, `watch.py`. Offline reads of a place memory: `solid/atlas_replay.py`, `atlas_grade.py`, `atlas_pay.py`.
Course yardstick: `scripts/summit.py`. Frozen exam of the follower: `exam4.sh`, read by `scripts/reach_exam.py`.
Stop a run with `touch <run>/A*/STOP <run>/learn/STOP`. The checkpoint needs `--reach-init runs/lab/One-explore/20261118/psi_gated.pt`.

The append-only ledgers and prior evidence live under `lab/` and `runs/`.
