# One on SM64

## November 19

**No new star; 1/120 saved.** Two things were measured on the agent's own recorded play, with telemetry only as the
yardstick ([R768-R770](../lab/results.jsonl)):
- A teacher-taught progress read (gpt-6.2-astra ordering the agent's frames toward the star it names, distilled into a
  per-frame net) repeats the 11-16 fault on play it never saw: near the mountain the lower slopes read below the ground-level
  passage (6.4 against 7.8). Shelved on the owner's word; code in `runs/lab/One-progress/20261119/shelved/`.
- A goal input on One's frozen trunk, fitted by hindsight on 2.87 M body-ticks, makes the acts the agent really took more
  likely on 177 lives it never saw: +0.10 nats a draw at 1-4 s and +0.042 at 5-30 s, stick and buttons alike. At the barred
  wall a past-the-wall goal does not prefer the bodies that went round (9 against 29 visits, unresolved), and a camera turn
  in place still reads as 0.35 of a random move.

**The replay sampler missed the only observed training crossing.** Its 734 ordinary updates targeted 17.9% of the new collection. No target or burn-in included the first crossing frame. The ordinary vault admitted zero later lives because all 32 stored scores had already reached 0.1. One now records a per-body first-pass cursor and samples equally scoring lives by deterministic reservoir priority. The continuing [u52391 network](../runs/lab/One-brain/20261119/continual/coverage/learn/net.pt) studied every one of the 3,025,872 available consecutive pairs from that collection without resetting the network or counting more play. The 256-tick windows used 9.07 million input slots with burn-in. Its previous random pass used 13.55 million. [Coverage and resume check](../runs/lab/One-brain/20261119/continual/coverage/learn/coverage.json) · [Recorded action probabilities before and after](../runs/lab/One-brain/20261119/continual/coverage/passage-policy/RESULT.txt)

The second collection supplied 84.06 body-hours, 630 visible progress units and zero verified objectives. A pause-screen recognition error briefly read a one as a zero. The screen showed one both before and after. Live and replay scoring now exclude a return to a previously confirmed count. Both learners made 734 updates from the same saved brain on the same 3,006,912 new settled transitions. The first checkpoint on that collection is [update 50,897](../runs/lab/One-brain/20261119/continual/round-2/real/net.pt), and the [native save](../runs/lab/One-brain/20261119/continual/lineage.sav) holds one star. [Actual recorded reward review](../runs/lab/One-brain/20261119/continual/round-2/reader_rebound.json) · [Matched learning receipt](../runs/lab/One-brain/20261119/continual/round-2/learning-receipt.json)

The first corrected training round produced 84.72 body-hours and zero objectives. Update 49,017 and its shuffled control are preserved. One can now choose a short or longer visual intention and still react every tick. Its next-objective critic gives a verified star full value back to the first eligible action in its life. A second critic values the next positive HUD progress event. The active goal no longer pays for avoiding contact. The original two pickup records retain known objective labels and omit unknown historical progress labels. Update 50,163 fits the new critic to existing play and adds the longer candidate outputs. [First learning round](../runs/lab/One-brain/20261119/continual/round-1/surgery.json) · [Next-event trace](../runs/lab/One-brain/20261119/next-event/RESULT.txt) · [Continued checkpoint](../runs/lab/One-brain/20261119/continual/next-objective-base/net.pt)

**0 Big Bob-omb stars in the inherited frozen comparison.** At 12 real-time body-hours per arm, the learned brain retained course entry on 5/24 starts versus 17/24 for its parent. The closest positioned Mario was 10,643 versus 5,515 units from the King. Neither reached the summit. [Matched frozen results and body intervals](../runs/lab/One-brain/20261119/rt/analysis/summary.json) · [Learned play](../runs/lab/One-brain/20261119/rt/analysis/X-visit-endings.jpg) · [Parent play](../runs/lab/One-brain/20261119/rt/analysis/F-visit-endings.jpg)

**The 09:15 run stopped at 09:49 CST with zero new stars in 104.99 body-hours.** Its last checkpoint is update 47,831. The world model's error was 0.895 times copying, and a stationary camera turn scored 0.800 times walking. Surprise paid 7,096 units versus 31.8 from visible progress. The resumed learner uses only screen outcomes for its game objective. It can reprice existing replay, preserve its two historical pickup clips, and resume its optimizer and original policy anchor. The brain re-reads 512 ticks before each update. The cycle and audit tools compare learned brains from the same frozen eyes. [Final surprise check](../runs/lab/One-brain/20261119/surprise-final.json) · [Recorded reward audit](../runs/lab/One-brain/20261119/readout/native-replay.json)

A continuous visual goal helped predict One's first pad choice 0.2–0.7 seconds before the outcome on held bodies. The gain over a matched alternative was 0.055 nats on 8,723 draws. An eight-way goal selector proposes short outcomes from the current screen. The controller observes the game again after each pad while pursuing the selected outcome. Across six steps on separate recorded play, the matched choice reduced the increase in distance to the target by 0.00495 [0.00399, 0.00596]. Both policies moved away from the target on average. Frozen gameplay determines whether this helps win. [Held goal tests](../runs/lab/One-brain/20261119/skills/continuous.json) · [Off-policy estimate](../runs/lab/One-brain/20261119/skills/causal_reach.json)

**1/120 stars saved.** The saved Chain Chomp acquisition and an earlier Princess’s Secret Slide pickup are both in rehearsal. The slide player used an earlier steering aid and selected “Continue, Don’t Save.” The two records come from the agent’s own confirmed HUD gains. [Recovery evidence](../runs/lab/One-power/20261118/recovered/verification.json)

**39/96 native starts entered a course after One assigned whole-run credit from its own outcomes, versus 10/96 for its parent and 2/96 with shuffled feedback.** The corresponding progress totals were 35, 5 and 0 in 105.73, 21.88 and 1.29 minutes of course exposure. This replicated on two independent game seed sets. The earlier policy that earned the most feedback still collected more units than the new policy on the second seed (24 versus 20). No additional star was saved. [Two-seed comparison](../runs/lab/One-act/20261118/intent/credit-source/replication/sealed/POOLED.md) · [Learning curve](../runs/lab/One-act/20261118/intent/credit-source/replication/sealed/episode-learning.png) · [Resumable outcome-updated controller](../runs/lab/One-act/20261118/intent/episode-credit/resumable/net.pt)

**25/96 native starts entered Bob-omb Battlefield after controller calibration, versus 12/96 before it.** Each of two independent seed sets had 48 six-minute starts per arm. Calibrating only START and R from old and new self-play raised course exposure from 7.76 to 28.48 seconds per start. The paired entry gain was 13.54 percentage points [3.13, 23.96]. The tested weights, optimizer, replay, both historical acquisitions and the native save are together in [the calibrated u36820 checkpoint directory](../runs/lab/One-power/20261118/final96-replication/resumable-u36820-context/). [Two-seed results](../runs/lab/One-power/20261118/final96-replication/pooled.json) · [Recorded entry](../runs/lab/One-power/20261118/final96-replication/first-entry.gif)

In a twenty-minute frozen attempt the calibrated policy reached the grounds on 48/48 starts, the castle on 34/48 and the first course on 32/48. The fleet spent 15,395.5 seconds in the course, including pauses. Across nine visits to the barred wall it crossed zero times. No star was confirmed, pending or newly saved. All 576,000 pads met the deadline. [Native game, controls and save audit](../runs/lab/One-power/20261118/continued/attempt/receipt.json)

The earlier chronological learner at u37185 is in [continued/aligned/net.pt](../runs/lab/One-power/20261118/continued/aligned/net.pt). It learned from the longer recording through the normal actor-to-replay path. It reached the course on 7/48 fresh starts, versus 18/48 for its pre-update parent and 11/48 for shuffled credit. Retain the calibrated u36820 weights as the replicated playing reference. [Final comparison and films](../runs/lab/One-power/20261118/continued/RESULT.md)

On November 19 a learned screen reader caught 24 of 34 actual damage events in a fresh 16-body recording. The old reader caught 13. The new reader placed 22 of its matches on the exact decision, but confused six remaining health units with five. Use `--pain-reader` with [the learned meter weights](../runs/lab/One-act/20261118/health/widget/pain-reader.npz) to compute this training reward. Its SHA-256 is recorded in the tape and learner reward recipe. The acting policy still sees its original inputs. In a later 48-start frozen comparison, 140 updates with the new reader produced 4 course entrants versus 7 for the parent and 21 for shuffled policy credit, with zero new stars. The reader improved event timing. The current playing reference remains u36820. [Gameplay comparison](../runs/lab/One-act/20261118/meter-practice/exam/sealed-gameplay/RESULT.md) · [Fresh measurement and limitations](../runs/lab/One-act/20261118/damage-ablation/exam/parent/sealed-widget/RESULT.txt)

The archive contains 41 verified shared-trunk state and outgoing-pad histories of actual objective pickups, covering the two known stars. Three came from historical unassisted controllers and 38 involved auxiliary control. Training on more of these approaches did not improve the held success-versus-failure action likelihood over its matched shuffle. [Reconstructed experiences and provenance](../runs/lab/One-act/20261118/intent/awards/manifest.json) · [Held action comparison](../runs/lab/One-act/20261118/intent/rehearsal/RESULT.md)

One can now fit the scale of its critic's forecasts against the returns the agent actually experienced. On seed 873883 the resulting controller entered a course on 23/48 starts, versus 4/48 after the same 140 ordinary updates, 7/48 for the parent, and 17/48 for shuffled calibrated credit. It collected 24 screen progress units over 72.86 course minutes. Rates once inside a course were similar to the shuffled controller. It earned no further star. The [resumable calibrated u37887](../runs/lab/One-act/20261118/intent/credit-source/resumable/net.pt) remembers its fitted slope, intercept and next fitting step. Its reward recipe uses the [localized damage weights](../runs/lab/One-act/20261118/health/widget/pain-reader.npz). Use `--adaptive-bootstrap 1` to begin this training mode on a compatible checkpoint. An ordinary resume inherits the setting. Frozen play only needs the learned controller and its usual senses. [Matched game comparison](../runs/lab/One-act/20261118/intent/credit-source/exam/sealed/result.json) · [Bit-for-bit CLI and resume verification](../runs/lab/One-act/20261118/intent/credit-source/integration/RESULT.md)

The calibrated u37887 player also had a 75-minute uninterrupted opportunity per native start. All 48 private files still held one star. It entered Bob-omb Battlefield on 33 starts and Whomp’s Fortress on 10, met the far-side wall criterion on 4 of 22 qualifying visits across two bodies, and never reached the slope. Three of those visits began on the far side. [Four recorded visits](../runs/lab/One-act/20261118/long-exam/sealed/wall-crossings.gif) The [chronological u38942 continuation](../runs/lab/One-act/20261118/long-exam/continuation/learn/aligned/60h/net.pt) subsequently learned from 2,159,711 settled rows in that attempt. [Save and gameplay audit](../runs/lab/One-act/20261118/long-exam/sealed/result.json) · [Exact source accounting](../runs/lab/One-act/20261118/long-exam/continuation/source-check.json)

[scripts/one_returns.py](../scripts/one_returns.py) updates the shared policy from the agent's own screen gains across fixed-policy trials with matched starts and exposure. It takes the current resumable checkpoint, an ordered list of trial directories, an agent-recorded calibration tape and a new checkpoint path. The first trial supplies the reference policy. On a separate native seed the new weights entered the first course on 19/48 starts, compared with 4/48 for the parent and 0/48 for shuffled outcomes. Stable saved stars remained at one. [Frozen results](../runs/lab/One-act/20261118/intent/episode-credit/exam/sealed/result.json) · [Canonical update and resume](../runs/lab/One-act/20261118/intent/episode-credit/integration/RESULT.md)

## Running the complete training loop

[scripts/one_cycle.py](../scripts/one_cycle.py) runs the actor, learner and whole-run return update from one command. The current weights play from the earned save. Two proposals learn from settled self-play under different replay seeds. All three policies play matched starts, and their observed game returns update one shared controller. Each following round can learn from both proposals’ recorded actions. The optimizer, prior, objective rehearsal, replay cursors and saved game carry forward. The first two rounds collected 48 body-hours without a teacher and ended at u39504. [Round receipts](../runs/lab/One-act/20261118/cycle/verified.json) · [Latest weights and save](../runs/lab/One-act/20261118/cycle/first/latest.json)

From the repository root, this resumes the existing run and stops after three total rounds.

```bash
~/venvs/gpu/bin/python scripts/one_cycle.py --run runs/lab/One-act/20261118/cycle/first --rounds 3
```

`--rounds 0` continues across round boundaries. A `STOP` file in the run directory ends the loop between rounds. Each trial starts naturally. The three trials within a round have equal duration. Across rounds the duration multiplier follows 1, 1, 2, 1, 1, 2, 4 and continues to larger powers of two, allowing long attempts while retaining short practice. For a new run specify `--ckpt`, and supply the earned `--lineage` and matching `--pain-reader` when applicable. The experiment’s native frozen comparisons are separate from training feedback.

## Running the current learner

One controls START and R and begins at the actual title screen. The historical scripted opening is available through `--legacy-boot`. Continue the saved coverage recipe with `--reach-tau 1.956314 --reach-pay 0.02 --reach-lr 0` and the earned native game file via `--lineage`. A new visible cell can earn a reward only on a changed screen that has not previously earned that reward in the life. Known objective counts keep one exemplar apiece in addition to the ordinary and older unlabelled vaults. Replay cursors and unused update credit survive restart. [Cell reward check](../runs/lab/One-power/20261118/reach_coverage/guard.json) · [Replay accounting](../runs/lab/One-power/20261118/replay_meter/result.json)

To retain a fixed policy’s play, use `--frozen 1 --rt 1 --record-tape`. Controller acknowledgments and applied pad values determine which rows can train. The run’s `tapes/` directory contains the agent’s experiences and its `archive/` directory contains the film and native-resolution counter changes. Confirmed gains have separate entries in `events.jsonl`. Normal actors share a host lease for lockstep collection and take it exclusively for real-time play. Schedule older archived actors in their own time window.

[scripts/one_controls.py](../scripts/one_controls.py) fits a one-time adjustment for appended controls that were physically neutral during legacy play. It writes a new checkpoint and needs no runtime sidecar. The sample exporter and inputs from the replicated experiment are in [controls-cli](../runs/lab/One-power/20261118/controls-cli/). The command, unchanged-parameter checks, all 232 inference tensors, and ordinary resume were verified. [CLI verification](../runs/lab/One-power/20261118/controls-cli/verification.json)

## Other native measurements

The 96-body-hour ordinary practice curve produced 3/48 first-course entries at start, 3/48 after 24 hours and 6/48 after 96 hours. The corresponding shuffled checkpoints reached it on 6/48 and 11/48 starts. [Curve](../runs/lab/One-power/20261118/practice96/exam/learning_curve.png) · [Full frozen exam](../runs/lab/One-power/20261118/practice96/exam/REPORT.md)

Separating the critic’s two targets reduced held return error from 4.55 to 0.052. After 84 matched updates on 4.8 further body-hours of own play, the separated-target controller entered the first course on 3/48 frozen starts, the original loss on 8/48 and their parent on 9/48. The ordinary learner keeps its original loss. [Comparison](../runs/lab/One-power/20261118/consolidate/RESULT.md)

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

## The learner (as of commit e534a0ea, 11-19)

Frames go through the frozen DINOv3 encoder and the frozen causal trunk with g6's recurrent memory. Only heads learn: the
policy and critic by V-trace with self-imitation of a vault of the best-paid lives and every confirmed objective, paid by
coins, stars, deaths, screen damage (`--pain-reader`) and per-life coverage of new cells (`--reach-tau`, `--reach-pay`).
The reach head stays an input of the policy (`rs_pi`, `rs_v`). On 11-19 the follower (`Goal`, `Flow`, stored-life following),
the proposer and the place memory (`Atlas`, `--atlas`, `--deep-pay`) left the tree with their flags, tape fields and the ten
analysis scripts that served them; the stripped network reproduces the old one bit for bit (0.0 difference in logits,
value and trunk state over a recorded life). They are at commit 53f81db5.

## Running One

Actors and learner share a pool: `scripts/one.py --pool <dir> ...` for each actor, `--learn 1 --pool <dir>` for the learner,
both through `capped`, the learner with the same reward flags as the actors. A worked launcher of the current recipe is
[r1/launch.sh](../runs/lab/One-progress/20261119/r1/launch.sh) (its `--prog-pay` flag belongs to the shelved progress read:
drop it, and pass `--reach-lr 0`). Frozen exam of a checkpoint against its parent, two actors of 24 bodies an arm on
matched seeds: [exam/exam.sh](../runs/lab/One-progress/20261119/exam/exam.sh). Course yardstick: `scripts/summit.py`.
Stop a run with `touch <run>/A*/STOP <run>/learn/STOP`. `scripts/one_cycle.py` runs the matched-trial outer loop above.

The append-only ledgers and prior evidence live under `lab/` and `runs/`.
