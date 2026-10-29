# Exact own-play trace for the frozen core-loop read

Source R189: `runs/lab/Q3-experience-actuation/20261028-225904/learn`, committed code41f7c83d.
Attempt439, body2: the precommitted condition names the visible sandy path. Observation0 shows Mario on grass; observation
at tick33 shows him on sand, confirmed in following observations. Earlier context contains ordinary movement and an earlier
path visit, followed by grass; the new arrival occurs within the recorded window. Reviewed contact sheet:
`runs/reviewer_20261029/experience/actuation_attempt_439.jpg`.

The record contains50actual pad steps and51exact images; the carried prefix includes original feat/base/previouspad/clock.
Independent archive reconstruction matches every executed action and previous action. The full50step actual sequence trains
one goal-outcome example. Only33steps through the first agreed success train the shared motor. Actual minibatch IDs show
source439 in all eight updates1216→1224. Mean prefix logp rises0.476; hold-row gradients and parameter changes are nonzero.

For the following180actually played neural ticks, pre-update and post-update models receive exactly the same real features,
goal, original clock, actual previous pad and retained independent sampling noise. The update changes47pads, including12hold
choices. The post-update model reproduces all180actually executed pads. This is a deployed update trace, not gameplay gain.
Full reconstruction: `runs/reviewer_20261029/experience/actuation_credit.json` and `actuation_runtime.json`.

Frozen selection review: `runs/reviewer_20261029/experience/frozen_override.json`. Actual start1192/hash2e493389… and
midpoint1536/hash250fd159… reach both fresh search and continuous neural deployment. Frozen add refuses rows. Injected
snapshot bypass and selected-weight mutation trigger the final guards. No network training or game launch occurred in that
plumbing check. Exact frozen command and subsequent logs are the next instrument trace.
