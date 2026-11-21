# One on SM64

## November 21 — King exam

**0/24 Big Bob-omb on the Summit with the final network, u151196. The save holds 1/120, Behind Chain Chomp’s Gate.** Each body played 20 minutes from power-on with the original one-star save in the 10 Hz real-time fleet. A total of 192 starts across the eight exams produced zero summit visits, boss grabs and new saved stars. For the final weights the per-start Wilson 95% interval is 0–13.8%. The trained controller ran without a teacher, planner bank, restored states or placed starts. [Final exam](../runs/lab/One-continuation/20261121/guided20/result.json) · [12 seconds of body 6’s closest approach](../runs/lab/One-continuation/20261121/guided20/attempt.gif) · [Per-arm results](../runs/lab/One-continuation/20261121/results.json)

| Frozen controller | Updates | Seed | Battlefield entrants | Gate passes / contacts | King stars / starts | Frame-to-pad p95 (ms) | Late decisions / 288,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen parent | 149617 | 951123 | 8/24 | 1/24 | 0/24 | 55.6 | 0 |
| Reviewed attempts | 149797 | 951123 | 7/24 | 0/48 | 0/24 | 55.1 | 72 |
| Shuffled review | 149797 | 951123 | 5/24 | 0/6 | 0/24 | 56.2 | 72 |
| Frozen preceding policy | 149797 | 958159 | 5/24 | 0/18 | 0/24 | 56.6 | 24 |
| After 8 new body-hours | 149885 | 958159 | 4/24 | 0/7 | 0/24 | 57.4 | 24 |
| Shuffled feedback on those 8 hours | 149885 | 958159 | 3/24 | 0/21 | 0/24 | 56.8 | 0 |
| After 16 more body-hours | 150397 | 958159 | 4/24 | 0/3 | 0/24 | 55.7 | 0 |
| Final, after 24 more body-hours | 151196 | 984151 | 5/24 | 0/9 | 0/24 | 57.6 | 0 |

The first two seed groups contain matched controls. The last row uses its own fresh seed. The first interrupted parent run is excluded. Native game files and ambiguous pickup events were checked per body. The initial parent exam ran without tape recording. Subsequent exams retained applied controls. [Course access and time from power-on](../runs/lab/One-continuation/20261121/retention.json)

**What changed in One.** The same shared network learns from executed full-pad choices and the time they were held. Its visual world-model head forecasts the effect of holding a pad for a specified duration. The training learner can compare similar attempts from new play, incorporate the observed outcomes, publish updated weights to ongoing games and resume without replaying already processed intervals. Confirmed native gains take precedence over instructional preferences. The source recordings also anchor later practice to reduce forgetting. On identical old states that reduced policy drift by 61%. The frozen exams above measure retention in play. [Retention comparison](../runs/lab/One-continuation/20261121/next-retention/comparison.json) · [Live learning and surgery](../runs/lab/One-continuation/20261121/guided/learn/surgery.json)

**What bound progress.** Of 218 prospectively assigned short-goal opportunities, the forecast crossed its visual target threshold on 54/106 and the ordinary policy on 49/112. The difference was +7.2 percentage points, with a body-bootstrap 95% interval from −6.0 to +20.1. The continuous visual match improved. In the 136 same-level trials with valid positions, both groups ended farther from the physical target on average. One visually similar target accounted for 82 requests in a different level. The selected moves changed what the player saw. None of the tested approaches produced a climb to the summit or a King fight. [Randomized trials](../runs/lab/One-continuation/20261121/guided/randomized.json) · [Physical read](../runs/lab/One-continuation/20261121/guided/physical.json) · [Random sample of play](../runs/lab/One-continuation/20261121/guided/random-trials.jpg)

**Continuing state.** After the initial reviews on historical play, One trained on 48 further body-hours and made zero new teacher requests during those updates. Ordinary replay allowances belong to their source recordings. P4 had carried 5.49 billion replay draw credits into a different recording pool. The corrected learner preserves valid credit on resume and cannot spend that old balance on unrelated play. The final play-only export contains just network configuration, parameters and the update count. [Resumable checkpoint](../runs/lab/One-continuation/20261121/guided/learn/net.pt) · [Play-only weights](../runs/lab/One-continuation/20261121/guided/player.pt) · [Replay accounting](../runs/lab/One-continuation/20261121/../../One-purpose/20261121/replay-balance/ratio-resume/result.json)

## Run One

The checked learner and actor commands, starting save, seeds and GPU placement are in the [16-body-hour training run](../runs/lab/One-continuation/20261121/live/train.sh) and its [learner arguments](../runs/lab/One-continuation/20261121/native/plastic-args.sh). The actors publish acknowledged play to a shared pool and receive new policy weights while the game continues. The learner can run continuously, or drain settled play with `--drain`. Point `--ckpt` at a full resumable checkpoint to carry the model, Adam state, star vault and recording cursors forward. Start each run in a fresh directory.

Use `--practice-examples` only on the training learner. A reviewed comparison file names two intervals of the agent's own recorded play, their lengths and the preferred outcome. The learner uses its visual scorer to label new matched attempts, trains the shared controller on the pads and holds actually received, and writes the admitted pairs and cursor position. The scorer abstains on unsupported comparisons. A learned world-model head can be trained on the effects of a full pad for variable durations with `--wm-horizon 15`. Its short-horizon accuracy is recorded in R873.

The [frozen exam command](../runs/lab/One-continuation/20261121/exam.sh) runs the weights from power-on for 20 minutes per body at 10 Hz. It makes a private working copy of the original one-star save. Score each body with `scripts/summit.py --exam --initial-save ORIGINAL_SAVE RUN`. The reader distinguishes the King's saved star from a different pickup and identifies ambiguous pickups for film inspection. The host runs one real-time exam at a time. Lock-step training performance is diagnostic.

Keep recordings, saves, checkpoints and ledgers. The [dated history](ONE-HISTORY.md) preserves earlier measurements and launch instructions, including experiments whose code has since been retired.
