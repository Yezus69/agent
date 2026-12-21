# Learning which action works in an unfamiliar place

Imagine a family asking for French omelettes in a kitchen the robot has never seen. The request persists when it opens the fridge. Six eggs in the plan can become two eggs in the actual carton. The robot needs to remember the discrepancy, ask before changing the meal, work out what the unfamiliar stove controls do and verify that the intended pan changes temperature. The relevant measure is whether finding out something about this house improves what it does next, with mistakes and time spent inspecting counted.

This experiment isolates one of those abilities. A local player knows a small set of desired outcomes. The assignment of physical controls to functions changes across starts. Can the player discover what works, retain that discovery, and reuse it when the request changes?

## Why the new lineage starts blank

In the [previous training pool](../runs/lab/situated/20261220/travel/joint4/evidence/study3_vision/train_summary.json), 112 of 191 episodes came from [assisted histories](../runs/lab/situated/20261220/resources/design.md). They repeated 14 earlier command sequences eight times each. The recent player issued its own controls, and none of the 494 entire command histories exactly matched those sequences. That comparison cannot establish independent skill discovery. The prior controller had no explicit request input either.

The separate [blank-start study](../runs/lab/independent/20261220/protocol.md) uses ordinary SM64 power-ons, no saved file, no inherited controller or action history, no placement and no manual gameplay. A random probe draws a stick position or one legal button, including release. No button has a special meaning in the learner. The trainer verifies all commands against the probe generator and verifies their transmission, including the hash of every downsampled pre-action image. It only accepts the three exploration batches. It never reads subsequent trials, grading files or game telemetry.

## What the player learns

1. A frozen, local SigLIP2 image-text model assigns one of six coarse visual descriptions to the player's exploration images. It sees no controls. It could carry prior knowledge of the game. This is a general pretrained visual prior, and its training corpus has not been audited for SM64.
2. A small convolutional observer trained from random initialization learns those labels. The learner estimates distributions of subsequent observations from randomized motor experiments, conditioned on the starting observation, the choice and whether the same control was repeated. It pools one observation of prior mass within the current situation to handle rare effects.
3. At power-on the player is uncertain about what each button will do. After an intervention, it updates the possible meanings of just that button by the likelihood of what actually appeared. This is per-episode Bayesian inference over a learned transition table. It is an approximation that treats the buttons independently.
4. A request specifies a target visual class. The agent estimates the chance of producing it for each available action, samples plausible successes, and chooses among them using the exploration prior. If no action looks successful in that draw, it explores. Only the buttons are remapped. The stick remains unchanged. A new command lasts four 10 Hz ticks. The actor has no seed, game clock, solution program, file identity, target position or true button map.

The evaluator issues requests after two minutes of self-directed random exploration. It asks for active play or the pause overlay for ten seconds each. These are two structured requests. There is no free-form language planner. The exploratory period, menu failures and all missed requests count. The player receives no SigLIP, human or coding-agent feedback during evaluation. Reviewers classify shuffled screenshots after the run as active play with the player and HUD visible, visible pause overlay, or neither. They see neither the target nor the condition. The score concerns the state at the request endpoint, not time continuously in that state. Success on two consecutive requests of opposite types is the primary measure.

## Records

The 39 exploration starts used 93,600 commands. The [practice comparison](../runs/lab/independent/20261220/comparison.md) used 16 other starts per condition and 192,000 commands. All 16 sets of five trajectories had identical controls and observations through the common exploration prefix. Offline re-execution reproduced every player request. The adaptive model completed both requests in 56/96 pairs, compared with 17/96 for the memory-disabled controller, 15/96 for black images, 0/96 for the opposite request and 17/96 for continued random exploration. Five of the sixteen starts completed zero pairs with the adaptive controller. The counts include these failures. [Practice scores](../runs/lab/independent/20261220/scores.json) and [command checks](../runs/lab/independent/20261220/check.json) are diagnostics.

The [paced protocol](../runs/lab/independent/20261220/paced.md) uses the same frozen weights, new motor draws, fresh starts, new assignments and randomized request order within each pair. The original-layout check measures the same narrow skill. It cannot establish retention of star collection. The six pairs on a start share one evolving memory, so treat starts as the unit of replication.

## Results on unseen real-time starts

| Controls | Adaptive, both requests correct | Same weights, memory disabled | Starts ahead / tied / behind |
| --- | ---: | ---: | ---: |
| Unfamiliar | 35/72 | 15/72 | 6 / 6 / 0 |
| Original | 17/36 | 8/36 | 4 / 2 / 0 |

[Blinded scores](../runs/lab/independent/20261220/paced/visual_scores.json) include all starts. Five of twelve unfamiliar starts had no successful pair for either player. Dropping the single best difference leaves a 15-pair advantage on the other eleven starts. A two-sided sign flip over the paired differences by start gives 0.03125 on unfamiliar controls. Six starts had nonzero differences. The original-layout check is small and does not establish equivalence or retention of earlier game skills. The memory-disabled control uses the same observation network and pooled prior over buttons. This comparison does not address an expert told the wiring or an agent with a stronger exploration strategy.

The [wire audit](../runs/lab/independent/20261220/paced/delivery.json) verified 86,400 of 86,400 submissions over four minutes each on 36 power-ons. Zero late controller intervals, dropped frames, or missed native deadlines. Capture to send was 15.51 ms median, 19.88 ms p95 and 56.20 ms maximum. Capture to first native application was 32.58 ms p95. The bridge's missed_actions field includes the two native frames without a fresh packet per 10 Hz input. All 86,364 interior commands lasted exactly three native frames. The agent submits at 10 Hz and chooses a new command every four ticks (2.5 Hz).

**The strict all-checks flag is false.** The original check required zero values in all counters and bit-identical early pictures. Commands matched in all 18 pairs before the requests. There were 20 unequal pairs of screen samples out of 21,618 before and including the first request, across 10 starts. The pictures exactly at the first request all matched. [Reconstructing the commands](../runs/lab/independent/20261220/paced/reconstruction.json) using each player's recorded observations reproduced every output. Exchanging the two players' pre-request pictures changed zero commands, with subsequent observations fixed. This sensitivity check does not erase the image mismatch. The results concern a narrow reversible skill, with no star or general gameplay claim.

[One-minute comparison](../runs/lab/independent/20261220/paced/How%20the%20player%20learns%20unfamiliar%20controls.mp4) includes a success and a failure from the same start and a standard-layout example. [Full first start](../runs/lab/independent/20261220/paced/Unfamiliar%20controls%20-%20full%20first%20start.mp4) includes exploration. Neither film supplied training labels.

## Reproduction

The workspace archive under `runs/lab/independent/20261220` contains protocols, the model, the original collection and grounding scripts, command and image hashes, shuffled grade sheets, movies and the saved checks. The corresponding reusable stages are `scripts.prepare_effects` (explore and describe), `scripts.learn_consequences`, `scripts.effect_practice`, `scripts.effect_realtime`, `scripts.effect_delivery` and `scripts.effect_grading`. The two runs used separately reserved raw practice seeds and real-time IDs. Preserve all allocations and use a new study with new seeds for further experiments. The original experiment signatures are in `comparison.lock.json` and `paced/lock.json`.

To connect this to longer tasks, the learner will have to choose when gathering evidence is worth the cost and which intermediate outcomes serve a persistent request. Here a fixed two-minute exploration budget and an externally supplied sequence of two kinds of outcome stand in for those abilities.
