# R153: retained lifetime, updated goal choice, native pad

Run: `runs/lab/Q3-goal-claude-resume/20261027-190102`, committed launch
`dcbd59438dce`. Full machine-readable reconstruction is in that run's
`reviewer_live_trace.json`, `reviewer_final.json`, and `reviewer_provider.json`.
This is a provider and persistence instrument, not evidence of better gameplay.

The source is R144's completed 27-row goal state in the original point-learning
lifetime. The original canonical checkpoint was retained before installation.
Source, middle, and final ticks are 94209, 95409, and 96609. All old navigation
weights, optimizer, 70,879 replay rows, pointer/config state, and original word
table prefix remain exact. Goal state advances from 27 rows / 27 fitted to
41 / 27 / 14 pending, then 54 / 43 / 11 pending. Both regression columns and the
resumed choices, batch permutation, and final RNG state reconstruct exactly.

One actual new stored row is attempt 753682, body 3. Its issued alternatives were
“walk up the sand path toward the small stone fountain-like object on the right”
and “run across the grass toward the tree ahead to look around the courtyard.”
The agent chose candidate 0 with propensity 0.875. Its own bounded clip contains
the exact frames at ticks 94463, 94510, and 94543. The thinker reported unchanged
objective progress, so the admitted outcome is 0. This is the first row in the
new 16-row batch, whose indices are 27 through 42. All 16 new outcomes are zero;
the original two negative outcomes remain. This update changes the regression's
response to previously learned avoidance; it supplies no positive winning label.

An actual later choice exposes that update's effect on identical input:

| Attempt 763301, body 3 | Source, 27 fitted | Updated, 43 fitted |
| --- | ---: | ---: |
| Candidate 0 score | -0.0299933512 | -0.0997285372 |
| Candidate 1 score | 0.0156364566 | -0.0180609031 |
| Candidate 2 score | 0.0510070305 | 0.0118165713 |
| Greedy choice, including the fixed +0.1 prior on candidate 0 | 0 | 2 |

The current context is reconstructed from the recorded pixel encoder tokens at
selection tick 96349. The request was issued at tick 96159. Candidate 0 proposes
running up the grass slope toward purple flowers; candidate 2 proposes walking
along the sandy shore toward the bottom of the screen. The actual randomized
selection is candidate 2. This comparison keeps context, alternatives, prior,
and pointer fixed; only the retained goal weights differ.

At tick 96353 the selected goal reaches the pointer as “sandy shore at bottom,”
with image target `[298.9, 200.2]`. The planner chooses pad
`[14,0,0,0,0,0,0,0,0]`. The store records that exact pad sent at tick 96354. Native
controller interval 96355 records 33,047,979 ns on the previous pad followed by
66,953,234 ns on the new pad. Thus the changed choice reaches the actual game;
attempt 763301 has no completed outcome before shutdown and proves no benefit.

The first leg explicitly selects Claude/haiku. The second omits provider/model
flags and inherits both from the checkpoint. All 64 responses identify actual
Haiku 5.5, with zero transport errors; 31 responses occur after resume. Across
both legs, 54 choices yield 39 grades: 27 unchanged and 12 unknown. There are no
objective-completion claims or stars. No failed replay-probe labels are fitted.

Limitations: 157 of 160 in-range retained clip images match their recorded tick
exactly. Three shutdown clips carry the known one-tick endpoint discrepancy;
all are reset-censored and none enters fitting. Only first-minute timing
percentiles are emitted: capture p99 at most 50.85 ms, maximum 108.39 ms, and
fleet p99 at most 54.41 ms. Second-minute percentiles are absent. This instrument
does not validate objective sensing, useful goal preference, or learning speed.
