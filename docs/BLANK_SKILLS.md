# From a blank save to a reusable skill

**The first paired trial showed no gain.** Each player got inside only once, following a death and
a native respawn. These are unpaced practice starts on the same eight training seeds. No game state
was placed or restored. The game controller is local and received no choices from a coding agent.

| First trial | Skills enabled | Skills withheld |
| --- | ---: | ---: |
| Blank launches | 8 | 8 |
| Reached play | 6 | 7 |
| Castle before first death | 0 | 0 |
| Castle after a death | 1 | 1 |
| Course entered | 0 | 0 |
| Star retained | 0 | 0 |

The [paired recording](../runs/lab/stars/blank01/round-0005/lead/Star%20campaign%20-%2005a%20-%20all%2016%20starts%20at%2010x.mp4)
uses one full frame per second at 10× playback. The [two entries](../runs/lab/stars/blank01/round-0005/lead/Star%20campaign%20-%2005b%20-%20castle%20entries%20after%20respawn%20at%201x.mp4)
show different seeds aligned near respawn, with the actual 10 Hz player input below the larger image.

## What the player used

The manual parser preserves the whole request and sentence boundaries. A local language prior can
assign roles to the original clauses. It cannot write new ones. The field worker used a frozen visual
and motor backbone, learned an embedding from its own play, and clustered persistent visual differences.
The planner estimates which effects could make later effects available. Its value comes from a
manual-conditioned estimate and exploration. Its action advantage is an observational estimate,
susceptible to confounding by prior actions. A recurrent policy tries to reach a predicted observation
using the current image. Attempts affect the next plan. The disabled comparison runs the same base.

The [trial manifest](../runs/lab/stars/blank01/round-0005/field/evidence/lock_r5_stage0.json)
pins the first field player. Of 675 initiations, 385 were abandoned, 233 stopped on a perceived mode
change, 55 matched a difference cluster and two were still open at cutoff. Only nine matches changed
to the predicted context. [Those frames](../runs/lab/stars/blank01/round-0005/lead/target.jpg)
show ordinary movement or camera changes. No such match verifies a useful skill. Near the entrance
the observer often classified the game as outside active play. A separate alternative policy failed
the goal and view sensitivity checks and was excluded.

## What the player discovered after the trial

A separate, retrospective test used 1 Hz DINOv3 features. For each start, find the largest sustained
shift away from the old visual memory over adjacent time windows. Keep an interval only when each
half recognizes the other better on average than the old memory does. This gave one candidate across
the eight starts. The strongest raw novelty score alone had selected a different start in water.

[Candidate intervals](../runs/lab/stars/blank01/round-0005/lead/boundaries/proposals.jpg)
show the detected interval beginning shortly before the lobby appeared. It includes paused views.
The frozen comparison of visual exemplars fired on 128 of 480 sampled frames in a different start
which also entered, and on zero frames in the other seven control starts. This is an exploratory
finding. We had seen both recordings before the analysis. An earlier linear readout overcalled
new scenes, and its logistic replacement responded mostly to a carpet close-up. No replayed
control sequences are stored by the visual memory.

Reproduce the visual test from the repository root using the local model cache, writing to a new directory.

```bash
base=runs/lab/stars/blank01
trial=$base/round-0005/field/evidence
out=$(mktemp -d)
python -m scripts.discovery_replay --device cuda:1 --fit-history "$base/round-0001/field/evidence" \
  "$trial/r5_s0_skill_enabled" "$out/memory.pt"
python -m scripts.discovery_replay --device cuda:1 --score-model "$out/memory.pt" \
  "$trial/r5_s0_skill_withheld" "$out/recognition.npz"
```

The ten Round 1 archives use only slots 0 through 7 for fitting. The prior exploratory spatial
probe included an excluded batch and was discarded. The corrected diagnostic is separate.
The [planner correction](../runs/lab/stars/blank01/round-0005/lead/amendment.md) records a floating
point fix after two preliminary specialist manifests and before field collection. Both versions
and the independent amendments remain on disk.

A new skill requires a later self-selected invocation from an unfamiliar approach, its predicted
physical effect, and access to an opportunity the player with that skill disabled could not reach.
An award additionally needs visible acquisition, persistence and ordinary reboot. A competence
claim requires frozen, paced play with new seeds, latency, retention and all-start denominators.

## Subsequent paired practice

The updated player used the first enabled batch as additional training experience. The next comparison
used five other practice seeds with three policy draws each. It combined the new training, a change to
the predicted target and a change to the relative weight of option scores. It cannot isolate the effect
of any individual change. [Review all 15 pairs](../runs/lab/stars/blank01/round-0005/lead/Star%20campaign%20-%2005c%20-%20all%2015%20reuse%20pairs%20at%2010x.mp4).

| Later trial | Skills enabled | Skills withheld |
| --- | ---: | ---: |
| Blank launches | 15 | 15 |
| Reached play | 13 | 14 |
| Castle before first death | 0 | 0 |
| Castle after a death | 0 | 1 |
| Course entered | 0 | 0 |
| Star retained | 0 | 0 |

The learned player matched 494 visual effects in 1,650 completed attempts. Ten attempts remained
open. Its four most frequent target contexts all represented water scenes. No evidence links those
matches to an increased chance of access. This version is ineligible for promotion.

The separate frozen visual memory used the same positive-margin rule as in the initial analysis.
It flagged 113 frames in the one control start that entered, none across the other 29 starts.
[All flagged frames](../runs/lab/stars/blank01/round-0005/lead/boundaries/all_hits.jpg)
include a doorway before the transition, menus inside and the adjacent hall. This is evidence of
recognition in one episode. It cannot establish a precise room classifier or a general skill.

The mask for learning from uninterrupted action windows rejected both death and entrance fades.
It [removed all windows spanning access](../runs/lab/stars/blank01/round-0005/lead/boundaries/gap.jpg).
A new offline step identifies the last available old view and first available new view by splitting
the earlier observations where the cumulative similarity margin reaches its minimum. The recognizer
uses the later half of the discovery as reference. Memories carry only visual embeddings.
This preserves the two observations for later investigation without making a causal claim about
the gap. A post-hoc readout matched two control approaches, only one of which led inside.
[Watch the two control starts with offline readouts](../runs/lab/stars/blank01/round-0005/lead/Star%20campaign%20-%2005d%20-%20two%20approaches%20-%20offline%20visual%20memory%20at%204x.mp4).
The reader was absent from both players. A useful next experiment must give the learner the opportunity
to act on the distinction, retry after a mismatch and demonstrate access on new play.

The [next offline representation study](../runs/lab/stars/blank01/round-0005/field/evidence/stage3_protected_model/protected_rep_report.json)
allocated separate capacity to the approach and the destination. Across 6,001 training windows,
the graph had zero incoming transitions from other contexts to either. The learner needs a way to
test a possible link while keeping resets and interruptions out of motor training. No larger repeat
of the failed comparison was recommended.

## Follow-up with explicit visual memory

In the [13-pair exploratory test](../runs/lab/stars/blank01/round-0005/lead/Star%20campaign%20-%2005e%20-%20memory%20test%20-%2013%20practice%20pairs%20at%2010x.mp4),
the field player assigned two discovered contexts fixed bonuses above the other contexts.
That compromises the test of autonomous goal selection. The result is excluded from promotion.
The enabled player reached play on 11/13 starts and the disabled player on 12/13. Both entered
only on practice seed 25359, a training seed, after a death. Neither entered a course or earned a star.

[Compare both entries with player inputs at 1×](../runs/lab/stars/blank01/round-0005/lead/Star%20campaign%20-%2005f%20-%20same%20seed%20and%20both%20players%20at%201x.mp4).
During the approach, the option targeting the new scene ran from tick 5468 until 5472. It stopped
on a perceived mode change and the base player continued. Entry happened several seconds later.
The offline memory also fired on one separate exterior frame in the control arm.

Future studies must show that reordering stored contexts preserves the choice of destination.
The separate experimental selector in `592f3a08:couch/brain/transition_inquiry.py` ranks observed
hypotheses by the estimated chance of reaching the precursor, what the outcome could enable
under the request and expected information gain. Unit tests cover reordering, missing support and
failure feedback. This selector was absent from the trials above.

## Round 7 gameplay

The [independent first read](../runs/lab/stars/blank01/round-0007/audit/evidence/first_read.md)
found one entry the field report missed. In [the recording](../runs/lab/stars/blank01/round-0007/audit/evidence/first_read_sheets/detail_pilot_joint_s7_4100_4790.jpg),
Mario drowned, respawned on the bridge, then entered the lobby. Across the 72 comparison starts
(24 per arm), no player entered before dying or earned a star. The six training starts were separate.
