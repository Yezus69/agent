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
