# One on SM64

The persistent save holds one of 120 stars, Behind Chain Chomp's Gate. On November 18 One was rebuilt around a learned
exploration signal and everything the live path no longer reached was deleted (10,620 lines). No new star. No run is active:
live5 was stopped by the owner at 11:20. Every offline gate, with its rule written before scoring, is in
[RULE.txt](../runs/lab/One-explore/20261118/RULE.txt); results are R709-R713 in the ledger.

**Read first: the rewrite dropped g6's recurrent memory** (the old play loop added `mem_tick` output to the state before the
policy). live1-live4 therefore learned from a crippled policy; their reward observations hold, their learning numbers do not.
Restored in commit c3540220 and checked exact against the old code (`runs/lab/One-explore/20261118/mem_equiv.py`). Corrected
frozen parent, lockstep, 48.4 body-hours (`exam3`): 309 barred-wall visits, 57 past (18.4 percent), 10 on to the slope,
nearest 4,931 units from King Bob-omb, 6.2 course visits a body-hour. The memoryless parent passed 0 of 7.

live5 (the only run on the corrected actor: new places, zero pay at typical places, gamma 0.999, learned switch; 30 minutes,
checkpoint `live5/learn/net.pt`) drifted toward nearby rare corners of the castle grounds (share 24 -> 37 percent) and its
wall time fell; it was never examined. Its tapes are still in `/dev/shm/one_live5`.

## Why the old learner stopped improving

It was paid only by coin, star, death and damage counts, so more play made it safer, not further: eight hours of training on
November 18 cut course entries from 61 to 40 per 24 starts. At the barred gate in Bob-omb Battlefield a pass earns -0.001 in
the next 60 s against -0.157 for a push-and-return, an edge lost in the noise of a -1 death.

## What was measured on November 18 (held-out g6 frozen play; telemetry only as the yardstick)

- Visual novelty fails: it pays the way back 0.91-0.95 times the way in and wall pushing or camera turning 0.76 times.
- Reach, a learned step metric on the trunk state (push random state pairs apart, keep consecutive frames within one step),
  paid by distance from the life's start, passes three items (gate passes 5x push-and-return, way in 23x way back, still
  0.27x). Live (live1, live2) it was farmed: the policy re-entered the course every life (a third of the pay lands right after
  a level change). Frozen exam of live2: course entries 7.7 against 3.2 a body-hour for the parent, wall visits 18 against 7,
  passes 1 against 0, deaths in the course 22 against 4 (lockstep, 4.7 body-hours an arm).
- The trunk state carries slow context (time features, HUD counts, history): the same spot drifts from 1.05 to 6.15 steps
  between 3 s and 400 s apart, and live policies learned to turn the camera, which any step metric pays as new views. A
  per-frame input cuts the drift; holding the trunk's scalar input constant makes it worse. A camera-invariant notion of place
  is unsolved.
- Paying new places (more than one second of reach from every place of the life) scaled by lifelong rarity with zero pay at
  typical places moves pay to the frontier: per tick past the wall 0.31 of the course-entry rate, against 0.01 for distance
  from start. With rarity floored at one instead (live3) the policy drifted to the open castle grounds in 20 minutes.
- Training the trunk with a latent world-model loss (6,000 steps) did not beat the frozen trunk on held-out token prediction.

## The learner

Frames go through the frozen DINOv3 encoder and the frozen causal trunk (trunk hash 50e2da7c74d7, g6's). The policy head
samples a pad and, each tick, whether to keep the last pad or choose a new one (a learned switch, started at the old fixed
quarter). Actors write states, pads, behaviour probabilities and rewards to tapes in `/dev/shm`, keep frame tokens of lives
that set a record or take a star, and reload published heads every 30 s. The learner trains policy and critic by V-trace with
advantages scaled to unit spread, self-imitation of the 32 best lives and a KL to its starting policy. Critic and policy also
see the life's reach state. Rewards: +0.1 a coin, +50 a star, -1 a death, -0.2 a lost health wedge, plus reach pay.
[Network](../couch/agent/one.py) · [Actors, exams and learner](../scripts/one.py) · [Surgery](../scripts/one_surgery.py)

## Running One

Last learning run (live5, stopped):
[live5/launch.sh](../runs/lab/One-explore/20261118/live5/launch.sh). Frozen exams: `runs/lab/One-explore/20261118/exam.sh <out>
<minutes> <rt> <envs> <device> <gpus> name=ckpt ...`, then `scripts/summit.py <out>/<name>` (distinct course visits, the wall,
the slope, distance to King Bob-omb). Exam rule: [EXAM_RULE.txt](../runs/lab/One-explore/20261118/EXAM_RULE.txt).

```bash
~/venvs/gpu/bin/python scripts/one_surgery.py --start <parent> --end <checkpoint> --tapes /dev/shm/<pool>/* \
  --reach-init runs/lab/One-explore/20261118/psi_gated.pt --out <json>
```

The append-only ledgers and prior evidence live under `lab/` and `runs/`. The previous state document is in git at commit
9e5a3507.
