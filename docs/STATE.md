# One on SM64

The persistent save holds one of 120 stars, Behind Chain Chomp's Gate. On November 18 One was rebuilt around one new
signal, reach, and everything the live path no longer reached was deleted (10,620 lines). The first learning run with
reach (live1) started at 07:57 on November 18. [Offline gate and its rule](../runs/lab/One-explore/20261118/RULE.txt)

## Why the old learner stopped improving

The live learner was paid only by coin, star, death and damage counts. Nothing paid it for reaching ground it had not
reached, so with more play it learned to stay safe: on November 18 eight hours of training cut course entries from 61 to
40 per 24 starts and raised blocked pushing from 27.8 to 30.6 percent. At the barred gate in Bob-omb Battlefield, a pass
earns -0.001 in the next 60 s and a push-and-return -0.157 (passers die less), an edge lost in the noise of a -1 death.
[Gate pay](../runs/lab/One-explore/20261118/gate_pay.json)

Visual novelty does not fix it. On held-out frozen play, NGU-style novelty on the trunk state, or on a temporally
contrastive projection, pays the way back over known ground 0.91-0.95 times the way in and pays pushing a wall or turning
the camera 0.76 times the way in, because a new view of the same place looks as new as a new place. [Scores](../runs/lab/One-explore/20261118/gate.json)

## Reach

A reach head maps the trunk state to 64 numbers whose distance counts steps: it is trained (quasimetric objective) to push
random pairs of states apart while consecutive states stay within one step. An actor is paid for every learned step it gets
beyond the farthest point of the current life, measured from the life's first frame. Walking back, pushing a wall and
spinning the camera do not move that maximum. On held-out frozen play it pays the way in 23 times the way back (interval
20.5-25.9), passing visits at the barred gate 5 times push-and-return visits, and still pushing 0.27 times the way in.
Nothing in it names a game, place or object, and it uses no telemetry. [Scores](../runs/lab/One-explore/20261118/gate2.json)

## The learner

Frames go through the frozen DINOv3 encoder and the frozen causal trunk (states shared since November 16, trunk hash
50e2da7c74d7). Actors play with sticky actions (a fresh pad on a quarter of ticks), write states, pads, behaviour
probabilities and rewards to tapes in `/dev/shm`, and reload published heads every 30 s. The learner trains the policy,
critic and reach heads by V-trace, self-imitation of the 32 best lives and a small KL to the starting policy, and publishes
them. Rewards: +0.1 a coin, +50 a star, -1 a death, -0.2 a lost health wedge, +0.02 a learned step of reach. The new network
reproduces g6's states and policy logits exactly. [Network](../couch/agent/one.py) · [Actors, exams and learner](../scripts/one.py)

## Running One

Learning run (three actors and a learner): [live1/launch.sh](../runs/lab/One-explore/20261118/live1/launch.sh). Frozen exam
in real time:

```bash
out=runs/lab/One-explore/exam-$(date +%H%M); mkdir -p $out; cp runs/core/saves/lineage/sm64_save_file.bin $out/start.sav
~/venvs/gpu/bin/python scripts/one.py --run $out/play --ckpt <checkpoint> --reach-init runs/lab/One-explore/20261118/psi_init.pt \
  --frozen 1 --rt 1 --envs 8 --minutes 25 --device cuda:0 --gpus 0 --lineage $out/start.sav
~/venvs/gpu/bin/python scripts/summit.py $out/play
~/venvs/gpu/bin/python scripts/one_surgery.py --start <parent> --end <checkpoint> --tapes /dev/shm/<pool>/* --reach-init runs/lab/One-explore/20261118/psi_init.pt --out <json>
```

The append-only ledgers and prior evidence live under `lab/` and `runs/`. The previous state document is in git at commit
9e5a3507.
