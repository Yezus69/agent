# State (core, 2026-10-27 night, squirrel learner)

Read AGENTS.md and lab/QUESTION.md. Q3 remains proposed (unratified); only instrument cards run without the owner's
override. No learned policy has a recorded star.

## Owner request (10-27 evening)

- A judge-free "superlearner" on the common thread of biological learning: prediction of the consequences of one's own
  actions, inborn general drives (pain, progress), curiosity, replay of memories, credit back in time. Extreme sample
  efficiency, every learning signal traced, surgery on the models at every run, the whole system built before it runs, GPUs
  used fully. The deliverable is a better Mario in frozen play from power-on, not a loss curve.
- He agreed with world model, curiosity and pain; rejected random babble plus curiosity as the path to stars.

## The squirrel learner (couch/agent/squirrel.py, scripts/squirrel.py, couch/agent/surgery.py)

- Tokens: DINOv3 patches through the stores' own PCA-64 (runs/n5/start.pt), 15 x 20 x 64 int8, live and stored alike.
- World model: RSSM (deter 512 S / 1024 M, 32 x 32 stochastic), token decoder, reward head (two-hot), separate action pathway,
  own-command loss (executed 8-tick pad sequence must beat 4 swapped ones), reachability head (temporal-distance classes).
- Rewards: only the declared own-sense rule (scripts/senses.py own() offline, couch/agent/climb.Sense live, c 0.1252): -1 at a
  sensed death's fade end, +1 at a sensed arrival in a scene new to the life; plus 0.02 x ensemble disagreement (curiosity).
- Learning: imagination actor-critic (horizon 15, lambda 0.95, gamma 0.997) from remembered moments, hindsight goals 4-48 ticks
  ahead, replay value loss on real trajectories (weight 0.3), event-prioritised replay (25 percent of stored sequences around a
  sensed event), half of each live batch from the 740 stored body-h (13 clean stores, every fifth body held out for surgery).
- Acting: 32 imagined futures x 10 ticks per body per tick, best first press, penalty 0.05 x normalised disagreement.
- Goal memory with routes exists (scripts/squirrel.py Goals) but stays off: a body cannot localise on another life's route with
  the current reachability head (offline check: lost share 1.0, progress-time correlation 0.06-0.23).
- The twin draws reward targets from a pool independent of its batch (within-batch shuffling leaked event context, R154).
- Surgery (held-out bodies): dead/saturated units, z-class use, action-effect KL, own-command accuracy, reachability rank,
  goal following in imagination, reward AUCs, critic value by lag before arrivals/deaths, imagined-token MSE vs copy-last.

## Results tonight

- R154 PP[instrument]: from stored play alone in 10 min, death/arrival AUC 0.995/0.998 and value rising before arrivals, but the
  pads were unused (KL 0.028) because the stored pads were held in 2 s chunks.
- R155 BR: own-command loss fixed the pads (own_command_acc 0.61, KL 0.40, goal following 35 vs 53); live phase crashed on a
  missing import (fixed; a fake-game live-loop test now covers it).
- R156 VN[instrument]: live bodies wandered the grounds, 0 arrivals in 0.8 body-h/arm: no pull toward the door beyond the last
  10-15 s; live learning removed the learner's camera spam within 3 minutes.
- Running: Q3-squirrel-credit (runs/lab/Q3-squirrel-credit/20261027-214102): replay value loss, 12000 more offline updates, 30
  live minutes, then frozen real-time reads from power-on (R155 parent, dreamed-longer, final, twin, M), scored by ladder.py.
  At +2000 updates the held-out value is above random 2 and 8 s before arrivals (was below at 2 s).

## Next

- If the frozen reads show deeper stages than the parent: a sustained learning card (needs the owner's override or Q3 ratified).
- Cross-life localisation (observation-based reachability or place features) before routes; the thinker as goal proposer once
  goals are followable in real play.
- Baselines added: squirrel_parent_s, squirrel_birth_s (lab/baselines.json).
