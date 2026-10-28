---
id: Q3-squirrel-credit
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Training the critic also on real remembered trajectories (lambda-returns from the real sensed deaths and arrivals, weight 0.3, DreamerV3's replay value loss) carries credit far enough back along the agent's own stored play that, from power-on, the squirrel heads for the castle and the next scenes - its value rises 15 and 30 s before held-out arrivals, its live bodies close on the castle door, and in frozen real-time play it reaches deeper stages than R155's parent, while the pooled-reward twin does not.
falsifier: Any of - after 12000 more offline updates the held-out value 15 s (lag 150) before arrivals is not above the random-moment value; in live lock-step play the median evaluator distance to the castle door after 10 minutes is not at least 1000 units below the spawn's 7535; in the frozen reads (8 bodies x 15 min from power-on, seed 9001 for every player, telemetry scored only by the evaluator) the final learner reaches the castle or a deeper stage in no more bodies than R155's parent. 8 bodies per player is a first look, not a sized verdict.
primary: Frozen reads scored by scripts/ladder.py (bodies reaching castle, painting room, Bob-omb Battlefield within 15 min; seconds to first reach; deaths per minute alive); live door distance by the evaluator; held-out surgery value by lag (0, 5, 20, 80, 150, 300 ticks) before arrivals and deaths. Instrument only.
base_rate_source: R156
base_rate: 0
effect: R156 without route or replay value moved the median door distance 7535 -> 7592 in 3 live minutes with 0 arrivals.
exposure_body_hours_per_arm: 0
p_success: 0.2
codex_budget_pct: 0
max_hours: 2
stop: The 2 h cap; earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: squirrel S resumed from R155's parent, 12000 more offline updates with the replay value loss, then 30 live minutes (16 lock-step bodies on GPU 2, goals off, planning 32 x 10 with disagreement penalty 0.05, learning on), cuda:0
  - name: control
    what: the pooled-reward twin resumed from its R155 parent, identical schedule, cuda:1
  - name: capacity
    what: squirrel M resumed from its R155 parent, identical schedule, cuda:2
  - name: frozen
    baseline: squirrel_parent_s
    what: R155's learn parent, read frozen beside learn's offline-extended checkpoint, learn's final and the twin's final
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  W=/home/yezus/agent/runs/lab/Q3-squirrel-whole/20261027-211602
  P="--offline 12000 --old 0.5 --focus 0.25 --surgery-every 2000 --batch 16 --ratio 32 --envs 16 --gpus 2 --minutes 30 --restart-every 30 --marks 2,5 --seed 31 --labels $L --plan 32 --kappa 0.05 --repval 0.3 --goals 0"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $P --ckpt $W/learn/parent.pt --device cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $P --ckpt $W/twin/parent.pt --shuffle 1 --device cuda:1 > ../twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn_m $P --ckpt $W/learn_m/parent.pt --size M --device cuda:2 > ../learn_m.log 2>&1 &
  wait
  Q="--rt 1 --frozen 1 --envs 8 --minutes 15 --gpus 2 --seed 9001 --labels $L --archive 0 --goals 0"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_r155 $Q --ckpt $W/learn/parent.pt --device cuda:0 > ../read_r155.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_dream $Q --ckpt ../learn/parent.pt --device cuda:0 > ../read_dream.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_learn $Q --ckpt ../learn/learner.pt --device cuda:1 > ../read_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_twin $Q --ckpt ../twin/learner.pt --device cuda:1 > ../read_twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_learn_m $Q --ckpt ../learn_m/learner.pt --size M --device cuda:2 > ../read_learn_m.log 2>&1 &
  wait
  for k in r155 dream learn twin learn_m; do ~/venvs/gpu/bin/python scripts/ladder.py ../read_$k --hours wall --out ../ladder_$k.json --sheet ../sheet_$k.jpg > ../ladder_$k.log 2>&1 || true; done
---

**Why.** R156: the complete loop's bodies wandered the castle grounds (0 arrivals) because nothing pulled them toward the door:
goals were single arrival states 30-60 s away, outside the controller's 0.4-4.8 s hindsight range, and the critic's value ramps
spanned only the last 10-15 s before an arrival (imagined rollouts of 1.5 s). Route memory was built and then checked offline
before any run: a body cannot localise on another life's route with the current reachability head (median lost share 1.0,
progress-time correlation 0.06-0.23 at depths 1-3), so routes stay off. Credit back in time comes instead from the critic trained
on the real remembered trajectories with their real later rewards, 64 real steps per sequence with bootstrapping, which the
held-out surgery tracks at 15 and 30 s.

Everything else as in Q3-squirrel-play (R156) and Q3-squirrel-whole (R155): own-sense rewards only, telemetry for the evaluator
only, no thinker, no restores, no placement, no human data.
