---
id: Q3-squirrel-exact
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: When the critic learns from the exact discounted return of the agent's own later sensed outcomes on every remembered tick (no lambda shortcut, 60 s and more of credit), outcomes are scored on their own advantage scale (not divided by the hindsight-goal returns' spread), and self-imitation weights each remembered press by how much it raised that critic's value over the next seconds, the frozen squirrel walks from power-on into the castle in more bodies than its shuffled-outcome twin trained identically from the same parent.
falsifier: In frozen lock-step reads from power-on (16 bodies x 3 game-minutes, seed 9001, evaluator telemetry only), learn's last checkpoint reaches the castle before its first death in at most 2 more bodies than the twin's last checkpoint, or the held-out critic value 30 s before sensed arrivals is not above its value on random held-out ticks.
primary: Bodies (of 16) inside the castle before their first death within 3 game-minutes from power-on, frozen lock-step read of each arm's last checkpoint; beside it the door stage, the evaluator's share of grounds ticks spent in water, deaths, and contact sheets. Held-out surgery (value, return label and advantage by lag up to 60 s before sensed arrivals and deaths) as diagnostic. Instrument only.
base_rate_source: R159
base_rate: 0
effect: R159 (real time, 8 bodies x 10 min) learn-S castle 0/8, twin 1/8, door stage 2/8 and 5/8; this card reads lock-step and also re-reads the R159 parent and the untrained copy in the same protocol.
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 1.5
stop: The cap; earlier for a crash, NaN losses, or (protocol 4) a broken instrument in the first window (critic value 30 s before held-out arrivals not above random at 2000 updates while the return labels are, or a read that does not run).
arms:
  - name: learn
    what: squirrel S, world model from the R159 learn parent (squirrel_imitate_s), reward head, critic and actor re-initialised; 8000 offline updates on the 13 clean stores with exact returns for the critic, separate outcome / curiosity / goal advantage scales and critic-advantage-weighted self-imitation; two lineages (seeds 41, 42) on cuda:0
  - name: control
    what: the twin, identical except that reward-head targets and exact-return targets are drawn from independent pools prefilled from random stored ticks, imagined outcome rewards are permuted, and its replay focus windows sit at outcome-blind positions (each body's true event rows shifted by a random offset; R160); two lineages (seeds 41, 42) on cuda:1
  - name: frozen
    baseline: squirrel_imitate_s
    what: the R159 parent read in the same lock-step protocol; also the untrained copy (squirrel_birth_s)
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-imitate/20261027-221409/learn/parent.pt
  B=/home/yezus/agent/runs/lab/Q3-squirrel-whole/20261027-211602/learn/birth.pt
  A="--offline 8000 --old 0.5 --focus 0.25 --surgery-every 1000 --keep 1 --batch 16 --labels $L --init $P --fresh-heads 1 --kappa 0.01"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --seed 41 --device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn2 $A --seed 42 --device cuda:0 > ../learn2.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --seed 41 --shuffle 1 --device cuda:1 > ../twin.log 2>&1 &
  p3=$!
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin2 $A --seed 42 --shuffle 1 --device cuda:1 > ../twin2.log 2>&1 &
  p4=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin,learn2=../learn2,twin2=../twin2 --ref parent=$P,birth=$B --envs 16 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --until ../TRAINED > ../watch.log 2>&1 &
  p5=$!
  wait $p1 $p2 $p3 $p4
  touch ../TRAINED
  wait $p5
---

**Why.** R159's self-imitation did not separate the learner from its shuffled twin. Reading its logs shows why: the actor that
plays in frozen reads (goal-free) never received the outcome signal. (1) The return scale S of the imagination actor-critic was
the 5-95 percentile spread of all imagined returns, dominated by the hindsight-goal terms (logged S about 48, goal returns about
-15), so arrival and death advantages were divided by about 48 (adv_abs 0.01, below the entropy term). (2) The "40 s credit"
bootstrapped with lambda 0.98 from a critic whose ramp ended about 8 s before arrivals, so the self-imitation weights were nearly
flat: imitation of the stored controllers, moat included, in both arms.

**What changes (couch/agent/squirrel.py).** Exact returns G_t = sum of gamma^k times later sensed rewards (gamma 0.997, cut at
game restarts) on every stored row and, for live play, written back along the replay when an event is sensed (rows younger than
150 s carry no target). The critic's outcome stream regresses G on every replayed row; its curiosity and goal streams are
separate heads with separate scales; self-imitation weights every press by exp(A / (tau x running std)), where A is the
critic-based advantage of the press (lambda 0.95 sum of r + gamma V(next) - V(now) along the remembered window). The long lambda
0.98 path is deleted. On the toy, weighting presses by their full return was too noisy (learn 0.38 -> 0.47 toward the paying
press, the action-blind control as high); the critic-based advantage is what credits the press itself. The planner's pessimism weight drops from 0.05 to 0.01 (per tick it summed to about the whole value ramp).

**After R160 (first launch stopped at 3 minutes on the independent audit).** The twin's event-prioritised replay picked windows
around true sensed events, so it imitated pre-arrival play by selection (also in R159); its focus windows now sit at
outcome-blind positions and its target pools are prefilled from random stored ticks instead of its own first batches. Reads play
the actor alone (--plan 1): the audit measured the single-rollout planner's ranking against a 16-rollout mean at 0.07, a noise
pick that favours high-variance presses. Planning by search returns once candidates are scored by several rollouts.

**Measured in the stores before the card (labels of R154):** the first sensed arrival after a game start came within 60 s in
64 of 385 starts (16.6 percent), median 9.2 min; 82 percent of arrivals come more than 60 s after the previous sensed event. The
fast starts are what return-weighted self-imitation can select; a twin cannot.

**First window (protocol 4).** At 1000-2000 updates: losses finite; held-out return labels by lag match gamma^lag; the
critic's value 15-30 s before held-out arrivals above random in learn and not in the twin; the first frozen reads run and their
sheets show bodies, not a black screen.
