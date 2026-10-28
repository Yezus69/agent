---
id: Q3-squirrel-sleep
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: The whole squirrel loop learns from its own experience end to end - a world model and imagination-trained actor-critic, warm-started on the agent's own 740 stored body-h and then playing 16 lock-step bodies per arm with learning on (rewards only from the declared own senses, -1 per sensed death, +1 per sensed arrival in a scene new to that life, plus ensemble-disagreement curiosity at 0.02) - and within its first window its world model predicts held-out futures from its pads, separates sensed deaths and arrivals, carries value back before them, and its play changes, while the matched shuffled-reward twin does not.
falsifier: On held-out bodies at the last surgery, learn-S fails any of - action_effect_kl above 0.05 nats; imagined-token MSE with real pads at least 5 percent below shuffled pads at 10 ticks; death and arrival AUC both at least 0.75 and each at least 0.10 above the twin's; critic value 5 ticks before arrivals above its random-moment value and 5 ticks before deaths below it, the twin's gaps under half of learn's; no module above 20 percent dead units and z classes used at least 8 per group. Live, learn-S's trace.json must walk one sensed event to its stored row, later updates and a changed choice. Failures are named by link (dynamics, outcome sense, credit, units, wiring); live rates are diagnostics, not a gameplay result.
primary: Surgery reports (couch/agent/surgery.py) on held-out stored bodies every 2000 offline updates and every 5 minutes online; per-minute live logs (sensed deaths, arrivals, paid arrivals, press rates, stick entropy, losses, action-effect KL); trace.json. Instrument only; it cannot pass a rung.
base_rate_source: R038
base_rate: 0
effect: Instrument thresholds above; no gameplay effect is claimed or sized.
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 2
stop: The 2 h cap. Earlier for a crash, NaN losses, a constraint breach, or a first-window surgery that shows the world model ignoring pads (action_effect_kl under 0.01 after 4000 updates) or no reward separation (both AUC under 0.6 after 6000 updates); those stop the card as BR with the failed link named.
arms:
  - name: learn
    what: squirrel S (deter 512) on cuda:0, seed 11, batch 16 x 64, half of each batch from the stored own play (25 percent of those centred on a sensed event), 6000 warm-start updates then online lock-step play at replay ratio 32, 16 bodies rendering on GPU 2, restarts every 30 game-minutes with saves kept, game overs restarted from own senses
  - name: control
    what: the shuffled twin on cuda:1, identical (seed, sampler, updates, bodies) except reward targets permuted within each batch in the world model and imagined rewards permuted before the returns
  - name: capacity
    what: learn with the M model (deter 1024) on cuda:2
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../label --offline 0 --old 0.5 --device cuda:0 --seed 0
  P="--offline 6000 --old 0.5 --focus 0.25 --surgery-every 2000 --batch 16 --ratio 32 --envs 16 --gpus 2 --minutes 85 --restart-every 30 --marks 1,2,4 --seed 11"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $P --device cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $P --shuffle 1 --device cuda:1 > ../twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn_m $P --size M --device cuda:2 > ../learn_m.log 2>&1 &
  wait
---

**Why now.** The owner asked on 10-27 for a judge-free learner built on the common thread of biological learning, with every
learning signal traced, surgery on the models at every run, the whole system working end to end, and the GPUs used fully. This
card runs the whole loop once, short, so the first window shows whether it learns. A sustained learning run needs its own card and
the owner's go.

**Signals.** Live: DINOv3 tokens through the stores' own PCA (runs/n5/start.pt), executed pads, the lives head of R041, the
declared fade/death/arrival rule (couch/agent/climb.Sense, c = 0.1252, uncapped), rewards written back to the replay row at the
fade's end. Stored: the same rule offline (scripts/senses.py own()). Curiosity: variance of an 8-member ensemble predicting the
next latent, weight 0.02 after normalising to mean 1. No telemetry in the loop (telemetry is written only to telem/ for scoring),
no evaluator, no thinker, no restores or placement, no human data. Held-out bodies never train.

**Prior art.** lab.py prior: dreamer, imagination, curiosity, world model. A02/A05 (August) ran Dreamer-style learners on
telemetry rewards with savestates and many extra parts; JEPA v2 (10-24) learned token dynamics on these stores (XP AUC 0.843 at
1 s) with no reward, value or actor, and its planner never steered live. What differs: own-sense rewards only, an actor-critic
trained in imagination from remembered moments, event-prioritised replay of the stored play, a matched shuffled-reward twin,
and surgery on held-out bodies. Synthetic falsifiers passed first (couch/tests/test_squirrel.py, 10 tests: on a toy where pads
move a mark, the learner's paying-action share rose 0.43 to 0.99 against 0.08 for the shuffled twin and 0.008 for an action-blind
world model).
