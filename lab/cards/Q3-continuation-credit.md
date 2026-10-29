---
id: Q3-continuation-credit
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Continuing the complete R177 network on its retained mixed replay, with imagination using the deployed held-action process and policy credit only at fresh decisions, preserves more actual navigation than the old imagined execution process.
falsifier: A disconnected or nonfinite full update, lost live replay or optimizer state, policy gradients on held imaginary actions, a goal spanning a sensed death/reset, or corrected frozen castle entry at least eight bodies below parent or four below legacy in 32 new-seed bodies. Prediction scores alone cannot pass this instrument.
primary: Castle entries before first death per 32 frozen bodies from power-on in six game-minutes, with painting room, course entries, stars, deaths and inspected sheets. Diagnostic only; not a learning-speed or H5 claim.
base_rate_source: R184
base_rate: 0.75
effect: R184 lost ten of 32 castle entries after 200 updates. Detect gross retention loss of eight bodies; a useful-direction signal requires corrected at least four bodies above both parent and shuffled, final not below middle, and no decline in painting-room reach. Smaller differences remain unresolved and cannot justify more training.
exposure_body_hours_per_arm: 3.2
p_success: 0.3
codex_budget_pct: 0
max_hours: 0.6
stop: Exactly 200 full-network updates or 240 training seconds per arm, then the fixed frozen reads. Stop early for nonfinite/disconnected updates, lost replay, runtime error or constraint breach. No extended training based on loss. No thinker calls or new reward scheme.
arms:
  - name: corrected
    what: R177 weights and optimizer, batch32 seq64 horizon15, half R177 live replay and half retained clean own-play stores, original beta0.01 sil0.05 goal_p0.25, sticky imagination0.75 with fresh-decision gradients; own deaths/reset bound hindsight goals.
  - name: legacy
    what: Identical samples, source checkpoint, knobs and boundary repairs; imagination ignores sticky execution as before. Isolates the execution-process repair.
  - name: control
    what: Corrected process with reward and exact-return targets independently drawn from historical pools, initially half old stores and half retained live replay; same selected observations/actions and update count. Sampling exposure identical to corrected, so this is a diagnostic control only.
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 unchanged weights. All reads have matched environment seed541030 and explicitly reset controller random streams541030 after checkpoint load; actor only, goal search off, thinker-written code off.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  ~/venvs/gpu/bin/python scripts/squirrel_continue.py --run ../corrected --ckpt "$P" --labels "$L" --device cuda:0 --arm corrected > ../corrected.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/squirrel_continue.py --run ../legacy --ckpt "$P" --labels "$L" --device cuda:1 --arm legacy > ../legacy.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_continue.py --run ../shuffled --ckpt "$P" --labels "$L" --device cuda:2 --arm shuffled > ../shuffled.log 2>&1 &
  p3=$!
  wait "$p1"
  wait "$p2"
  wait "$p3"
  A="--frozen 1 --rt 0 --envs 32 --hours 3.2 --seed 541030 --policy-seed 541030 --goals 0 --plan 1 --stick 0.75 --archive 1 --log-every 20"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_parent --ckpt "$P" --device cuda:0 --gpus 0 $A > ../read_parent.log 2>&1 &
  p1=$!
  sleep 10
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_corrected --ckpt ../corrected/learner.pt --device cuda:1 --gpus 1 $A > ../read_corrected.log 2>&1 &
  p2=$!
  sleep 10
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_shuffled --ckpt ../shuffled/learner.pt --device cuda:2 --gpus 2 $A > ../read_shuffled.log 2>&1 &
  p3=$!
  wait "$p1"
  wait "$p2"
  wait "$p3"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_legacy --ckpt ../legacy/learner.pt --device cuda:0 --gpus 0 $A > ../read_legacy.log 2>&1 &
  p1=$!
  sleep 10
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_middle --ckpt ../corrected/middle.pt --device cuda:1 --gpus 1 $A > ../read_middle.log 2>&1 &
  p2=$!
  wait "$p1"
  wait "$p2"
  for arm in parent corrected shuffled legacy middle; do
    ~/venvs/gpu/bin/python scripts/ladder.py ../read_$arm --out ../score_$arm.json > ../score_$arm.log
    ~/venvs/gpu/bin/python scripts/squirrel_sheet.py ../read_$arm --out ../sheet_$arm.jpg
  done
---

Prior: R183/R184, R174-R177, and the failed hindsight imitation and goal-only modes in docs/FAILED.md. No new goal imitation,
novelty drive, OCR model or object-specific controller is introduced. Pre-patch real-row audit: deployed hold share0.750042;
imaginary pads change95.54percent per step and are identical with stick0 versus0.75. Across258048 sampled goals,1259 cross
resets and118 cross sensed deaths. R183 also omitted all R177 live replay and changed batch size and goal sampling.

Independent integration: runs/reviewer_20261029/integration_review.json. On real retained states,181/750 imaginary ticks make
a fresh decision; all569 holds repeat the previous pad exactly. Held logits have zero gradient; injecting the old unmasked
objective makes it nonzero. Parent settings and sticky RNG round-trip, search emits legal pads, and all262144 goal boundary
checks match direct interval scans. No synthetic learning task was used. Parent replay exact-return audit covers852000 mature
rows with maximum error0.0003155. The first complete update additionally records source rows, actual pads, rewards/returns,
layer activations and per-parameter gradients, plus the deployment distribution before/after.

This is instrument repair within proposed Q3. It does not solve the missing thinker integration or objective-valued effects
inside a course. No adaptation from evaluator telemetry, no restores or placement. Every outcome is scored after frozen play.
Real-time reads wait for correction of the existing requested-versus-native-executed interval defect; this card claims no H5.
Checkpoints reference the unchanged retained replay explicitly, so they can resume without discarding experience or duplicating
three17GB stores. All prior state remains. Three GPUs train the three complete arms concurrently; gameplay follows training.
