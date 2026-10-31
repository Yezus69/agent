---
id: Q4-credit-off2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Centred within each batch, the 1-s sense credit (--pawr 0.2) keeps the direction R268 found - held-out route decisions move toward the ones that gained height within a second - without the runaway toward rare presses, because a batch-centred credit can only reallocate probability among the decisions it compares, never push away from what was done.
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay, on the same 3,000 held-out route decisions as R268 (bodies 24-31; telemetry for scoring only), the alignment of each executed decision's log-probability change with its excess 1-s height gain is not above 0 (bootstrap 95 percent interval), or not above R268's no-credit arm or this card's centred shuffled-credit arm (paired interval above 0); or the castle decisions' mean KL change exceeds twice the no-credit arm's; or the summed button probability at route decisions rises by more than half.
primary: none - an instrument; route alignment per arm and the collateral lines
base_rate_source: R268
base_rate: 0
effect: none - an instrument; R268 - alignment +0.21 with a runaway (castle KL 7.8 times the no-credit arm's, route buttons up 2-13 times)
exposure_body_hours_per_arm: 0
p_success: 0.5
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the two arms and the read
arms:
  - name: pawr
    what: R268's pawr arm with the credit centred within each batch (couch/agent/squirrel.py pawr_targets) - same checkpoint, replay, seed, training bodies, held-out picks and 2,000 updates; no warm-up, so the only change from R268 is the centring
  - name: shuffled
    what: identical with the sense's outputs permuted in time within every sampled sequence before the credit is computed
  - name: base
    what: R268's no-credit arm, reused - with --pawr 0 the new code takes the same path (the credit and its baseline are not computed)
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-credit-off/20261031-095959/base
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm pawr --device cuda:0 --out ../pawr > ../pawr.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm shuffled --device cuda:1 --out ../shuffled > ../shuffled.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pawr=../pawr,base=$B,shuffled=../shuffled --at 2000 --out ../read_2000.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pawr=../pawr,base=$B,shuffled=../shuffled --at 1000 --out ../read_1000.json >> ../read.log 2>&1
---

**Why.** R268: the credit points the right way (+0.21 against about 0 for the system as it runs today) but its mean sat about a
third of a deviation below zero - the baseline head's two-hot readout is a mean in symlog space, biased on a skewed target - and on
replayed play a negative mean pushes probability away from whatever was done, toward rare presses (A, Z and the camera rose 3-13
times at route decisions). Centring within each batch removes that drift; per-state differences still come from the baseline head.

**Also in the code at this commit (not exercised here):** the credit reaches the actor only after its baseline head has trained
--pawr-warm updates (default 1,000), so a live run never starts from the head's zero initialisation; its running scale keeps
updating during the warm-up.
