---
id: Q4-credit-off5
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The signed sense credit at a quarter of R268's weight (--pawr 0.05) keeps a usable part of its direction - held-out route decisions move toward the ones that gained height - while the collateral churn that lifted every rare press at 0.2 shrinks with the square of the step, so it stays near the no-credit level.
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay, on R268's held-out route decisions (bodies 24-31; telemetry for scoring only), for the s30w05 arm (3-s credit, weight 0.05) the alignment of each executed decision's log-probability change with its excess 3-s height gain is not above 0 (bootstrap 95 percent interval), or not above R268's no-credit arm and this card's shuffled control (paired intervals above 0); or castle decisions' mean KL change exceeds twice the no-credit arm's; or the summed button probability at route decisions rises by more than half. The other two arms are read beside it, not as bars.
primary: none - an instrument; 3-s route alignment of s30w05 and the collateral lines
base_rate_source: R271
base_rate: 0
effect: none - an instrument; signed 0.2 +0.21 with collateral 7.8 x (R268); positive-only +0.009 (R271)
exposure_body_hours_per_arm: 0
p_success: 0.4
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the four arms and the reads
arms:
  - name: s30w05
    what: q4_pay_learn on its own replay, the signed batch-centred credit over 3 s (--pawr-k 30) at weight 0.05; same seed, training bodies, picks and 2,000 updates as R268
  - name: s10w05
    what: the same over 1 s (--pawr-k 10)
  - name: s30w02
    what: the 3-s credit at weight 0.02
  - name: shuffled30w05
    what: s30w05 with the sense's outputs permuted in time within every sampled sequence before the credit is computed
  - name: base
    what: R268's no-credit arm, reused (with --pawr 0 the new code takes the same path)
command: |
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-credit-off/20261031-095959/base
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm pawr --pawr 0.05 --k 30 --device cuda:0 --out ../s30w05 > ../s30w05.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm pawr --pawr 0.05 --k 10 --device cuda:1 --out ../s10w05 > ../s10w05.log 2>&1 &
  p2=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm pawr --pawr 0.02 --k 30 --device cuda:2 --out ../s30w02 > ../s30w02.log 2>&1 &
  p3=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm shuffled --pawr 0.05 --k 30 --device cuda:2 --out ../shuffled30w05 > ../shuffled30w05.log 2>&1 &
  p4=$!
  wait $p1
  wait $p2
  wait $p3
  wait $p4
  A="s30w05=../s30w05,s10w05=../s10w05,s30w02=../s30w02,base=$B,shuffled30w05=../shuffled30w05"
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms $A --at 2000 --run $C --horizon 30 --out ../read_2000_h30.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms $A --at 2000 --out ../read_2000_h10.json >> ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms $A --at 1000 --run $C --horizon 30 --out ../read_1000_h30.json >> ../read.log 2>&1
---

**Why.** R268-R271 bracket the credit: signed at 0.2 it moves held-out decisions the right way (+0.21) but Adam's full-size steps
along its consistent direction move the actor's shared layers about 0.2 per weight in 2,000 updates (initial weights about 0.04),
and that churn lifts every rare press (random changes to a low-probability logit raise it on average); positive-only it does not move
at all. A smaller weight shrinks the credit's share of each Adam step: the direction scales with the step, the churn's damage with its
square. The 3-s horizon removes the camera's view transient (R269).
