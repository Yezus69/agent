---
id: Q4-credit-off4
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: (Q4-credit-off3 re-run after R270 fixed a name clash in the actor-critic step.) Imitating only the decisions after which the progress sense rose more than its baseline head expected - over 3 s, where the camera's view transient is gone (R269) - moves held-out route decisions toward the ones that really gained height without the runaway toward rare presses that the signed 1-s credit caused (R268, R269).
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay, on R268's held-out route decisions (bodies 24-31; telemetry for scoring only, picks whose 3 s cross a level change or a teleport left out), for the imit30 arm the alignment of each executed decision's log-probability change with its excess 3-s height gain is not above 0 (bootstrap 95 percent interval), or not above R268's no-credit arm and this card's shuffled30 arm (paired intervals above 0); or castle decisions' mean KL change exceeds twice the no-credit arm's; or the summed button probability at route decisions rises by more than half.
primary: none - an instrument; 3-s route alignment of imit30 and the collateral lines (imit10 is read beside it, not as a bar)
base_rate_source: R269
base_rate: 0
effect: none - an instrument; signed 1-s credit +0.20 at 1 s with castle KL 7.9 x and buttons 3.8 x (R268, R269)
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the three arms and the reads
arms:
  - name: imit30
    what: q4_pay_learn on its own replay with --pawr 0.2 --pawr-k 30 - each fresh decision imitated in proportion to how far the sense's 3-s change beat the baseline head (batch-centred, scaled, positive part only; couch/agent/squirrel.py), never pushed down; same seed, training bodies, picks and 2,000 updates as R268
  - name: imit10
    what: the same at --pawr-k 10 (1 s), to separate the horizon from the positive part
  - name: shuffled30
    what: imit30 with the sense's outputs permuted in time within every sampled sequence before the credit is computed
  - name: base
    what: R268's no-credit arm, reused (with --pawr 0 the new code takes the same path)
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-credit-off/20261031-095959/base
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm pawr --k 30 --device cuda:0 --out ../imit30 > ../imit30.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm pawr --k 10 --device cuda:1 --out ../imit10 > ../imit10.log 2>&1 &
  p2=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm shuffled --k 30 --device cuda:2 --out ../shuffled30 > ../shuffled30.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  wait $p3
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms imit30=../imit30,imit10=../imit10,base=$B,shuffled30=../shuffled30 --at 2000 --run $C --horizon 30 --out ../read_2000_h30.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms imit30=../imit30,imit10=../imit10,base=$B,shuffled30=../shuffled30 --at 2000 --out ../read_2000_h10.json >> ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms imit30=../imit30,imit10=../imit10,base=$B,shuffled30=../shuffled30 --at 1000 --run $C --horizon 30 --out ../read_1000_h30.json >> ../read.log 2>&1
---

**Why.** R268 and R269: the signed 1-s credit points the right way (+0.20) but runs away - every button rises, castle choices
change 7.9 times as much as without it - because a decision credited below expectation is pushed down, handing its probability to
whatever was rarely done, and because the sense rises for about a second after a camera press (C-right +0.10) and loses it by 3 s.
Self-imitation never pushes a decision down; this credit now does the same (positive part only, weighted by how far the decision
beat the baseline), and the horizon moves to 3 s, where the sense tracks height better (0.57 vs 0.40, R269).
