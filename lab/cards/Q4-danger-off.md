---
id: Q4-danger-off
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: A danger head on the world model's state, trained on the agent's own pain to predict the harm of the next 3 s and added to the progress sense as the potential of the decision credit, gives every decision a dense danger signal (moving toward a hit costs before the hit comes); with pain charged to the last 1 s of decisions (R287) the aversion to decisions that lead to hits then holds through 2,000 updates without press churn, and the danger head foresees hits on held-out play.
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay (held-out bodies 24-31, telemetry for scoring only), the danger1s arm's aversion (mean log-probability change of decisions 0.5-2.5 s before a loss minus that of calm decisions) has a 95 percent interval not below 0; or its aversion minus shuffleddanger1s's has a paired interval not below 0; or its route button probability rises more than 1.25 times R286's no-pain arm's rise; or its danger head's AUC separating calm from pre-hit held-out moments is below 0.65.
primary: none - an instrument; danger1s's aversion at 2,000 updates against its shuffled twin, the danger head's held-out AUC, the button line
base_rate_source: R287
base_rate: 0
effect: none - an instrument; R287 pain1s aversion -0.117 at 1,000 updates, -0.007 at 2,000
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the two arms and the read
arms:
  - name: danger1s
    what: R287's pain1s arm (R284's head, the 3-tick rule, minus 0.125 per unit, 1-s pain credit, 3-s progress credit at 0.05) with the danger head trained and added to the credit's potential
  - name: shuffleddanger1s
    what: the same with the pains moved to random non-death rows of the same body (its control; its danger head can learn nothing about the state)
command: |
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  R=/home/yezus/agent/runs/lab/Q4-pain-off/20261031-142028
  R2=/home/yezus/agent/runs/lab/Q4-pain-off2/20261031-143621
  A="--ckpt $C/learner.pt --run $C --arm pawr --pawr 0.05 --k 30 --hits 1 --health $H --pain-k 10 --probe-every 500"
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --device cuda:0 --out ../danger1s > ../danger1s.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-shuffle 1 --device cuda:1 --out ../shuffleddanger1s > ../shuffleddanger1s.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  for u in 500 1000 1500 2000; do ~/venvs/gpu/bin/python scripts/credit_read.py --arms danger1s=../danger1s,shuffleddanger1s=../shuffleddanger1s,base=$R/base --at $u --run $C --horizon 30 --out ../read_$u.json >> ../read.log 2>&1; done
---

**Why (R287).** Charging a pain to the 10 decisions before it (instead of 30) removed the press churn and made decisions before real
hits less likely at 1,000 updates (aversion -0.117, base -0.056), but the effect faded by 2,000 (-0.007). Pain is sparse - about half
a pain per 2,048-tick training batch - while the progress sense, which does steer decisions (R272), is a dense learned potential. The
danger head (couch/agent/squirrel.py, a small head on the world model's state, zero at the start) regresses the discounted pain of
the next 3 s inside each batch, and the credit's potential becomes progress sense plus danger head: a decision that ends nearer a hit
than it began is charged at once, a near miss included. With no pain in the replay the head stays at zero and nothing changes.

**Read** at 500, 1,000, 1,500 and 2,000 updates, beside R286's no-pain arm on the same held-out picks; the probe records the danger
head's output at every held-out decision.
