---
id: Q4-pain-x
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: R287's 1-s pain credit steered held-out decisions away from hits at 1,000 offline updates without press churn, and the self-imitation anchor (which must stay, R292) washed the effect out by 2,000. Counting each pain more strongly in the 1-s credit only - 4 times, with self-imitation, the progress credit, deaths and the critic unchanged - keeps decisions made 0.5-2.5 s before a real loss less likely than calm ones at 2,000 updates, beyond its shuffled twin, without press churn and with route decisions still following real height gain.
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay (held-out bodies 24-31, telemetry for scoring only), the painx4 arm's aversion (mean log-probability change of executed decisions 0.5-2.5 s before a loss minus that of calm decisions) has a 95 percent interval not below 0; or its aversion minus shuffledx4's has a paired interval not below 0; or its 3-s route alignment is below half of R286's no-pain arm's (0.159); or its route button probability rises more than 1.25 times R286's no-pain arm's rise (0.369 to 0.412). The 10-times arm is read beside it, not as a bar.
primary: none - an instrument; painx4's aversion at 2,000 updates against its shuffled twin, its route alignment and presses
base_rate_source: R287
base_rate: 0
effect: none - an instrument; R287 pain1s (pain counted once) aversion -0.117 at 1,000 updates, -0.007 at 2,000
exposure_body_hours_per_arm: 0
p_success: 0.25
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the four arms and the read
arms:
  - name: painx4
    what: R287's pain1s arm exactly (R284's head, the 3-tick rule, minus 0.125 per unit in the replay, pain charged to the last 1 s, 3-s progress credit at 0.05, self-imitation 0.05) with each pain counted 4 times in the credit (--pain-c 4)
  - name: shuffledx4
    what: the same with the pains moved to random non-death rows of the same body (its control)
  - name: painx10
    what: pain counted 10 times in the credit
  - name: shuffledx10
    what: painx10 with shuffled pains (its control)
command: |
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  R=/home/yezus/agent/runs/lab/Q4-pain-off/20261031-142028
  R2=/home/yezus/agent/runs/lab/Q4-pain-off2/20261031-143621
  A="--ckpt $C/learner.pt --run $C --arm pawr --pawr 0.05 --k 30 --hits 1 --health $H --pain-k 10 --probe-every 500"
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-c 4 --device cuda:0 --out ../painx4 > ../painx4.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-c 4 --pain-shuffle 1 --device cuda:1 --out ../shuffledx4 > ../shuffledx4.log 2>&1 &
  p2=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-c 10 --device cuda:2 --out ../painx10 > ../painx10.log 2>&1 &
  p3=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-c 10 --pain-shuffle 1 --device cuda:2 --out ../shuffledx10 > ../shuffledx10.log 2>&1 &
  p4=$!
  wait $p1
  wait $p2
  wait $p3
  wait $p4
  for u in 1000 2000; do ~/venvs/gpu/bin/python scripts/credit_read.py --arms painx4=../painx4,shuffledx4=../shuffledx4,painx10=../painx10,shuffledx10=../shuffledx10,pain1s=$R2/pain1s,base=$R/base --at $u --run $C --horizon 30 --out ../read_$u.json >> ../read.log 2>&1; done
  for u in 500 1500; do ~/venvs/gpu/bin/python scripts/credit_read.py --arms painx4=../painx4,shuffledx4=../shuffledx4,painx10=../painx10,shuffledx10=../shuffledx10 --at $u --run $C --horizon 30 --out ../read_$u.json >> ../read.log 2>&1; done
---

**Why (R287, R292).** Pain charged to the last second of decisions at its natural size (an eighth of a death per unit) steered decisions
away from hits at 1,000 updates and faded by 2,000; with self-imitation off every arm ran away to pressing buttons, so the anchor stays
and the pain signal must be strong enough to hold against it. Pain at 1 s never churned presses (R287), unlike pain over 3 s (R286), so
there is room to count it more. Only the decision credit changes: the replay's rewards, the critic's exact returns, the danger head's
target and self-imitation see pain at its natural size. Larger pains raise the credit's spread, which shrinks the progress credit's
share after the scaling - route alignment and presses are the lines that show it.

**Read.** Same picks as R286-R292. At 1,000 and 2,000 updates beside R287's pain1s (pain counted once) and R286's base (no pain); at 500
and 1,500 the four new arms alone.
