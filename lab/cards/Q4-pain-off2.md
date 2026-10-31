---
id: Q4-pain-off2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: In R286 pain charged to every decision of the 3 s before it added churn (button probability up 62 percent, partly with shuffled pain too) without steering decisions. Charging a pain only to the decisions of the 1 s before it - those that make contact - steers held-out decisions away from hits without that churn, while pain carried only by the critic and the reward head (not by the decision credit) builds the danger sense but does not steer decisions.
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay (held-out bodies 24-31, telemetry for scoring only), the pain1s arm's aversion (mean log-probability change of decisions 0.5-2.5 s before a loss minus that of calm decisions) has a 95 percent interval not below 0, or its aversion minus shuffled1s's has a paired interval not below 0, or its route button probability rises more than 1.25 times R286's no-pain arm's rise.
primary: none - an instrument; pain1s's aversion against shuffled1s, and the button and critic lines of all arms
base_rate_source: R286
base_rate: 0
effect: none - an instrument; R286 3-s pain aversion +0.04, buttons 0.37 to 0.60 (no pain 0.41), critic AUC 0.70 to 0.78
exposure_body_hours_per_arm: 0
p_success: 0.25
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the four arms and the read
arms:
  - name: pain1s
    what: R286's pain arm (R284's head, the 3-tick rule, minus 0.125 per unit, 3-s credit at 0.05 for the progress sense) with each pain charged only to the 10 decisions before it (--pain-k 10)
  - name: shuffled1s
    what: the same with the pains moved to random non-death rows of the same body (its control)
  - name: critpain
    what: pain in the replay for the critic's exact returns and the reward head, none in the decision credit (--pain-k 0)
  - name: shuffledcrit
    what: critpain with shuffled pains (its control)
command: |
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  R=/home/yezus/agent/runs/lab/Q4-pain-off/20261031-142028
  A="--ckpt $C/learner.pt --run $C --arm pawr --pawr 0.05 --k 30 --hits 1 --health $H"
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-k 10 --device cuda:0 --out ../pain1s > ../pain1s.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-k 10 --pain-shuffle 1 --device cuda:1 --out ../shuffled1s > ../shuffled1s.log 2>&1 &
  p2=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-k 0 --device cuda:2 --out ../critpain > ../critpain.log 2>&1 &
  p3=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --pain-k 0 --pain-shuffle 1 --device cuda:2 --out ../shuffledcrit > ../shuffledcrit.log 2>&1 &
  p4=$!
  wait $p1
  wait $p2
  wait $p3
  wait $p4
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pain1s=../pain1s,shuffled1s=../shuffled1s,critpain=../critpain,shuffledcrit=../shuffledcrit,pain3s=$R/pain,base=$R/base --at 2000 --run $C --horizon 30 --out ../read_2000.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pain1s=../pain1s,shuffled1s=../shuffled1s,critpain=../critpain,shuffledcrit=../shuffledcrit,pain3s=$R/pain,base=$R/base --at 1000 --run $C --horizon 30 --out ../read_1000.json >> ../read.log 2>&1
---

**Why (R286).** The danger sense formed only with pain at the right moments (critic AUC 0.70 to 0.78; shuffled and no pain flat), but
decisions before hits did not become less likely and button presses rose 62 percent - by 40 percent with shuffled pain as well, so
mostly churn from scattered negative credit. A pain charged to all 30 decisions of the 3 s before it blames the 20 that had nothing
to do with the contact. The 3-s window was set for the progress sense, whose camera view transients pay at 1 s (R269); pain is read off
the health display and does not move with the camera, so its credit can be short.

**Same picks as R286** (fixed seeds over the same replay), so R286's no-pain and 3-s pain arms are read beside these four. The pain
rule is the 3-tick rule of R284 (now paid at the tick the lower reading first held, 0.2 s earlier than in R286).
