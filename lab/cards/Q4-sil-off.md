---
id: Q4-sil-off
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Self-imitation is 72 percent of the actor's update (R291) and washes out what the decision credits teach - R287's 1-s pain credit steered held-out decisions away from hits at 1,000 offline updates and lost it by 2,000. With self-imitation off, the credits steer: decisions made 0.5-2.5 s before a real loss of health stay less likely than calm ones at 2,000 updates, while route decisions keep moving toward real height gain and presses do not churn.
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay (held-out bodies 24-31, telemetry for scoring only), the nosil_pain1s arm's aversion (mean log-probability change of executed decisions 0.5-2.5 s before a loss minus that of calm decisions) has a 95 percent interval not below 0; or its aversion minus nosil_shuffled1s's has a paired interval not below 0; or its 3-s route alignment is below half of R286's no-pain arm's (0.159); or its route button probability rises more than 1.25 times R286's no-pain arm's rise (0.369 to 0.412).
primary: none - an instrument; nosil_pain1s's aversion at 2,000 updates against its shuffled twin, its route alignment and presses
base_rate_source: R287
base_rate: 0
effect: none - an instrument; R287 pain1s (self-imitation 0.05) aversion -0.117 at 1,000 updates, -0.007 at 2,000
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the three arms and the read
arms:
  - name: nosil_pain1s
    what: R287's pain1s arm exactly (R284's head, the 3-tick rule, minus 0.125 per unit, pain charged to the last 1 s, 3-s progress credit at 0.05) with self-imitation off (--sil 0)
  - name: nosil_shuffled1s
    what: the same with the pains moved to random non-death rows of the same body (its control)
  - name: nosil
    what: self-imitation off and no pain - what the 3-s progress credit does alone (against R286's no-pain arm, which keeps self-imitation 0.05)
command: |
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  R=/home/yezus/agent/runs/lab/Q4-pain-off/20261031-142028
  R2=/home/yezus/agent/runs/lab/Q4-pain-off2/20261031-143621
  A="--ckpt $C/learner.pt --run $C --arm pawr --pawr 0.05 --k 30 --hits 1 --sil 0 --probe-every 500"
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --health $H --pain-k 10 --device cuda:0 --out ../nosil_pain1s > ../nosil_pain1s.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --health $H --pain-k 10 --pain-shuffle 1 --device cuda:1 --out ../nosil_shuffled1s > ../nosil_shuffled1s.log 2>&1 &
  p2=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --device cuda:2 --out ../nosil > ../nosil.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  wait $p3
  for u in 1000 2000; do ~/venvs/gpu/bin/python scripts/credit_read.py --arms nosil_pain1s=../nosil_pain1s,nosil_shuffled1s=../nosil_shuffled1s,nosil=../nosil,pain1s=$R2/pain1s,base=$R/base --at $u --run $C --horizon 30 --out ../read_$u.json >> ../read.log 2>&1; done
  for u in 500 1500; do ~/venvs/gpu/bin/python scripts/credit_read.py --arms nosil_pain1s=../nosil_pain1s,nosil_shuffled1s=../nosil_shuffled1s,nosil=../nosil --at $u --run $C --horizon 30 --out ../read_$u.json >> ../read.log 2>&1; done
---

**Why (R291).** The live surgery found the actor's update is 72 percent self-imitation and 4 percent imagination; the decision credits -
the 3-s progress credit that moved route decisions (R272) and the 1-s pain credit (R287) - share the rest. Self-imitation copies whole
remembered actions in proportion to how much their long return beat the critic; it selects lives, not acts (R268), and with pain in
the return it copies less of what came before a hit but in no way that points at the hit. Turning it off is the simplest change that
lets the credits steer, and it removes a part.

**Prior art.** Self-imitation of decisions that beat the critic, with stored own play, made a better player once (R174), before any
decision credit existed; imitation alone moved nothing (R169-R171). Different now: the two credits are there to replace it.

**Read.** Same picks as R286-R288 (fixed seeds over the same replay). At 1,000 and 2,000 updates beside R287's pain1s and R286's base
(both with self-imitation 0.05); at 500 and 1,500 the three new arms alone. Also read: route alignment, castle KL, buttons, the
critic's and the danger head's AUC on pre-hit against calm decisions. Whether the agent plays better without self-imitation is not
this card's question - a live card would answer it.
