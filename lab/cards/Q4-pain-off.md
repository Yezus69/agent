---
id: Q4-pain-off
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Pain from the agent's own health sense, written into its replay and carried by the 3-s decision credit and the critic, teaches it to avoid what hurts - on bodies it never trained on, the decisions it made 0.5-2.5 s before a real loss of health become less likely relative to calm decisions, and its critic and 3-s baseline expect less near hits (a danger sense) - while the progress credit's direction holds; the same pains written at random moments do not.
falsifier: After 2,000 updates on bodies 0-23 of q4_pay_learn's replay, on held-out bodies 24-31 (telemetry for scoring only), the pain arm's aversion (mean log-probability change of executed decisions 0.5-2.5 s before a loss minus that of calm decisions with no loss in the next 4 s) has a 95 percent interval that is not below 0; or its aversion minus the base arm's or minus the shuffled-pain arm's has an interval not below 0; or its 3-s route alignment falls below half of the base arm's; or its summed button probability at route decisions rises by more than half.
primary: none - an instrument; the pain arm's aversion and its contrasts with base and shuffled pain
base_rate_source: R272
base_rate: 0
effect: none - an instrument; R272's 3-s credit moved route alignment +0.081
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the three arms and the read
arms:
  - name: pain
    what: q4_pay_learn on its own replay with the 3-s sense credit (--pawr 0.05 --pawr-k 30, as R272) after the replay is labelled with pain by Q4-health2's head (R284; 81 percent of its pains real, 83 percent of losses caught) and the shared rule (minus 0.125 per unit lost, telemetry-free)
  - name: shuffledpain
    what: the same pains moved to random non-death rows of the same body (the control)
  - name: base
    what: the 3-s credit without pain - R272's s30w05 system, rerun on this card's picks
command: |
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  A="--ckpt $C/learner.pt --run $C --arm pawr --pawr 0.05 --k 30 --hits 1"
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --health $H --device cuda:0 --out ../pain > ../pain.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --health $H --pain-shuffle 1 --device cuda:1 --out ../shuffledpain > ../shuffledpain.log 2>&1 &
  p2=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/credit_offline.py $A --device cuda:2 --out ../base > ../base.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  wait $p3
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pain=../pain,shuffledpain=../shuffledpain,base=../base --at 2000 --run $C --horizon 30 --out ../read_2000.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pain=../pain,shuffledpain=../shuffledpain,base=../base --at 1000 --run $C --horizon 30 --out ../read_1000.json >> ../read.log 2>&1
---

**Why.** The agent dies about 12 s after the first hit that starts a death (R274's sheets: iron balls on the white slope), and a death
is the only negative signal it has: the 3-s credit sees only the last moments, the critic's exact returns reach back but barely move
decisions (R268). With a working health sense (Q4-health), each hit is felt when it happens. This card asks whether that feeling
reaches the decisions that caused it, before any live run.

**The decision sets (evaluation only).** Held-out decisions are fresh (not held) presses of bodies 24-31 with 64 ticks of the same life
before them and Mario in play on one level for the next 4 s. Pre-hit: the first fall of health units comes 0.5-2.5 s after the
decision. Calm: no fall in the next 4 s. 3,000 of each; the route, hill and castle sets of R268/R272 are read beside them.

**Danger.** The probe also records the critic's value and the 3-s baseline's prediction at each held-out decision; a learned danger
sense shows as both falling at pre-hit states relative to calm ones (their AUC calm over pre-hit rising).

**Pain size.** One unit of the display is an eighth of a death (--pain 1 x death cost 1.0 / 8 units): losing the whole display costs one
death, so no number is tuned on telemetry. A hit of 1-3 units is minus 0.125-0.375, the size of a few seconds of progress.
