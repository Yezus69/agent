---
id: Q4-credit-off
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Crediting each real decision by how much the progress sense rose over the next second, against a baseline head (--pawr 0.2, R252), moves the actor's choices toward the decisions that actually gained height - trained offline on q4_pay_learn's own replay, held-out bodies' route decisions shift toward their 1-s height gainers, which the same training without the credit (self-imitation and imagination only) and with the sense's time order shuffled do not do.
falsifier: After 2,000 updates on bodies 0-23 of the replay, on 3,000 fresh route decisions of the held-out bodies 24-31 (in the course, west of x 3,000; telemetry for scoring only) the correlation between the change of each executed decision's log-probability and its excess 1-s height gain is not above 0 (bootstrap 95 percent interval), or its paired difference to either control is not above 0 (interval), or the pawr arm's mean KL change at castle decisions is more than twice the base arm's (collateral damage).
primary: none - an instrument; route alignment of decision changes with 1-s height gain, per arm, and the paired differences
base_rate_source: R252
base_rate: 0
effect: none - an instrument; R252 found the credit's pooled gradient pointing toward height-gaining route actions (0.18-0.59) but never trained it
exposure_body_hours_per_arm: 0
p_success: 0.45
codex_budget_pct: 0
max_hours: 1.5
stop: a crash or NaN losses; otherwise the three arms and the two reads
arms:
  - name: pawr
    what: q4_pay_learn (R262's learn final) resumed with its optimizer and replay, --pawr 0.2 --pawr-k 10, every other setting from the checkpoint (self-imitation 0.05, imagination 15 steps, records pay as stored); 2,000 learner updates on batches drawn only from bodies 0-23
  - name: base
    what: identical with --pawr 0 (the system as it ran in R262 and R266)
  - name: shuffled
    what: identical to pawr with the sense's outputs permuted in time within every sampled sequence before the credit is computed, so the credit has the same scale and no information about which second rose
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm pawr --device cuda:0 --out ../pawr > ../pawr.log 2>&1 &
  p1=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm base --device cuda:1 --out ../base > ../base.log 2>&1 &
  p2=$!
  sleep 90
  ~/venvs/gpu/bin/python scripts/credit_offline.py --ckpt $C/learner.pt --run $C --arm shuffled --device cuda:2 --out ../shuffled > ../shuffled.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  wait $p3
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pawr=../pawr,base=../base,shuffled=../shuffled --at 2000 --out ../read_2000.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/credit_read.py --arms pawr=../pawr,base=../base,shuffled=../shuffled --at 1000 --out ../read_1000.json >> ../read.log 2>&1
---

**Why.** The actor's update is 91-94 percent self-imitation of whole-life returns, whose action effects sit inside a shuffled null
(R252); only credit at about one second is causal (R253). The 1-s sense credit (--pawr) was built, reviewed and checked one gradient
at a time (R252), and never trained (handoff hole 1). This card trains it for 2,000 updates - about nine live minutes of learner
updates - on recorded play, so a null costs no game time.

**What is scored.** Telemetry only scores (H1): each held-out decision's realized height change over the next second, minus the
mean of its zone. The decision's log-probability is read before and after training through the whole learner (world model and
actor both train, as live). Also read: castle and east-hillside decisions (on the hillside the sense falls with height, R252, so a
negative alignment there is expected), button probabilities at route decisions (R254: A, B and Z cost height on the slope), and the
stick entropy.

**Plumbing checked without training** (scratchpad plumb_credit.py, this session): batches come only from bodies 0-23 with the
learner's shapes; 50 decisions per zone pick and probe cleanly; under the shuffle the credit's target spread is 1.40 against 0.48 and
correlates 0.12 with the real one (both are scaled to unit spread by the credit's running deviation).
