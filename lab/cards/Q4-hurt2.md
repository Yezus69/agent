---
id: Q4-hurt2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: R277's hurt head failed because its labels covered mostly the iron-ball death scene (strips anchored on the agent's own deaths); with Terra's marks also on the strips where that head fired (its look-alike false alarms and the hits it caught away from deaths) and on random strips (air lost under water, bob-omb blasts), the same head trained inside the world-model loss passes R277's bars on the same held-out bodies.
falsifier: On held-out bodies 24-31 of the four replays (telemetry for scoring only), the joint arm's recall of telemetry wedge-loss events within 1 s is below 0.75, or its precision below 0.80, or its false onsets above 3 per body-hour, or its recall of losses that no death follows within 10 s below 0.70, or its 1-s recall not at least 0.40 above the shuffled arm's.
primary: none - an instrument; the joint arm's 1-s recall, precision, false onsets per body-hour and 1-s recall without a later death (R277's bars, unchanged)
base_rate_source: R277
base_rate: 31
effect: none - an instrument; R277 joint 0.23 recall, 0.37 precision, 13 false per body-hour
exposure_body_hours_per_arm: 0
p_success: 0.15
codex_budget_pct: 3
max_hours: 2
stop: a crash or NaN losses, or the Codex meter at 80 percent; otherwise the pick, the labels, the two fits, the read and the end surgery
arms:
  - name: joint
    what: as R277's joint arm (q4_pay_learn fine-tuned 3,000 updates on bodies 0-23 of its replay with the hurt term in the world-model loss, weight 1) on all labels - R275's, R277's two new sets and this card's
  - name: shuffled
    what: the joint arm with Terra's marks permuted across the labelled windows (the control); R277's detached arm is not repeated (it answered that training inside the world model is sharper)
command: |
  set -e
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  H=/home/yezus/agent/runs/lab/Q4-hurt
  L0="$H/labels1,$H/20261031-115839/labels2,$H/20261031-115839/labels3"
  ~/venvs/gpu/bin/python scripts/hurt.py pick --head $H/20261031-115839/joint --labels $L0 --onsets 200 --random 200 --seed 21 --device cuda:0 --out ../strips.json > ../pick.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py label --strips ../strips.json --out ../labels4 > ../label4.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $L0,../labels4 --ckpt $C/learner.pt --arm joint --device cuda:0 --out ../joint > ../joint.log 2>&1 &
  p1=$!
  sleep 180
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $L0,../labels4 --ckpt $C/learner.pt --arm shuffled --device cuda:1 --out ../shuffled > ../shuffled.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  ~/venvs/gpu/bin/python scripts/hurt.py read --arms joint=../joint,shuffled=../shuffled --device cuda:0 --out ../read > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../joint/final.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C --judged $C/judged --device cuda:1 --out ../surgery_joint.json > ../surgery_joint.log 2>&1
---

**Why.** R277: Terra's marks agree with the game's health on every labelled second (R275), but the labelled seconds were the wrong
ones - 138 of R275's 145 hurts lie in the 12 s before a death. The head learned the iron-ball death scene: it fires at 55 of 57
deaths and at slides and near misses on the white slope, and misses air lost under water (52 percent of all losses) and bob-omb
blasts. This card changes only the labels.

**Labels (telemetry-free).** The pick step runs R277's joint head over training bodies 0-23 of the four replays and takes 200 strips
of 12 s around moments it fired (centred 5 s after the onset: its false alarms become calm labels, its true hits more hurt labels)
and 200 random strips, skipping every second already labelled. Terra labels them with the same prompt (about 400 calls). Threshold
grid now starts at 0.01 (R277's joint threshold sat at the old floor, 0.05); it is still chosen on Terra's marks of bodies 20-23.

**Read.** Exactly R277's read and bars on the same held-out bodies. Also read, as a secondary verdict fixed here: the same bars on
land only (losses not under water), since air draining while swimming has no visible hit and the pain this sense is for comes from
hits (iron balls, bosses).
