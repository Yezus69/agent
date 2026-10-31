---
id: Q4-hurt
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: A hurt head on the world model's state, trained inside the world-model loss on Terra's hurt marks on consecutive full frames of the agent's own play, senses real health losses on bodies it never saw labelled within 1 s, rarely fires without one, and also sees hits that no death follows; the same head trained on shuffled marks does not.
falsifier: On held-out bodies 24-31 of the four replays (telemetry for scoring only), the joint arm's recall of telemetry wedge-loss events within 1 s is below 0.75, or its precision below 0.80, or its false onsets above 3 per body-hour, or its recall of losses that no death follows within 10 s below 0.70, or its 1-s recall not at least 0.40 above the shuffled arm's.
primary: none - an instrument; the joint arm's 1-s recall, precision, false onsets per body-hour and 1-s recall without a later death
base_rate_source: R275
base_rate: 27
effect: none - an instrument
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 3
max_hours: 2
stop: a crash or NaN losses, or the Codex meter at 80 percent; otherwise the labels, the three fits, the read and the end surgery
arms:
  - name: joint
    what: q4_pay_learn's world model fine-tuned 3,000 updates on its own replay (bodies 0-23) with the hurt term in the world-model loss (weight 1), so the gradient shapes the encoder and the recurrent state; hurt batches of 32 windows (32 ticks ending at the labelled frame), a quarter of them hurt
  - name: detached
    what: the same, but the hurt term trains only the head on the world model's state (no gradient into the world model) - says whether the representation needed shaping
  - name: shuffled
    what: the joint arm with Terra's hurt marks permuted across the labelled windows before training (the control)
command: |
  set -e
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  L="/home/yezus/agent/runs/lab/Q4-hurt/labels1,../labels2,../labels3"
  ~/venvs/gpu/bin/python scripts/hurt.py label --out ../labels2 --death 400 --random 0 --back 150 --seed 12 > ../label2.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py label --out ../labels3 --death 400 --random 29 --runs Q3-review2/20261030-095014/rev --seed 13 > ../label3.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $L --ckpt $C/learner.pt --arm joint --device cuda:0 --out ../joint > ../joint.log 2>&1 &
  p1=$!
  sleep 180
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $L --ckpt $C/learner.pt --arm detached --device cuda:1 --out ../detached > ../detached.log 2>&1 &
  p2=$!
  sleep 180
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels $L --ckpt $C/learner.pt --arm shuffled --device cuda:2 --out ../shuffled > ../shuffled.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  wait $p3
  ~/venvs/gpu/bin/python scripts/hurt.py read --arms joint=../joint,detached=../detached,shuffled=../shuffled --device cuda:0 --out ../read > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../joint/final.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C --judged $C/judged --device cuda:1 --out ../surgery_joint.json > ../surgery_joint.log 2>&1
---

**Why (owner, 10-31).** The agent does not sense being hit: danger arrives about 12 s late as a death, while 6 of 8 deaths on the
route to the mountain are iron balls and every boss fight is about hits. The owner rejected a HUD crop reader ("a basic HUD reader
instead of actual sense that is in the network itself ... maybe it should be in wm ... we dont want to make brittle system"): the
sense is a head on the world model's own state - the full frame through the encoder plus the recurrent memory - trained as part of
the world-model loss like the reward head, so imagination can later predict hits before they happen. Off by default
(`hurt_w = 0`), zero-initialised, old checkpoints load through `adapt()`; two plumbing tests in `couch/tests/test_squirrel.py`.

**Teacher.** Terra (gpt-6.1-terra, high effort) sees 12 consecutive stored full frames of one body, one second apart, with the
game's brief and a game-neutral question (`couch/agent/judge.py` `hurt_prompt`): did the character lose health between each frame
and the one before, and how much. Its marks were checked against telemetry after the prompt was fixed by eye (R274 22/22; R275
145/145 on 2,899 transitions, no false marks) and are used unchanged. Labels: R275's set (runs/lab/Q4-hurt/labels1: every strip
ending 4 s before a death the agent itself sensed, on training bodies 0-23 inside the Q4-C1, Q4-pay and Q4-mem token ranges, plus
150 random strips; 145 hurt seconds, 138 of them just before a death), plus two telemetry-free sets made here: the 12 s before each of
those pre-death strips in all four replays (hits that no death follows at once) and q4_parent's own pre-death and random strips
(about 200 Terra calls). Labels of bodies 20-23 train nothing: they set each arm's detection threshold (best F1 against Terra's
marks) and give a label AUC.

**Read (evaluation only).** For each held-out body the world model runs through its whole replay range (about 47 minutes) as it
did live, and the head's probability at every tick. An onset is a crossing of the threshold after 1 s below it. A telemetry loss
event is a fall of `health >> 8` while Mario is in play on both ticks of the same level, losses within 1 s merged; deaths are
falls below one wedge in play (141 in Q4-pay, the same as its sensed deaths). Recall within 1 s: an onset 0-10 ticks after the loss.
Precision: a loss or death 15 ticks before to 5 after the onset. False: none within 3 s. Held out: bodies 24-31 of Q4-C1, Q4-pay,
Q4-mem and Q3-review2 (about 25 body-hours, about 27 loss events per body-hour by telemetry). Also read: 2-s recall, losses in water
versus on land, the share of lost wedges seen, a 10 Hz AUC, and contact sheets of detections, misses and false onsets.

**Prior art (`scripts/lab.py prior health HUD`, `hit`, `damage`).** The 10-17 whole-frame student and hurt7/hurt8 were taught by
Qwen (which cannot count wedges) with a labelling procedure and a deployment gate tuned on telemetry and placed starts (contaminated,
PROVENANCE 10-24); per-drop recall 0.495. The 10-20 band reader read colour bands only (precision 0.72, recall 0.23). reader_v8 read
health changes at 14 times the true rate. Different now: Terra counts wedges on full frames and nothing is tuned on telemetry; the
sense lives in the agent's world model and shapes it, instead of a separate HUD module.

**Surgery (D038).** The end surgery reads the joint arm's fine-tuned world model against its parent per layer (the hurt head's own
health is in the fit log: loss, probabilities on hurt and calm windows, label AUC every 500 updates).
