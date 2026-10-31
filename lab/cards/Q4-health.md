---
id: Q4-health
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: A small head that reads the health display's units from the frame's own observation tokens, taught only by Terra's per-frame readings of the agent's own play, senses health losses on bodies it never saw - through the pain rule the agent will use (a lower reading held for 0.3 s pays the units lost) it catches them on land and under water, rarely pays without one, and pays about the true number of units; the same head taught shuffled readings does not.
falsifier: On held-out bodies 24-31 of the four replays (telemetry for scoring only), the health arm's recall of telemetry losses (a pain write from 0.2 s before to 1.5 s after the loss) is below 0.85 overall or below 0.85 under water, or its precision (a loss or death from 2 s before to 0.5 s after the write) is below 0.85, or it writes more than 3 false pains per body-hour (no loss or death within 3 s), or its sensed units are outside 0.8-1.2 of the true units, or its recall is not at least 0.40 above the shuffled arm's.
primary: none - an instrument; the health arm's recall (all and under water), precision, false writes per body-hour and sensed-to-true units
base_rate_source: R281
base_rate: 31
effect: none - an instrument; the best hurt head so far (R278) caught 26 percent of losses at 56 percent precision, 2 percent under water
exposure_body_hours_per_arm: 0
p_success: 0.6
codex_budget_pct: 4
max_hours: 1.5
stop: a crash, the Codex meter at 80 percent; otherwise the labels, their score, the two fits and the read
arms:
  - name: health
    what: the Health head (couch/agent/squirrel.py; 1x1 and 3x3 convolutions over the 15 x 20 x 64 token grid, then 128 units, classes 0-8 units and unknown) trained 3,000 steps on Terra's readings of frames of training bodies 0-19 (class-balanced); its validation accuracy on bodies 20-23 is reported, nothing is tuned on it
  - name: shuffled
    what: the same with Terra's readings permuted across the training frames (the control)
command: |
  set -e
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  H=/home/yezus/agent/runs/lab/Q4-hurt
  OLD="$H/labels1,$H/20261031-115839/labels2,$H/20261031-115839/labels3,/home/yezus/agent/runs/lab/Q4-hurt2/20261031-122554/labels4"
  ~/venvs/gpu/bin/python scripts/hurt.py label --from $OLD --random 100 --seed 31 --out ../levels > ../label.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py score --labels ../levels > ../score.json 2> ../score.log
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels ../levels --arm health --device cuda:0 --out ../health > ../fit_health.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py fit --labels ../levels --arm shuffled --device cuda:1 --out ../shuffled > ../fit_shuffled.log 2>&1
  ~/venvs/gpu/bin/python scripts/hurt.py read --arms health=../health,shuffled=../shuffled --device cuda:0 --out ../read > ../read.log 2>&1
---

**Why (R281).** Every hurt head on the world model's state failed (R277-R279) because the state drops the health display: from the
state a probe reads the units at 74 percent and a 1-s fall at chance under water, from the frame's own tokens at 99 percent and AUC
0.99. Health is a body sense: the agent should feel the loss the moment the display shows it. So the sense reads the frame's tokens -
the same observation the world model reads, the whole frame, no crop or hand-placed region - and pain is a drop in what it reads.

**Teacher.** Terra (gpt-6.1-terra, high effort) sees 12 consecutive stored full frames of one body, one second apart, with the game's
brief and a game-neutral question (couch/agent/judge.py health_prompt): how many units of health the character has in each frame as
the display shows it, or as the game's rules imply when the display is hidden during play, and -1 for frames with no play. The strips
are the 869 already labelled for R275-R278 (pre-death, random, and around R277's onsets) plus 100 new random ones, all on training
bodies 0-23; nothing is chosen by telemetry. Terra's readings are scored against telemetry (evaluation only, score.json) but used
unchanged.

**The pain rule (shared by this read and the live loop: couch/agent/squirrel.py Pain).** Per body, the sense's reading (argmax units)
is ignored on dark frames and when the unknown class has probability 0.5 or more; a reading counts once it has held for 3 ticks; a
held reading below the last held reading pays the difference in units (a drop drained over several ticks pays once it settles); a
higher one only updates the reference (heals pay nothing); a game restart clears it. In the agent each unit lost is a reward of minus
--pain x --death-cost / 8, so losing the whole display costs one death.

**Read.** For each held-out body the head reads every tick of its whole replay range (about 47 minutes) and the pain rule runs as it
would live. Telemetry loss events: falls of health units while Mario is in play on two ticks of the same level, merged within 1 s;
deaths: health below one unit in play. Also read: 1-s recall, recall on land, units under water, sheets of caught, missed and false
pains.

**Prior art (`scripts/lab.py prior health meter`).** The 10-20 colour-band reader (precision 0.72, recall 0.23) and reader_v8 read
hand-placed bands, tuned on telemetry; the 10-17 whole-frame student was taught by Qwen, which cannot count wedges. Different now:
Terra counts units on full frames (R275: 145/145 losses), the head reads the whole token grid, nothing is tuned on telemetry.
