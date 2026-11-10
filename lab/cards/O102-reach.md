---
id: O102-reach
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: Held pads alone, with the frozen start weights and no learner, keep putting lives on the mountain's route at the rate R517 and R525 found - a few percent of course lives above 1,600 after landing - and over about 450 body-hours some pass 3,000; where and how those lives end is what the next learner needs to see
falsifier: an instrument failure (a crash, no course entries in an arm); or no route - fewer than 5 lives above 1,600 after landing across the seven arms, or none above 2,000 (telemetry, evaluation only)
primary: per arm and hold length - lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, highest point, course cells (scripts/climb_read.py); the frames of the highest lives (scripts/high_sheet.py) for the next session
base_rate: R525 - 3.5-s holds 2 of 70 course lives above 1,600 and one at 2,748 in 20.8 course body-h; 1.5-s holds 5 of 151 in 23.5
base_rate_source: R525
max_hours: 2
codex_budget_pct: 0
p_success: 0.8
stop: instrument failures only; the planned end at 115 live minutes; nobody is watching it - the next session reads it
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged/net.pt
  C="--frozen 1 --envs 32 --minutes 115 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --lost-s 1000000 --plan off --ckpt $S"
  P=~/venvs/gpu/bin/python
  k=0
  for a in h33a:0.97 h67a:0.985 h14a:0.93 h33b:0.97 h67b:0.985 h14b:0.93 h33c:0.97; do
    $P scripts/one.py --run $LAB_RUN/${a%%:*} --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9511 + k)) $C --stick ${a##*:} > $LAB_RUN/${a%%:*}.log 2>&1 &
    k=$((k + 1))
    sleep 20
  done
  wait
  $P scripts/climb_read.py $LAB_RUN/h33a $LAB_RUN/h33b $LAB_RUN/h33c $LAB_RUN/h67a $LAB_RUN/h67b $LAB_RUN/h14a $LAB_RUN/h14b > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/h33a $LAB_RUN/h33b $LAB_RUN/h33c $LAB_RUN/h67a $LAB_RUN/h67b $LAB_RUN/h14a $LAB_RUN/h14b > $LAB_RUN/move.json 2>&1
---
11-09 night, owner override D062. No learner, no pay, no planner: the frozen start weights with their own pads held 1.5,
3.5 and 6.7 s (R517's command, seven processes, new seeds). Three pooled learners tonight learned what pays within seconds
and none of them reached further than this (R526, R527, R529); what carries a life up the route is still the long hold.
This run measures that reach at about seven times R525's exposure and records the frames of the lives that get highest,
so the next build - credit or pay that reaches over minutes - can be read against it. It ends by itself; nothing depends
on it tonight.
