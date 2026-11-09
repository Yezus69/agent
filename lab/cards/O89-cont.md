---
id: O89-cont
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Continued from where O85 stopped - its weights, learner statistics, remembered spots and memory of past places - the rarity-paid learner keeps leaving familiar ground; with the mountain's foot now familiar, it climbs - more lives peak above 1,600 after landing and it comes closer to the summit than its shuffled twin continued the same way
falsifier: an instrument failure (a crash, ms per tick above 150, no solves, novelty pay at zero after warm-up, a continuation file not loaded), or no effect - over the 110 minutes the learn arm has no more lives peaking above 1,600 after landing than shuf AND a closest summit approach no nearer AND new course cells per course body-h at most 1.25 times shuf's (telemetry, evaluation only)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing; closest approach to the summit; new course cells per course body-h (scripts/climb_read.py); HUD stars as the exam
base_rate: O85 at 55 minutes - learn 1,698 cells vs shuf 1,544 at 15 course body-h each, 53 learn-only cells within 5,000 units of the summit vs 3, course time within 5,000 units 1.57 vs 0.35 percent, no life above 1,600
base_rate_source: R509
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only (first window at 15 live minutes); the planned end at 110 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  O=/home/yezus/agent/runs/lab/O85-learn/20261109-095333
  for a in learn shuf; do for f in net.pt writer.pt novelty.pt frontier.npz; do test -f $O/$a/$f || { echo "missing $O/$a/$f"; exit 1; }; done; done
  L="--frozen 1 --envs 32 --minutes 110 --ev-pay 0 --write-progress 0 --death-cost 0 --write 1000 --novelty-reward 0.001 --novelty-space state --lost-s 1000000 --seed 9351 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --device cuda:0 --gpus 0 $L --ckpt $O/learn/net.pt --write-from $O/learn/writer.pt --novelty-from $O/learn/novelty.pt --front-from $O/learn/frontier.npz > $LAB_RUN/learn.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuf --device cuda:1 --gpus 1 $L --write-shuffle 1 --ckpt $O/shuf/net.pt --write-from $O/shuf/writer.pt --novelty-from $O/shuf/novelty.pt --front-from $O/shuf/frontier.npz > $LAB_RUN/shuf.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/learn $LAB_RUN/shuf > $LAB_RUN/climb.json 2>&1
  for r in learn shuf; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-09 day, owner override D061 (target: Big Bob-omb on the Summit), 0 Codex, no teacher, judge or LLM. O85's rarity-paid
learner reached the foot of the mountain on its own (contact sheet runs/lab/arrow-2026-11-09/O85_learn_closest.png: Mario
running and jumping at the white rock slopes, heights 660-950, 3,010 units from the summit) - ground its shuffled twin barely
touched. This continues both arms with everything they learned (the charter's 'learned state accumulates'), so the mountain's
foot is already familiar and stops paying. Runs beside O86-learn's learn/full and O88-shuf (two processes on GPUs 0 and 1).
