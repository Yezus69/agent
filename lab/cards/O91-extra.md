---
id: O91-extra
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Three more rarity-paid learners from O90-gen1's pooled start, each with a stronger push at the mountain's foot than O90's - (x1) 3x pay, a wider trust region and rarity steering together, (x2) 10x pay and a 3x trust region, (x3) as x1 with twice the practice time at each rare spot - double the generation's learning and find which push gets bodies above the foot, so that more lives peak above 1,600 after landing and come nearer the summit than O90's learners
falsifier: an instrument failure (a crash, ms per tick above 150, no solves, novelty pay at zero after warm-up, camera presses above 0.85 of all pads = the pay farmed through the camera); no gameplay falsifier - one generation's extra lineages, pooled with O90's into the next generation
primary: per learner - lives peaking above 1,600 / 2,000 after landing, closest approach to the summit, new course cells (scripts/climb_read.py), HUD stars; compared with O90's three learners over the same hours
base_rate: O85-O90 learners - at most 1-3 lives above 1,600, closest 4,396-4,509
base_rate_source: R513
max_hours: 2
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only (first window at 15 live minutes); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  G=$(ls -d /home/yezus/agent/runs/lab/O90-gen1/*/ | tail -1)
  S=${G}start
  for f in net.pt writer.pt novelty.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  L="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --write 1000 --novelty-space state --lost-s 1000000 --archive 1 --ckpt $S/net.pt --write-from $S/writer.pt --novelty-from $S/novelty.pt"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/x1 --device cuda:0 --gpus 0 --seed 9371 $L --novelty-reward 0.003 --write-cap 2.0 --novelty-progress 1 > $LAB_RUN/x1.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/x2 --device cuda:1 --gpus 1 --seed 9372 $L --novelty-reward 0.01 --write-cap 3.0 > $LAB_RUN/x2.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/x3 --device cuda:2 --gpus 2 --seed 9373 $L --novelty-reward 0.003 --write-cap 2.0 --novelty-progress 1 --practise 60 > $LAB_RUN/x3.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/x1 $LAB_RUN/x2 $LAB_RUN/x3 > $LAB_RUN/climb.json 2>&1
---
11-09 day, owner override D061 ("it needs to get a star and not just reach Bob-omb's mountain"), 0 Codex, no teacher. O85-O89:
rarity-of-place pay takes learners to the mountain's foot (R510, R511) but not up it, even continued with all learned state
(R512); at the foot the learner's policy change sits at its trust-region cap (O90 logit RMS 1.0), and the frozen weights alone do
not explore (R513), so the push has to be stronger while learning. Runs beside O90-gen1 (two learners per GPU, ~90 ms per tick);
its learners start from O90's pooled start, so all six merge over one base into the next generation.
