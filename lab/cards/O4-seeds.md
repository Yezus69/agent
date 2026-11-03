---
id: O4-seeds
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The v3 search's lift is not one seed's luck. On O3-run's final learn network (o3_learn) it reaches the frontier from power-on in more of 192 lives (seeds 9001-9004, s9001 from R358) than the old fixed-floor search did on the same network and seeds (66 of 192, R359). Read beside it, with v3 search on both - does the trained network beat O3-run's start network (one_o1_s), so that 4 hours of learning shows in play with the search the long run would use?
falsifier: Pooled over seeds 9001-9004, v3 search on o3_learn does not exceed 66 of 192 at one-sided Fisher p < 0.05; or a read fails.
primary: bodies reaching the frontier (within 300 u of the Chain Chomp's post or above y 1,600) in 6 game-minutes from power-on, 48 bodies per seed, seeds 9001-9004 pooled - o3_learn with v3 search against R359's old-search reads of the same network; o3_learn against one_o1_s, both with v3 search; beside them castle before a first death, deaths, within 150 u, stake-top episodes, pounds on the post
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.55
stop: instrument failures only; the planned read is the pooled counts
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/core/baselines/o3_learn.pt
  O=/home/yezus/agent/runs/core/o1/S_net.pt
  r() { ~/venvs/gpu/bin/python scripts/squirrel_watch.py --envs 48 --minutes 6 --stick 0.75 --reader /home/yezus/agent/runs/core/senses/reader.pt --driver one.py --extra "--plan all --horizon 10" --delay $5 --device cuda:$1 --gpus $1 --seed $2 --ref "$3=$4" --out $LAB_RUN/s$2 > $LAB_RUN/$3_s$2.log 2>&1; }
  ( r 0 9002 learn $L 0; r 0 9002 start $O 0; r 0 9001 start $O 0 ) &
  ( r 1 9003 learn $L 60; r 1 9003 start $O 0 ) &
  ( r 2 9004 learn $L 120; r 2 9004 start $O 0 ) &
  wait
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/s$s --out $LAB_RUN/s$s/grow_read.json > /dev/null 2>&1; done
---

Session 2 of 11-02. O3-run's 4 live hours did not raise the frontier with the old search (R359, 66 vs 71 of 192); on s9001 the v3
search on the same network reached 25 of 48 against 13 (R358). Before any long run of the complete system (v3), this read says
whether the lift holds across seeds and whether the trained network beats its start once both plan with v3. Three GPUs, two or
three reads each, about 11 minutes. The lanes start a minute apart: the first launch (22:22) started three reads at once, they
picked the same game ports (squirrel_watch.py --delay warns of this) and two hung; stopped at 2 minutes, nothing read.
