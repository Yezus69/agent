---
id: O74-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: A conditioned reinforcer learned from the agent's own stars teaches the learner what a 3-s plan cannot see. The closed-form learner (continuing R474's merged statistics, HUD coin and star pays, death cost 0), paid each lit tick 0.003 times the precursor sense standardised by its running statistics, learns to spend more of its course time in the Chain Chomp's area and to pound the post more than the same learner paid the same-sized reward from the sense with its coefficients shuffled
falsifier: an instrument failure (a crash, ms per tick above 120, no solves, writer pay at zero), or the reward does not move play - pooled over both seeds, over live minutes 50-100, the phi arms' share of course time within 1,000 units of the post (telemetry, evaluation only) is at most 1.25 times the rand arms' and their post pounds per course body-h have a 90 percent window-bootstrap CI against rand that includes 1.0
primary: share of course time within 1,000 and 300 units of the post and post pound landings per course body-h, phi arms pooled vs rand arms pooled, second half of each run (scripts/arm_compare.py --half 1); releases, seconds from release to star and HUD stars per body-h as diagnostics. No claim; the frozen read of the learned weights after this card is the read
base_rate: course time within 1,000 units 13.5-15 percent, post pounds 0.8-1.0 per course body-h, releases 2-4 per 100 body-h
base_rate_source: R486
max_hours: 2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v2/precursor.pt
  test -f $P || { echo "missing $P"; exit 1; }
  L="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --star-window 12000 --precursor $P --precursor-pay 0 --precursor-reward 0.003"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/phi_a --device cuda:0 --gpus 0 --seed 7421 --archive 1 $L > $LAB_RUN/phi_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_a --device cuda:1 --gpus 1 --seed 7421 --archive 1 $L --precursor-rand 1 > $LAB_RUN/rand_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/phi_b --device cuda:2 --gpus 2 --seed 7422 $L > $LAB_RUN/phi_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_b --device cuda:2 --gpus 2 --seed 7422 $L --precursor-rand 1 > $LAB_RUN/rand_b.log 2>&1 &
  wait
  for r in phi_a rand_a phi_b rand_b; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_phi_a.json $LAB_RUN/post_read_phi_b.json --b $LAB_RUN/post_read_rand_a.json $LAB_RUN/post_read_rand_b.json --half 1 > $LAB_RUN/compare_half.json 2>&1
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_phi_a.json $LAB_RUN/post_read_phi_b.json --b $LAB_RUN/post_read_rand_a.json $LAB_RUN/post_read_rand_b.json > $LAB_RUN/compare.json 2>&1
---
11-09 night, 0 Codex, no teacher, judge or LLM. Why: O73's interim numbers (planning only) showed the planner term does not
move bodies toward the Chomp area: the sense is high there and almost flat elsewhere, so a 3-s imagined step far away sees no
rise. As a per-tick reward the sense lets the learner's 33-s critic spread value over the approach (TD bootstrapping), and the
actor can learn presses that imagination ignores (R449-R452). A per-tick reward is not cancelled by the critic the way a
potential-shaped pay is (R487). Centred, so death stays neutral (a death cost made the learner avoid the Chomp, R466/R467).

The sense v2: scripts/precursor.py, tau 6000, on every star window so far (O68 and O73), launched only if the four
leave-one-star-out reads set for v1 pass again (runs/lab/precursor-2026-11-08/v2/precursor.json). rand: the same sense with its
coefficients shuffled, standardised the same way, so both arms get a reward of the same size and only the direction differs.
Seeds 7421 (the 4090s) and 7422 (the PRO 5000), each pair matched in speed. Each arm saves its learned net.pt; the frozen read
(O75) plays those weights with no sense and no reward.
Amended 11-09 00:34 before launch: the reward waits 3,000 lit ticks for its running statistics (9e1ff474; O74-trace R494 found a tiny early spread blowing it up). First-window check: pay starts after the warm-up and its sum per row stays within a few units of zero in both arms.
