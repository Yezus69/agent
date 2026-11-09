---
id: O73-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Animals learn long chains from rare rewards because cues that came before a reward become rewarding themselves (conditioned reinforcement). A linear precursor sense fit offline on the agent's own star windows (how soon its own HUD star followed each of its trunk states, validated leave-one-star-out) that pays the closed-form learner the discounted rise of that sense inside each life, beta (gamma phi' - phi), moves the learner toward the states that preceded its stars - the Chain Chomp's post, the pounds, the walk to the star - so it spends more time near the post and pounds it more than the same learner without the pay, and than the same learner paid another body's rise (yoked)
falsifier: an instrument failure (a crash, ms per tick above 120, no precursor pay or no solves in log.jsonl), or the pay does not move play - the precursor arms' share of course time within 300 units of the post (telemetry, evaluation only) over live minutes 50-100 is at most 1.25 times the plain arm's at the same seed and at most 1.25 times the yoked arm's at the same seed
primary: share of course time within 300 units of the post and post pound landings per course body-h (telemetry, evaluation only) in live minutes 50-100, per arm; releases (lives with 3 post pounds) and HUD stars per body-h as diagnostics. No claim; the frozen read of the learned weights after this card is the read
base_rate: course time within 300 units of the post 3.6-3.8 percent, post pounds 0.9 per course body-h, releases 3 per 100 body-h
base_rate_source: R486
max_hours: 2
codex_budget_pct: 0
p_success: 0.45
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v1/precursor.pt
  test -f $P || { echo "missing $P"; exit 1; }
  L="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --star-window 12000"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prec_a --device cuda:2 --gpus 2 --seed 7411 --archive 1 $L --precursor $P --precursor-pay 5 > $LAB_RUN/prec_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plain_a --device cuda:2 --gpus 2 --seed 7411 --archive 1 $L > $LAB_RUN/plain_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prec_b --device cuda:0 --gpus 0 --seed 7412 $L --precursor $P --precursor-pay 5 > $LAB_RUN/prec_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/yoked_b --device cuda:1 --gpus 1 --seed 7412 $L --precursor $P --precursor-pay 5 --precursor-yoke 1 > $LAB_RUN/yoked_b.log 2>&1 &
  wait
  for r in prec_a plain_a prec_b yoked_b; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08 night, 0 Codex, no teacher, judge or LLM. Why: R486 found the genomes too weak for selection over about 15 stars a night,
and a star still pays the 33-s critic only for the last half-minute before it. The precursor turns each own star into a dense
pay for every state that led to it. It is general: "the states that came before my own reward" names no game, object or place.

The sense: scripts/precursor.py on the night's star windows (O68 on, the star-taker's trunk states with label exp(-time to its
star / tau), two random other bodies' and its own earlier lives' states as zeros), fit on fast_x of the merged net, the same
features the learner uses. Launched only if its leave-one-star-out reads pass, set before the fit: median AUC last minute vs
other bodies >= 0.85, last minute vs own earlier lives >= 0.75, Spearman of the sense with nearness to the star inside the star
life >= 0.3, rise last minute minus the life's early half > 0.1 (runs/lab/precursor-2026-11-08/v1/precursor.json).

The pay: beta 5 per unit of the sense (tick-to-tick jitter about 0.02, so pay noise about 0.1 per tick; a star pays 50), only
between lit ticks of one life, so a fade or a death never charges or pays the drop (O73-trace, 611014f7, 053077bb). Arms on
paired seeds and matched GPUs: prec_a vs plain_a on the PRO 5000 (seed 7411), prec_b vs yoked_b on the 4090s (seed 7412). All
continue R474's merged statistics with HUD coin and star pays, death cost 0, so the precursor pay is the only difference. Each
arm saves its learned net.pt for the frozen read and records star windows for the next fit.
