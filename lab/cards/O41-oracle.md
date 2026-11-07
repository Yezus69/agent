---
id: O41-oracle
question: Q4
kind: instrument
diagnostic: oracle
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Rung B0 for the pound, run clean. O39-oracle was void because its event head, trained on the oracle's 27 labels, fired on ground pounds anywhere and its provisional pay (0.3, taken back only by Terra, who was off) paid 2169 of them (R457, R458). With the event head's pay and its win-stay repeats switched off, the only pound pay is the quarantined telemetry oracle - 3.0 for each pound landing on the Chain Chomp post, labelled a verified step for self-imitation, the 30 s before it kept in the success store. If the outcome sense is what blocks the precise act, the same heads-only learner (trunk frozen, which keeps the route, R456) told every true landing makes a frozen player that pounds the post more than the start network
falsifier: both oracle networks' pound landings on the post per body-h, read frozen in real time from power-on with no oracle and no LLM (card O42-read), at or below the start network's at the same seed (12 landings in 23.7 body-h, 0.51 per body-h, O38-trunk read_start) - then even a perfect outcome sense does not teach this learner the pound in 90 minutes of its own play and the learner or its exposure blocks, not the sense; an instrument failure (a crash, a non-finite loss, under 1 update per second, the oracle firing fewer than 10 times in an arm, any event-head pay)
primary: pound landings on the post per body-h in frozen real-time play from power-on at seed 9191, each oracle network against the start network (O38-trunk read_start) and the control network (O39-oracle control, read in O40-read, whose event head never fired, so its run matches these switches); supported at 2x the start network's landings or more with castle and course reach within 25 percent of its, in at least one arm and not reversed in the other; beside it pound lives, post-top lives, stake-top episodes, ground pounds in the course, deaths and still share; during learning the oracle's firings and stake-top episodes by 20-minute window (diagnostics)
max_hours: 1.9
codex_budget_pct: 0
p_success: 0.2
stop: instrument failures only; the planned end at 90 live minutes of learning (the frozen reads are card O42-read)
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  M=/home/yezus/agent/runs/lab/O27-coach/20261106-162027/learn/reserve.npz
  H="pi.,eff.,v.,rew.,dead.,pain.,prog.,sense.,adv.,ev.,place.,q.,cf.,goal.,gn.,dyn.,dyn2.,dec.,inv."
  C="--envs 32 --minutes 90 --ckpt $S --keep-min 20 --device cuda:2 --gpus 2 --judge-every 0 --mem 1 --archive 1 --cap 900000 --vault 50000 --reserve 200000 --reserve-from $M --reserve-share 0.5 --awr-pos 1 --ent-floor 1.2 --train-only $H --oracle-pound 3.0 --ev-pay 0 --win-ev 2"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/a771 $C --seed 771 --learn-device cuda:0 > $LAB_RUN/a771.log 2>&1 &
  sleep 30
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/a772 $C --seed 772 --learn-device cuda:1 > $LAB_RUN/a772.log 2>&1 &
  wait
  for r in a771 a772; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 20 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 06:00, 0 Codex. The clean rerun of O39-oracle's oracle arm, at its seed (771) and a second seed (772) on the second 4090;
O39's control stands as the control. Only two switches change: --ev-pay 0 (no event-head pay) and --win-ev 2 (no win-stay
repeats from the event head). Quarantined (D004): these networks and stores are never a parent, baseline or input.
