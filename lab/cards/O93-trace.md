---
id: O93-trace
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The held-decision learner runs on real play from the start of every 11-09 learner (O56's merged coin learner, the weights R517 held) with seven processes on three GPUs - the critic solves and its value reaches the switch gate, held decisions are credited, record pay on the pooled-token place sense reaches the learner, the two halves of the bodies each form a step, steps are written only as far as the halves agree and add up, the shuffled twin's halves agree less, and the frozen-actor twins' layers do not move
falsifier: a crash; ms per tick above 150; no solves or no steps in the learn arms after minute 4; record pay at zero after 20 lives; a learn-arm agreement not above the shuffled twin's over minutes 4-12; a hold arm whose policy layer moved (logit_rms changing); a gate with no spread (gate_sd 0) after warm-up
primary: write.steps, write.agree (learn vs shuf), write.logit_rms and tempo_rms, bout.switch and gate_sd, pay.up, ms per tick (run logs)
base_rate: none - a new code path; O85's lifetime writer reached logit RMS 0.77 in 82 minutes
base_rate_source: R510
max_hours: 1
codex_budget_pct: 0
p_success: 0.7
stop: instrument failures only; the planned end at 12 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  for f in net.pt writer.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  test -f /home/yezus/agent/runs/core/senses/token_stats.pt || { echo "missing token stats"; exit 1; }
  C="--frozen 1 --envs 32 --minutes 12 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --write-progress 1 --pay-smooth 0.99"
  P=~/venvs/gpu/bin/python
  $P scripts/one.py --run $LAB_RUN/learn --device cuda:0 --gpus 0 --seed 9411 $C $M $D > $LAB_RUN/learn.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/learn2 --device cuda:1 --gpus 1 --seed 9411 $C $M $D --write-window 36000 --write-step 1.5 > $LAB_RUN/learn2.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold03 --device cuda:2 --gpus 2 --seed 9411 $C $D --bout 0.03 --write-step 0 > $LAB_RUN/hold03.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/shuf --device cuda:0 --gpus 0 --seed 9411 $C $M $D --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:1 --gpus 1 --seed 9411 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold07 --device cuda:2 --gpus 2 --seed 9411 $C $D --bout 0.07 --write-step 0 > $LAB_RUN/hold07.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/tick --device cuda:2 --gpus 2 --seed 9411 $C $M --write-progress 0 --novelty-reward 0.001 --novelty-space state > $LAB_RUN/tick.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/learn $LAB_RUN/learn2 $LAB_RUN/shuf $LAB_RUN/hold $LAB_RUN/hold03 $LAB_RUN/hold07 $LAB_RUN/tick > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/learn $LAB_RUN/learn2 $LAB_RUN/shuf $LAB_RUN/hold $LAB_RUN/hold03 $LAB_RUN/hold07 $LAB_RUN/tick > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no planner. The trace of the card that follows
(the same command for 100 minutes).

What was learned before this trace, all today:
- R516/R517: the frozen start weights, with their own pads held 3.5 s instead of 0.3 s, walked up the ball path to 2,036
  and within 2,805 of the summit - past every record - while average travel did not rise and the castle got harder. The
  right hold differs by place, so the hold has to be learned.
- The weights the rarity learners wrote raise first-person view and camera-right. Scored on recorded states against true
  positions (evaluation only), rarity of the trunk state, of a fitted place net (O94, failed) and of pooled frame tokens
  all under-pay fast movement by 0.3-0.7 SD and over-pay first-person view by 0.2-0.9 SD beside the place; place explains
  0.2-0.3 of their variance. Paid per tick, a stronger learner would learn to stand and stare.
- The pooled tokens ('where': each token dimension standardized, pooled over the screen, nothing fit) tell near from far
  ground across lives at AUC 0.93 / 0.91, and a life's peak of its 10-s smoothed rarity ranks with how rare the ground it
  truly reached was at 0.46 / 0.44 (245 and 579 held-out lives).

So the mechanism under trace: each drawn pad is one decision, held until a switch whose chance is drawn per hold between
0.027 and 0.3 per tick (short holds to steer, long holds to carry), shifted by a learned tempo and by the critic's recent
surprise; a life is paid only when its 10-s smoothed place rarity passes its own best so far, by the share of recent
lives that never got there (records cannot be farmed by standing or staring), plus coins 0.1 and a star 50, deaths 0;
credit goes to each held decision across its whole hold; the actor's statistics are a 10-minute window and every solve
takes a step that adds up, written only as far as two halves of the bodies agree on it. Arms: learn (a 10-minute window, at most 0.5 RMS per window) and learn2 (a 60-minute window, at most 1.5), shuf (credit to other bodies' decisions), hold (actor frozen), hold03 and hold07 (R517's pure 3.5-s and 1.5-s
holds, actor frozen, five times R517's exposure in the full card), tick (the same learner on 11-09's per-tick
trunk-state rarity pay, to see what that pay teaches a learner that can follow it).
