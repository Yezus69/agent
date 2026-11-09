---
id: O96-bout
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: With its own pads held (a mix of short and long holds, a learned tempo), paid only for a life's records on the pooled-token place sense plus its HUD, and learning by steps that add up and are written only as far as two halves of the bodies agree - credit per held decision, over minutes, and by selection among whole lives - the agent's lives reach further up the mountain over the run than the same weights frozen under the same holds and than a twin whose credit goes to other bodies' decisions; and the frozen pure long holds repeat R517's reach
falsifier: an instrument failure (a crash, ms per tick above 150, record pay at zero after 20 lives, no life selected, a frozen arm whose layer moved); or no learning effect - over live minutes 50-100 the learn arms have no more lives peaking above 1,600 and 2,000 after landing per course body-h, no closer summit approach and no more course cells than hold and shuf; or no replication - hold03 with about five times R517's exposure has no life above 2,000 after landing (telemetry, evaluation only)
primary: lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h, closest summit approach, course cells, HUD stars (scripts/climb_read.py curves); walking, pound, first-person and still shares and press rates by 15-minute window (scripts/move_read.py); write.agree, agree_long, agree_life and logit_rms by arm (run logs)
base_rate: R517 - frozen O56 weights, 20 live minutes - holds 0.44 / 1.5 / 3.5 s gave lives above 2,000 after landing 0 / 1 / 1 in 13.9 / 14.1 / 8.7 course body-h, closest 4,240 / 3,880 / 2,805, cells 2,002 / 2,471 / 2,154; before today no arm above about 1,760 and the closest 3,855
base_rate_source: R517
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only (first window at 15 live minutes - solves, steps, lives selected, record pay, the three agreements learn vs shuf, frozen layers unmoved, ms per tick); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  for f in net.pt writer.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  test -f /home/yezus/agent/runs/core/senses/token_stats.pt || { echo "missing token stats"; exit 1; }
  C="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off --seed 9411"
  M="--bout 0.09 --bout-spread 3.3 --restart-every 10"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-smooth 0.99"
  W="--write-life 1 --write-long 1800"
  P=~/venvs/gpu/bin/python
  $P scripts/one.py --run $LAB_RUN/learn --device cuda:0 --gpus 0 $C $M $D $W > $LAB_RUN/learn.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/learn2 --device cuda:1 --gpus 1 $C $M $D $W --write-window 36000 --write-step 1.5 > $LAB_RUN/learn2.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold03 --device cuda:2 --gpus 2 --frozen 1 --envs 32 --minutes 100 --seed 9411 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --lost-s 1000000 --plan off --ckpt $S/net.pt --stick 0.97 > $LAB_RUN/hold03.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/shuf --device cuda:0 --gpus 0 $C $M $D $W --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold --device cuda:1 --gpus 1 $C $M $D --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/hold07 --device cuda:2 --gpus 2 $C $D --bout 0.07 --bout-gate 0 --write-step 0 > $LAB_RUN/hold07.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/tick --device cuda:2 --gpus 2 $C $M $W --write-progress 0 --novelty-reward 0.001 --novelty-space state > $LAB_RUN/tick.log 2>&1 &
  wait
  $P scripts/climb_read.py $LAB_RUN/learn $LAB_RUN/learn2 $LAB_RUN/shuf $LAB_RUN/hold $LAB_RUN/hold03 $LAB_RUN/hold07 $LAB_RUN/tick > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $LAB_RUN/learn $LAB_RUN/learn2 $LAB_RUN/shuf $LAB_RUN/hold $LAB_RUN/hold03 $LAB_RUN/hold07 $LAB_RUN/tick > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no planner, no practice engine, no frontier
memory. One mechanism, read against its own controls; every arm starts from the weights R517 held (O56's merged coin
learner).

The mechanism. A decision is a drawn pad that is held. Each hold draws its own switch chance between 0.027 and 0.3 per
tick (0.3 to 3.7 s; R517: short holds steer the castle, long holds carry up the slope), shifted by a learned tempo and by
the critic's recent surprise. Pay is the agent's own: a life is paid when its 10-s smoothed rarity on the pooled-token
place sense passes its own best so far, by the share of recent lives that never got there (R519; records cannot be farmed
by standing, pounding or first-person view, which every per-tick rarity pays, R518), plus coins 0.1 and a star 50; deaths
cost nothing. Credit reaches a decision three ways, each forming its own step: across its hold and the next few decisions
through the critic's TD error; over the minutes that follow, against the usual pay per tick, with no critic; and by
selection among whole lives - when a life ends, everything it chose is credited with how much more it was paid than its
peers' recent lives. That last one is Price's equation written as a policy gradient: the change is the covariance of a
life's fitness with what it chose. A step is written only as far as two independent halves of the bodies agree on it -
what does not replicate is not inherited - and steps add up, inside a trust region per window and 3.0 RMS in all.

Lives. In O93-trace bodies under held pads died too rarely to give record pay its 20 peer lives inside an hour, so the
mixed-hold arms play 10-game-minute lives from power-on (--restart-every 10): about 600 lives per arm for the pay's
reference and for selection, and the whole route practised from the start each time, as the frozen reads play it. The two
pure-hold arms keep R517's 60 minutes.

Arms. learn (10-minute actor window, at most 0.5 RMS per window) and learn2 (60-minute window, at most 1.5); shuf (learn
with every body's pays credited to another body's decisions and lives); hold (the same holds and pay, actor and tempo
frozen, critic live for the gate); hold03 (R517's 3.5-s arm, the same command on a new seed, about five times its exposure) and hold07 (pure 1.5-s holds
through the new code path, gate off, frozen); tick (the learner on 11-09's per-tick trunk-state rarity pay, to see what that pay teaches a learner that can
follow it). The old system's numbers from the same start are O85-O91's.

What would count. Replication: hold03 puts lives above 2,000 again. Learning: the learn arms' second-half reach above
hold's and shuf's, with agreement above shuf's on at least one credit path. Honest odds: replication 0.75, a learning
effect on reach inside 100 minutes 0.25, a life on the summit plateau 0.07, a star 0.01-0.02.
