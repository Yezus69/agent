---
id: O103-dump
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: A recorded hour of the frozen start weights under held pads - frame tokens, trunk states, pads, lives and every pay, beside true positions for evaluation - holds enough climbs (10 or more lives above 1,600 after landing) to fit a critic that sees minutes ahead and a place sense the camera cannot move, and to read both offline against true reach before either is paid live
falsifier: an instrument failure (a crash, an arm without course entries, dump chunks missing or unreadable, ms per tick above 150); or too few climbs - fewer than 5 lives above 1,600 after landing across the nine arms (telemetry, evaluation only)
primary: dump chunks per arm and their shapes; lives peaking above 1,600 / 2,000 / 3,000 after landing per course body-h by arm (scripts/climb_read.py); ms per tick with the dump on
base_rate: R530 - held pads put 26 of 879 course lives above 1,600 in 453 body-h (1.5-s holds 13 of 543 course lives, 3.5-s 8 of 246, 6.7-s 5 of 90)
base_rate_source: R530
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.85
stop: instrument failures only (first window at 5 live minutes - nine arms ticking, the first dump chunks readable with tokens every third tick); the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ONE_GAMMA=0.9995
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged/net.pt
  C="--frozen 1 --envs 32 --minutes 60 --archive 1 --dump 3 --ev-pay 0 --death-cost 0 --write 0 --lost-s 1000000 --plan off --ckpt $S --restart-every 30"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-quantile 0.1 --pay-window 200"
  P=~/venvs/gpu/bin/python
  k=0
  A="b09a b33a b67a b09b b33b b67b b09c b09d b09e"
  for a in $A; do
    case $a in b09*) M="--bout 0.09 --bout-spread 3.3";; b33*) M="--stick 0.97";; b67*) M="--stick 0.985";; esac
    $P scripts/one.py --run $LAB_RUN/$a --device cuda:$((k % 3)) --gpus $((k % 3)) --seed $((9601 + k)) $C $D $M > $LAB_RUN/$a.log 2>&1 &
    k=$((k + 1))
    sleep 20
  done
  wait
  R=""
  for a in $A; do R="$R $LAB_RUN/$a"; done
  $P scripts/climb_read.py $R > $LAB_RUN/climb.json 2>&1
  $P scripts/move_read.py $R > $LAB_RUN/move.json 2>&1
---
11-10, owner override D063 (the D062 line: "Build the critic that sees minutes ahead as the next step."). No learner, no
planner, no LLM. 0 Codex.

Why a recording first. Last night's runs kept small frames, pads and positions - not the tokens and trunk states the agent
itself has each tick - so nothing recorded so far can fit or test a critic or a sense on held-pad play. And R530's read of
O101-far says what the critic must be fed: the pay the pooled learner had does not see the climb (the eight lives above
1,600 were paid at or below a median life), so a critic of that pay sees nothing on the mountain however far it looks.

What it records (scripts/one.py Dump, --dump 3): per tick the trunk state (768, float16), the executed pad, whether a new
decision was drawn, life id, lit, the scalar senses, the place-rarity sense and its low-tenth, and every pay event with its
row; the frame tokens every third tick. True positions go to telem/ as always, for evaluation only (H1).

Arms: five with the pooled learner's own held decisions (--bout 0.09 --bout-spread 3.3, the frozen twin's play), two with
3.5-s holds and two with 6.7-s holds (R530: longer holds go higher per course hour). The place-rarity pay sense of O101 is
computed and recorded but trains nothing.

What it is for, next: (1) a critic that is not linear in the trunk state, fit on own held-decision play, read offline -
does its change over one held decision rank with true progress up the route where the linear critic's does not; (2) a
place sense fit from the agent's own pads (moments between which the stick stayed still are one place whatever the camera
did), read offline - does a life's record in it rank the climbing lives on top. Then both live against a frozen twin.
