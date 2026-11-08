---
id: O65-sense
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The one-shot star sense found stars but only a hand-written reflex walked to them, and the weights did not learn the walk (R481), which cannot carry to the rest of SM64. If the sense's view (which of 3x4 screen cells holds a steady, unhabituated sighting, and whether one does) is an input of the learned layer and its critic, then star pays teach the weights which pushes to make when a star is seen where, the reflex serving only as a training scaffold
falsifier: the learned layer's sense weights stay at zero (sense_norm 0 after the first star) or fewer than 3 stars over the three learners; or an instrument failure (a crash, the padded statistics failing to load or merge, ms per tick above 120)
primary: sense_norm and the learned pushes per cell after the hour (the trace), stars per body-h and per finished release of the three learners (reflex on as a scaffold; releases from telemetry, evaluation only). The claim is the next card's frozen read with the reflex off
max_hours: 2
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned end at 55 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O64-three/20261108-132400/merged
  L="--frozen 1 --envs 32 --minutes 55 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --star-reflex 1 --star-sense 1"
  for k in 1 2 3; do ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn$k --device cuda:$((k-1)) --gpus $((k-1)) --seed 991$k $L > $LAB_RUN/learn$k.log 2>&1 & sleep 20; done
  wait
  ~/venvs/gpu/bin/python scripts/merge_write.py $LAB_RUN/merged $B/writer.pt $LAB_RUN/learn1,$LAB_RUN/learn2,$LAB_RUN/learn3 --device cuda:0 --write 1000 --star-sense 1 > $LAB_RUN/merge.log 2>&1
  for r in learn1 learn2 learn3; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher, judge or LLM. The owner (11-08): the same code must take every SM64 star and beat the game, so a
hand-written behaviour cannot be the mechanism; SM64 stays the game. Base: O64's merged statistics (20.8 M rows), padded with
zeros for the 13 sense inputs (pad_stats; exact by test: equal to a learner whose sense never fired). The sense inputs are
scaled to 20 so the actor's per-decision ridge does not erase an input active on about 1 percent of decisions. The reflex
still pushes the stick during training; its pushes enter the statistics as decisions, so star pays credit them against the
sense input. Seeds 9911-9913.
