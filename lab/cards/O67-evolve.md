---
id: O67-evolve
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Selection by consequences needs heritable variation, and our bodies are clones that differ only in per-tick dice, so a star says nothing about the body that took it (Fisher - fitness rises at the rate of its heritable variance, ours is zero). If each body carries its own genome (4 rules 'in situations like this, prefer these presses and these practice moves', added to the policy's fast logits, the planner's proposals and the practice move values, RMS 0.6 logit and 0.15 act value) and every star the body reads off its own HUD copies its genome (mutated) over the 4 genomes with the fewest stars per body-hour, then the population plays visibly differently body to body without losing its base skills, and copies land where the rule says, across both processes of an arm
falsifier: an instrument failure - a crash, ms per tick above 120, a population that never writes its state, a star with eligible genomes that copies nothing, a copy that lands outside the rule (target not among the oldest starless, control copying the star-taker), or genomes that do not change play (per-body SD of the Z and A press rates in game minutes 10-30 at most 1.5 times the clones' 0.030-0.046 and 0.041-0.043 from O56's merged and frozen reads) or wreck it (course share of body time below 45 percent, clones 60 percent)
primary: per-body press-rate spread (archive, minutes 10-30) and course share (telemetry, evaluation only) against the clones; births per star and where they land (events.jsonl); stars, Chomp releases (lives with 3 post pounds, telemetry) and post pounds per body-h per arm as diagnostics. No claim; the night's next card continues the populations
max_hours: 2
codex_budget_pct: 0
p_success: 0.75
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/evolve-2026-11-08
  mkdir -p $P/evolve $P/control
  G="--frozen 1 --envs 32 --minutes 100 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --genomes 4 --genome-scale 0.6 --genome-qscale 0.15 --breed 4 --breed-min-age 1.0 --mutate 0.25 --jitter 0.1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/evolve0 --device cuda:0 --gpus 0 --seed 7101 --pop-dir $P/evolve --pop-proc 0 $G > $LAB_RUN/evolve0.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control0 --device cuda:1 --gpus 1 --seed 7101 --pop-dir $P/control --pop-proc 0 --breed-shuffle 1 $G > $LAB_RUN/control0.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/evolve1 --device cuda:2 --gpus 2 --seed 7102 --pop-dir $P/evolve --pop-proc 1 $G > $LAB_RUN/evolve1.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control1 --device cuda:2 --gpus 2 --seed 7102 --pop-dir $P/control --pop-proc 1 --breed-shuffle 1 $G > $LAB_RUN/control1.log 2>&1 &
  wait
  for r in evolve0 control0 evolve1 control1; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08 evening, 0 Codex, no teacher, judge or LLM. The owner asked for the core truth of how life learned without a teacher,
turned into code. Natural selection needs three things: heritable variation, selection by the real consequence of whole lives,
and heredity of the winner. The agent had none of the three: 32 identical bodies, credit only for the 33 s before each pay, and
no copying of what succeeded. This card gives each body a genome and lets only the agent's own sensed stars copy genomes.

Start: R474's merged coin learner (fast layer frozen, --write 0), the best no-teacher player in lock-step. Two populations of 64
(two processes each) share a directory each (runs/lab/evolve-2026-11-08/{evolve,control}): every process writes its genomes,
ages and stars to state_<proc>.pt and reads births addressed to it. Paired seeds: evolve and control processes use the same
seeds and GPUs of the same model, so both arms start with identical genomes and games; they differ only in who is copied once a
star arrives after the first body-hour (min age). Control: each star copies a random other body's genome (same count, same
targets rule). Saves are fresh per card, so every body can take the Chomp star in each card.

Expected stars: about 1.25 per 100 body-h without help (STATE 11-08: 2 in 160 body-h reflex off; R480-R484), about 115 body-h
per arm in this card, so 1-2 stars per arm and up to 8 copies; selection itself is read across the night's cards.
