---
id: O86-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Paid each tick for the rarity of where it is (its standardized trunk state against a habituating memory of all bodies' past states, R505), the closed-form learner learns to leave the ground it already covers - so over the run its bodies reach more new 200-unit course cells, climb higher after landing and come closer to the summit than the same learner whose credit is shuffled across bodies
falsifier: an instrument failure (a crash, ms per tick above 150, no solves, novelty pay at zero after warm-up), or no effect - over live minutes 55-110 the learn arm's new course cells per course body-h at most 1.25 times the shuffled twin's AND no more lives peaking above 1,600 after landing AND a closest summit approach no nearer (telemetry, evaluation only)
primary: new course cells per course body-h in the second half; lives peaking above 1,600 and 2,000 after landing; closest approach to the summit (scripts/climb_read.py curves); HUD stars; post pounds and deaths as diagnostics
base_rate: O80, frozen, three engines - cells saturate near 1,800, 0-50 new per 15 minutes after minute 45; at most 1 life above 1,600; closest approach 3,855
base_rate_source: R500
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only (first window at 15 live minutes); the planned end at 110 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  L="--frozen 1 --envs 32 --minutes 110 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --novelty-reward 0.001 --novelty-space state --lost-s 1000000 --seed 9332 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --device cuda:0 --gpus 0 $L > $LAB_RUN/learn.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuf --device cuda:1 --gpus 1 $L --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/full --device cuda:2 --gpus 2 $L --novelty-progress 1 > $LAB_RUN/full.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/learn $LAB_RUN/shuf $LAB_RUN/full > $LAB_RUN/climb.json 2>&1
  for r in learn shuf full; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-09 day, owner override D061 (target: Big Bob-omb on the Summit), 0 Codex, no teacher, judge or LLM. O80: however the
frozen engine picks goals, bodies saturate at about 1,600 cells - the policy, not the goal choice, stops them. So the policy
must learn to cross into new ground. The pay is rarity of place: a body is paid for being somewhere few states like it have
been seen and charged a little for familiar ground (0.001 per SD per tick, a third of R497's precursor pay); it habituates,
because a place the learner keeps visiting fills the memory and stops paying (R497's fixed sense could be farmed). Stars still
pay 50, coins 0.1, deaths 0. The shuffled twin gets the same pays credited to other bodies' decisions (--write-shuffle).
'full' also steers the practice engine by the same rarity (exploratory, no claim from it alone). The frozen engine's read is
O83's base arm, run at the same time. O84-trace checks the plumbing. O86 is O85 on a second seed (9332), run beside it to double the power of the learn-vs-shuffled read; the two cards are pooled.
