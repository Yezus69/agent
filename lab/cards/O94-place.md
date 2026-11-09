---
id: O94-place
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: A place sense fit on the agent's own recorded frames - moments up to 3 s apart in one life match, moments more than 15 s apart in the same life do not - ignores what changes within seconds (camera presses, jumps, pounds, first-person view) and keeps the place, so rarity in it rises on new ground and not on in-place acts; the trunk-state rarity paid on 11-09 does the opposite
falsifier: on held-out bodies and on another day's run, rarity in the fit sense still scores in-place acts above new ground - mean rarity z of ground pounds or first-person view at least that of the newest 10 percent of ground - or its rank correlation with true place rarity stays under 0.4, or its near-far place AUC is under the untrained net's (telemetry for evaluation only)
primary: mean rarity z-score by what Mario is doing and by true novelty of the ground (top 10 and 1 percent), Spearman of rarity with true place rarity, near-far AUC across lives - held-out bodies of O18-dense and all of O13-train
base_rate: the standardized trunk state on 8 star windows - ground pound +0.41, first-person +0.36, walking -0.24, fast -0.30, newest 10 percent of ground +0.07, newest 1 percent +0.60, Spearman 0.22; near-far AUC 0.92
base_rate_source: R505
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.5
stop: the planned end, 6,000 updates
command: |
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  R=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/place.py $LAB_RUN/place $R/O18-dense/20261106-042245/learn --test $R/O13-train/20261105-122530/learn --net $R/O90-gen1/20261109-133559/start/net.pt --steps 6000 --dev cuda:2 > $LAB_RUN/place.log 2>&1
---
11-09 evening, owner override D062. Offline, no game time, 0 Codex. Reading the weights the rarity learners wrote showed
first-person view and camera-right rising; scoring the pay on recorded states (scratch read, 8 star windows, memory from 4,
queries from 4) showed why - rarity of the standardized trunk state pays in-place acts more than new ground and charges
walking. R505's own-play place embedding failed (AUC 0.54) because it took trunk states, which carry the clock and the HUD
scalars, with negatives from other lives: the contrast was won by slow cues. This fit differs in the two places that
decided that: the input is the frame alone (the agent's 15x20x64 tokens, no clock, no scalars), and the negatives are
moments of the same life at least 15 s away, so a cue that is constant over a life cannot win. Control senses read the same
way: the untrained net and the one network's own frame embedding.
