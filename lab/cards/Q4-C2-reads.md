---
id: Q4-C2-reads
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Four frozen reads of C1's final learn checkpoint (u167257, the frozen parent Q4 names for C2) on seeds 9001-9004 give C2's frozen-copy lines on 192 distinct lives - the primary (bodies above y 1,600 within 5,000 of the summit plateau after the landing and before a first death), course entries and castle reach before a first death.
falsifier: A read crashes twice or leaves out the depth fields; the four seeded reads come out identical (the seed not reaching the game); or the looked-at sheet shows counted high points that are entry drops or heights after a first death.
primary: per read, bodies above y 1,600 within 5,000 of the summit plateau after the landing and before a first death (scripts/ladder.py mount), of 48; beside it course entries and castle reach before a first death, closest summit approach, deaths
base_rate_source: R240
base_rate: 0
effect: none - an instrument; C1's last four reads of the learn arm (seed 9001, u162785-u166165) had 0 of 192 on the mountain above 1,600, course 180, castle 180
exposure_body_hours_per_arm: 19.2
p_success: 0.9
codex_budget_pct: 0
max_hours: 1
stop: a crashed read (the watcher retries once); otherwise all four reads
arms:
  - name: frozen
    baseline: q4_c1_learn
    what: C1's learn arm final checkpoint runs/lab/Q4-C1/20261030-120852/learn/learner.pt (u167257, sha256 32d1abfa...), read four times from power-on, 48 bodies x 6 game-minutes lock-step, plan 1, presses held at 0.75, on cuda:2 like every C1 read, seeds 9001, 9002, 9003 and 9004
command: |
  P=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn/learner.pt
  for s in 9001 9002 9003 9004; do
    ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref c1_learn_s$s=$P --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $s --plan 1 --stick 0.75 > ../watch_$s.log 2>&1
  done
---

**Why.** Q4 names C1's learn arm as C2's frozen parent. The watcher read C1's checkpoints every 5 minutes on seed 9001 only, and
never read the final learner.pt (u167257, saved at the end with its replay). Frozen reads are deterministic per checkpoint and
seed (R238), so the frozen copy needs four seeds, as Q4-C0-reads did for q4_parent. Scored with
`scripts/q4.py --primary mount` like every Q4 read.
