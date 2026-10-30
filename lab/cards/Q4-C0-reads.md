---
id: Q4-C0-reads
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Q4's depth measure (the highest point after the landing and before a first death, and the closest approach to the summit plateau) reads true on recorded frames, and four frozen reads of q4_parent on seeds 9001-9004 give the frozen copy's primary and no-regression lines on 192 distinct lives.
falsifier: The scorer fails on a read or leaves the new fields out; the looked-at sheet shows a counted high point that is an entry drop, a height after a first death or a launch rather than a climb; the plumbing test passes with any of the three injected bugs; or the four seeded reads come out identical (the seed not reaching the game).
primary: per read, bodies above y 1,600 in the course after the landing and before a first death, of 48; beside it course entries and castle reach before a first death, closest summit approach, deaths
base_rate_source: R237
base_rate: 0
effect: none - an instrument; R237's last read (u125765) had 0 of 48 above 1,600, its comparison arm 2 of 432 over nine reads
exposure_body_hours_per_arm: 19.2
p_success: 0.9
codex_budget_pct: 0
max_hours: 1
stop: a crashed read (the watcher retries once); otherwise all four reads
arms:
  - name: frozen
    baseline: q4_parent
    what: R237's final checkpoint, read four times from power-on, 48 bodies x 6 game-minutes lock-step, plan 1, presses held at 0.75, on cuda:2 like every C1 read, seeds 9001, 9002, 9003 and 9004
command: |
  P=/home/yezus/agent/runs/lab/Q3-review2/20261030-095014/rev/learner.pt
  for s in 9001 9002 9003 9004; do
    ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref q4_parent_s$s=$P --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $s --plan 1 --stick 0.75 > ../watch_$s.log 2>&1
  done
---

**Why four seeds.** Frozen reads are deterministic for one checkpoint, one seed and one code version: R177's checkpoint, read on
seed 9001 as `learn_start` by Q3-practice2, -practice4, -practice5, -practice6 and -chooser4, gave castle 37, painting room 27,
deaths 7 and a moat share of 0.3576 every time. Four reads on seed 9001 would be one 48-life read counted four times. Then a
pooled Fisher test would treat 48 lives as 192: against an honest 0 of 48, 8 of 192 gives p = 0.16, not the 0.004 that 0 of 192
gives. Seed 9001 stays the read beside the learning arms; 9002-9004 add three independent samples of the same frozen policy.

**The depth measure (C0 a), checked before this launch on R237's recorded reads** (scripts/ladder.py `bob`, evaluation only):
- **Definitions.** The landing is the first course frame at y <= 50 before a first death; every entry falls from y 1,000 and
  lands 8 ticks later. The height counts course frames from the landing to the first death.
- **Reproduces the draft.** On R237's last read it gives the draft's numbers exactly: 40 landed, median 681, max 1,523, none at
  1,600 or above, summit median 5,764, 12 within 5,000.
- **Above 1,600 in the record.** The comparison arm (pairwise judge) put 2 bodies above 1,600 before a death: 1,607 at u116871
  and 2,094 at u122409, the latter reaching 2,941 from the summit.
- **Looked-at sheets.** The y tracks rise over 10-20 s, the largest one-tick rise 126-174 (one jump). On the frames, the 2,094
  life climbs the mountain's brown spiral path past the iron ball and the fence. The 1,518 and 1,523 tops are a grey rock pile
  and a green slope beyond the trench, and every landing tile shows y 0 at the start.
- **No re-entries.** No body in 564 course visits of R232/R237 re-entered the course before a first death; a re-entry could add
  only the 1,000 entry height, below 1,600.
- **The plumbing test** (scripts/tests/test_ladder.py) fails with each injected bug: the entry drop counted, frames after the
  first death counted, the landing off by one tick.
