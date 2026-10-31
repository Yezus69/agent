---
id: Q4-P1-supply
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Where the agent's own frontier detector fires (a readout of its world-model state trained on the places Terra itself chose as the frontier from its own reviews - the lower white slope and the lift landing), randomized practice segments - generic motor variations of the frozen habit (a no-button commitment, a run-up, a steered commitment, a jump rhythm), chosen by a logged coin and tuned by CEM on the agent's own 5-s record of its progress sense - reach the mountain's path region more often per segment than the habit's own segments at the same states, with the habit frozen (q4_c1_learn) and no weights changed.
falsifier: In the tuned arm, practice segments that start on the white slope (telemetry, evaluation only) enter the path region (scripts/frontier.py - within 5,000 of the summit plateau, y below 1,600, x below 3,000) no more often than control segments that start there (one-sided Fisher p at or above 0.05), and their mean peak height gain over the first 5 s is not above the control's; or the instrument breaks - a crash, segments not logged or not settled, practice pads not executed as generated (B, Z and camera buttons must be off in practice segments), the detector firing in the commute (grounds, castle, lobby, painting room) more than once per 10 body-minutes, or deaths per practice segment above 1.5 times the control's.
primary: none - an instrument (D005 - practice segments are a tool; nothing here passes a rung). Read beside it, per arm, from scripts/drill_report.py (telemetry for evaluation only) - path-region entries per segment that starts on the slope, practice against control, one-sided Fisher; mean peak height gain over 5 s; deaths; the same by family and by 15-minute block; the tuned arm's practice rate against the blind arm's; contact sheets of the best practice and control segments, looked at.
base_rate_source: R250
base_rate: 0
effect: none - an instrument. Base rates from recorded play (analysis, scratchpad checks A4) - 1.66 percent of slope attempts reach the path start or y 900, 0.82 percent land in the path-start circle, 0.33 percent enter the path region, and 44 of 61 path-region entries in C1 came from a Bob-omb pushing Mario; unpushed 0.16 percent. Entry speed separates successes at AUC 0.76 and every A, B or Z press on the slope costs 46, 130 and 212 units of height at 2 s.
exposure_body_hours_per_arm: 60
p_success: 0.3
codex_budget_pct: 0
max_hours: 1.5
stop: a crash, a broken first window (at about 10 minutes - segments logged and settling in both arms, practice pads equal to the generated ones on a printed sample, the detector firing on looked-at slope frames and not in the commute), the disk below 20 GB free, or the 45-minute cap; then drill_report.py on both arms
arms:
  - name: tuned
    what: q4_c1_learn frozen (no learner, no thinker), 32 bodies on cuda:0, presses held at 0.75 outside segments, game restarts every 6 game-minutes; --drill 1 with the frontier detector runs/lab/Q4-practice-prep/elig.npz (its own threshold, 1-s smoothed), rho 0.5, families commit/follow/runup/hop, segment outcome = the best rise of the 1-s smoothed progress sense within 5 s of the segment's start minus 1.0 for a sensed death within 22 s, CEM batch 24 elite 6, each family at least one batch before Thompson choice
  - name: blind
    what: identical with --drill-shuffle 1 - CEM and the family choice see outcome-free scores, so its practice parameters stay random; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  C=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  E=/home/yezus/agent/runs/lab/Q4-practice-prep/elig.npz
  A="--frozen 1 --ckpt $C/learner.pt --seed 21 --goals 0 --plan 1 --stick 0.75 --envs 32 --restart-every 6 --archive 0 --gpus 2 --frames 1 --old 0 --drill 1 --drill-elig $E --drill-rho 0.5 --drill-window 50 --drill-cool 30 --minutes 45"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../tuned $A --device cuda:0 > ../tuned.log 2>&1 &
  p1=$!
  sleep 30
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../blind $A --drill-shuffle 1 --device cuda:1 > ../blind.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  ~/venvs/gpu/bin/python scripts/drill_report.py --run ../tuned > ../tuned_report.log 2>&1
  ~/venvs/gpu/bin/python scripts/drill_report.py --run ../blind > ../blind_report.log 2>&1
---

**Why this instrument.** The record's learner only selects behaviour that already happened (self-imitation is 91-94 percent of the
actor's update; scratchpad reader reports). At the mountain the habit runs straight up the white slope (forward stick 92 percent of
ticks) and slides back; its own variation carries no technique signal beyond the state (check A4). The practice engine generates
behaviour on purpose: at the frontier the agent's own detector recognises, a logged coin either lets the habit act (control) or runs
a deliberate, coherent variation for 1.5-4 s; each segment is scored as a unit by the agent's own sense over 5 s, so the comparison
is a randomized experiment at the same states (check A1: credit regressed on closed-loop pads at 5-15 s is the policy's reaction, not
cause; a coin is not). CEM tunes each family's parameters on that contrast.

**H6.** Nothing here names the game: the families are generic motor variations of the habit (stick held or rotated, buttons off,
a run-up, a jump rhythm); the frontier is whatever places the thinker chose from its own reviews of the agent's own play, with the
agent's own statistics after each place (runs/lab/Q4-practice-prep: frontier.json, members.json, s2.jsonl); the detector is a ridge
readout of the world-model state on those labels (out-of-fold AUC 0.995, recall 0.86 at precision 0.93; per tick on C1's replay it
fires on 89 percent of slope ticks, 31 percent of east-hillside ticks, never in the commute).

**What it can and cannot show.** It measures supply: whether deliberate, tuned variation at the frontier reaches further than the
habit, with no learning in weights. A positive is the precondition for the learning card that distils winning segments into a
residual head on the frozen habit (D005: only that counts). A negative says the frontier is not a technique problem on this slope
(the recorded climbs came mostly from Bob-omb pushes) and direction must come from elsewhere (the thinker's "next" place).
