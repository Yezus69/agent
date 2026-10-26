---
id: Q2-C1-learn
question: Q2
kind: learning
author: claude-opus-5-5 (session d5d5e7fd, Q2 C1; the owner approved launch after the latency and game-over fixes, 10-26 00:03)
charter: e33685e62074
hypothesis: From power-on with the thinker off, the Q2 learner (couch.agent.climb), trained for 600 game body-hours from the f5_sol parent on its own sensed level changes and deaths, reaches the painting room in more frozen real-time reads than the frozen parent and than its shuffled-outcome twin trained the same way.
falsifier: At 600 game body-hours the learn arm's share of 80 reads reaching the painting room is not above both the frozen parent's and the shuffled twin's (one-sided Fisher p >= 0.05 against either); or learn's per-life painting-room rate is not above frozen's in power-on lives and in respawn lives separately; or learn's deaths per minute alive before each read's first painting-room arrival lie wholly above frozen's (body-bootstrap CI90 of the ratio above 1).
primary: share of reads (80 per arm, 20 minutes each from power-on, real time, thinker off) that reach the painting room at any time (Q2's any-arrival form under f5_sol, R045), scored by scripts/c1score.py on scripts/ladder.py's stages
effect: painting-room share 0.25 -> 0.50 (2x) against both the frozen parent and the shuffled twin; simulated joint power 0.89 at 80 reads per arm (0.78 at 64)
base_rate: 0.75
base_rate_note: painting-room reads per read body-hour (R045 - 8 of 32 reads, 10.66 body-h), so 20 expected per arm at 80 reads
base_rate_source: R045
exposure_body_hours_per_arm: 26.7
max_hours: 30
codex_budget_pct: 0
arms:
  - name: learn
    what: couch.agent.climb from q2_parent_sol, learning on (SARSA goal head, chunk head paid by own paid arrivals, exploration 0.1 over the parent's top 16), 16 bodies lock-step unpaced, restarts every 30 game-minutes, fresh lives head live, hands and training on cuda:0, fleet on GPU 2, seed 35001; checkpoints at 25, 75, 200 and 600 game body-h, the run stops itself at 600
  - name: control
    what: the shuffled twin, the same command with --shuffle 1 on cuda:1 - each decision's (pay, death before next) pair and each chunk's label are borrowed from a random decision or chunk of its own arm in its last 30 game-minutes; it bootstraps where the borrowed pair has no death
  - name: frozen
    baseline: q2_parent_sol
p_success: 0.15
stop: instrument failures only (protocol 4 at the first window, about 30 minutes in, near the 25 h checkpoint), a constraint breach, or a crash; never on the learning result
trace: lab/cards/Q2-C1-learn.trace.md
command: |
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  P=/home/yezus/agent/runs/lab/Q2-C0f-trace/20261025-232251/parent.pt
  T="--learner $P --learner-module couch.agent.climb --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --hz 0 --restart-every 30 --minutes 1500 --seed 35001"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn $T --shuffle 0 --device cuda:0 --learner-dev cuda:0 > ../learn.log 2>&1 &
  P1=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../control $T --shuffle 1 --device cuda:1 --learner-dev cuda:1 > ../control.log 2>&1 &
  P2=$!
  wait $P1
  wait $P2
  test -f ../learn/climb/ckpt_600h.pt && test -f ../control/climb/ckpt_600h.pt || exit 1
  ~/venvs/gpu/bin/python scripts/c1auc.py ../learn ../control --mark 75 --out ../auc75.json > ../auc75.log 2>&1
  mkdir -p ../reads
  R="--learner-module couch.agent.climb --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --rt 1 --minutes 20"
  go() { ~/venvs/gpu/bin/python scripts/drive.py --run ../reads/$1 --learner $2 $R --device $3 --seed $4 > ../reads/$1.log 2>&1; }
  for s in 1 2 3 4 5; do go learn600_$s ../learn/climb/ckpt_600h.pt cuda:0 3100$s & go control600_$s ../control/climb/ckpt_600h.pt cuda:1 3100$s; wait; done
  go frozen_1 $P cuda:0 31001 & go frozen_2 $P cuda:1 31002; wait
  go frozen_3 $P cuda:0 31003 & go frozen_4 $P cuda:1 31004; wait
  go frozen_5 $P cuda:0 31005 & go learn25_1 ../learn/climb/ckpt_25h.pt cuda:1 31001; wait
  go learn75_1 ../learn/climb/ckpt_75h.pt cuda:0 31001 & go learn200_1 ../learn/climb/ckpt_200h.pt cuda:1 31001; wait
  ~/venvs/gpu/bin/python scripts/c1score.py --learn ../reads/learn600_? --control ../reads/control600_? --frozen ../reads/frozen_? --out ../c1.json > ../c1.log 2>&1
  for k in learn600 control600 frozen; do ~/venvs/gpu/bin/python scripts/ladder.py ../reads/${k}_? --hours wall --out ../ladder_$k.json --sheet ../lives_$k.jpg > /dev/null 2>&1; done
  for k in learn25_1 learn75_1 learn200_1; do ~/venvs/gpu/bin/python scripts/ladder.py ../reads/$k --hours wall --out ../ladder_$k.json > /dev/null 2>&1; done
---

The owner's go-ahead (10-26 00:03, his prompt): "Yes: fix the latency and game-over defects, then launch C1 as Q2 specifies,
with no design changes." Everything below follows lab/QUESTION.md (Q2, D015, D016); numbers that QUESTION.md left to C0' come
from R041-R047.

## What C0' fixed (the inputs to this card)

- **Parent** `q2_parent_sol` (R046): f5's Dyn, foot and flow; goals from the Sol-distilled f5_sol head (R043, no objective line);
  zero Q, fresh chunk head; beta 1.934; tau 64.4 s (R045's median castle-to-painting-room gap); c = 0.1252; no cap (R044's leak
  0.12); chunk weight 200; exploration 0.1.
- **Senses** (online, equal to scripts/senses.py `own()` on five stores): luminance fades, the death rule with the floor case
  (R044, R046), the revised scene rule (scene just left counts as visited), lives from R041's Sol-labelled head.
- **Frontier and size** (R045): the painting room, reached by 8 of 32 f5_sol reads (2 before the first death), so the
  any-arrival form with per-life rates; 80 reads per arm (Q2's table at 0.25; simulated joint power 0.89).
- **H5** (R047): through climb at 2 x 16 real-time bodies, cap_99 at most 73.8 ms and fleet p99 at most 77.7 ms from minute 2,
  held at most 0.83 percent in a minute, so the reads use 16 bodies per process.

## Training (lock-step; the protocol forbids reading the result here)

learn and control run side by side, 16 bodies each, until each saves its 600 game body-h checkpoint (about 12.5 wall-h at R046's
48 body-h per wall-hour; capped at 25 wall-h in case sharing a GPU between hands and training slows it). Weights and replay persist on disk (`climb/tokens.bin`, `climb/replay.npz`). Bodies 3, 7, 11 and 15 of
each arm are held out of the Q and chunk-head updates (they still play and decide).

**At 75 h** (lab/QUESTION.md; `scripts/c1auc.py`, read after training from the 75 h checkpoint and the replay): on the held-out
bodies' exploratory decisions, Q's within-state rank of the goal drawn against the decision's own paid-arrival outcome, AUC with
its positive count, learn beside the twin. A diagnostic, not part of the verdict.

**First window** (protocol 4; about 30 minutes in, at the 25 h checkpoint; instruments only):
- the learner updates (Q steps and chunk-head steps rise in both arms);
- the update depends on the action (the target indexes the goal taken; the trace's probe rows move Q of the paid goal);
- the decisive action can fire: at least 5 percent of decisions differ from the parent's goal (exploration included; the greedy
  share is reported beside);
- a changed goal changes the planner's pick from the same pool, and the chunk head changes some picks (flips per minute);
- the sensors read true: a 12-fade sheet (deaths, paid and unpaid arrivals) from each arm, looked at;
- no telemetry in the loop (no `--oracle`; `Route.oracle` None);
- control's pay and death rates beside learn's.

Stop only for a broken instrument, a constraint breach or spend.

## Reads (frozen, real time from power-on, thinker off, the read list from its start)

- 600 h learn, 600 h control and the frozen parent: 80 reads each (5 processes of 16, seeds 31001-31005, every arm on the same
  seeds), two processes at a time on cuda:0 and cuda:1, fleet on GPU 2.
- 25 h, 75 h and 200 h learn: 16 reads each (seed 31001), the learning curve.
- About 3.5 wall-h. All through couch.agent.climb with `--frozen 1`, so the frozen parent is read on the same code path.

## The verdict (scripts/c1score.py, pre-registered here; telemetry for evaluation only)

- **Primary pass:** learn's painting-room share above control's and above frozen's (one-sided Fisher p < 0.05 each); learn's
  per-life painting-room rate above frozen's in power-on lives and in respawn lives (point estimates); and the deaths-per-minute
  ratio before each read's first painting-room arrival not wholly above 1 (CI90).
- **B1** also needs distinct paid arrivals per life, by the agent's own frozen sense, above both controls (one-sided permutation
  p < 0.05 each). Otherwise a pass is a gameplay gain, not B1.
- **Reported beside:** every ladder stage at any time and before the first death, per-life rates by life class, time to each
  stage, deaths by level, painting-jump attempts per body-hour and BoB within 3 s per attempt, greedy goals changed, the
  learning curve at 25/75/200/600 h, and sheets of 12 lives per arm, looked at.
- **Readings** as in lab/QUESTION.md ("Readings"), including C2 (the oracle diagnostic) only at a stall.

## Not in this card (later cards, before or after this one's reads)

- Thinker-on reads (the parent and the 600 h checkpoint, 16 each): the Sol path inside climb is not built yet (Sol's point
  entering at the parent's best score, re-ranked by Q against the parent's next 8 goals) and needs its own trace and Codex
  budget.
- The jepa_v2 reference read (16 bodies).

## Risks I see

- Pay is sparse: R046 saw 19 paid decisions in 19.4 game body-h, and greedy goals changed by only about 1 percent; at 600 h that
  is roughly 600 paid decisions per arm.
- The chunk head's held AUC of 0.998 looks like it recognises the scene before a door, not the chunk that causes the arrival.
- Game overs: fixed in 7563bfb. The death rule's floor case (own senses) asks for that body's game restart in every arm, lock-step
  and real time; the chunks still never press START, and credit is cut at the death as before.
- Forecast 0.15: R003-style loops learned frequent own events, but nothing here has yet moved frozen play from events this sparse.
