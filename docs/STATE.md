# State (2026-10-03 evening CDT)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO + temporal-cell novelty, the e1 result),
`pre-one-2026-10-03` (chains, judges, programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`,
`pre-cleanup-2026-09-20`, `couch-final`. Stars taken by the general architecture so far: 0.

## Why this rebuild (owner, 2026-10-03: upgrade S1 and S2 together; built by Opus 5.5, GPT-6 Astra and GPT-6.1 Sol under Fable's command)
- e1: PPO climbed what was paid (1.8x ground coverage, no farm) but the hill was wrong (moat) and every tick was used once: castle ~0,
  course 0 in 2.7M ticks per arm. System 2 only taught the HUD reader; none of its game knowledge reached S1.
- Design round: five blind designs (Fable, Astra, Sol, two Opus), then cross verdicts. Unanimous: replay instead of PPO, fixed-projection
  tokens, goal-conditioned exploration on temporal-distance cells, S2 never paid for fine progress. Dreamer imagination (three of five
  proposals) was left out of v1: its proponents gave it < 50% over replay alone, 0.3-1 updates/s estimated on this box, and this repo
  measured a learned model exploited twice. A paid per-frame progress ladder was killed by measurement (below).

## The system now (S2 authors the hill from what it sees, S1 climbs it from a replay of all its own experience)
S1 (`couch/agent`: policy.py, replay.py, learn.py, novelty.py, reward.py, play.py)
- Senses: frozen DINOv3 patches -> PCA-64 fit once on own first frames -> int8 15x20x64. Replay ring in RAM: 21.8 KB per env-tick
  (tokens, CLS, pad, counters, flags, r_task, r_nov, GRU state), 60,000 ticks x 12 envs = 14.6 GiB. Nothing is thrown away until it wraps.
- One network, 6.8M parameters: conv eye -> GRU-512 belief (goal-free, so one stored state serves every relabelled goal); actor (factor
  categoricals, floor, learned hold) and twin two-hot critics read the belief plus a context (goal embedding, mode). Three reward
  streams, one critic head each: task (star ledger + coin potential + late event credit, gamma 0.9997), goal (-0.01 per tick until
  arrival in the goal's temporal-distance cell, a boot before arrival carries the failure value, gamma 0.9995), explore (novelty x
  promise, gamma 0.99). World model: GRU rollout from the belief with the actual pads predicting DINOv3 CLS at +1..15, +50, +150 ticks.
- Learner thread (never blocks acting; real-time learning allowed): batches of 32 x (40 burn-in + 80 trained), every sequence trained in
  the task context and one more (hindsight goal / archive cell / explore), 10-step returns, bootstrap = mean over pads sampled from the
  actor of the min of EMA twins. Actor = advantage-softmax over 8 pads from itself + 8 from a fixed broad prior + the logged pad
  (the prior half fixed an actor collapse: toy goal arrival 0.93-0.99 vs 0.18-0.30 shuffled on 5/5 online seeds, 2/5 before).
- Acting: first n/4 envs task mode, the rest explore mode. `--goals` (Go-Explore without restore) exists and is OFF: see G-GOAL.
S2 (`couch/agent/coach.py`, s2.py; a tool loop our code drives, backend-agnostic, no shell, telemetry unreachable by construction)
- Director (gpt-6-astra, wakes at start, every 15 min, and at an event's first confirmation; <= 12 tool turns; notes.md is its memory):
  tools stats / sheet (recent, random, before_end, event:<id>, rejected:<id>) / strip / frontier (rare, common) / set_events / note.
  It writes EVENTS (visible facts, in progress order, each with a yes/no question) and SINKS. Guards: it must look at a sheet before any
  edit; a confirmed event changes only after its audit sheet, with a reason, one per wake; ids are immutable; every version on disk.
- Clerk (gpt-6-luna) watches play as strips of 8 consecutive 1 Hz frames, asked only about the next 3 unconfirmed events of that
  env's episode; a yes goes to a second look (gpt-6.1-sol); yes + yes pays +0.05 once per event per SCHEDULED episode, written into the
  stored transition at the first shown frame (`Replay.credit`). Newest strips first, <= 24 in flight, older than 60 s dropped and counted.
- Promise: the Clerk labels archive cells toward / sink / neither relative to the first event that < 20% of recent episodes confirmed;
  a linear head on the cell's CLS (accepted only above the majority class on held-out cells) weights novelty pay and goal sampling
  (2.0 / 0.1 / 1.0). It never pays reward.
Controls: `--shuffle-coach events` (credit to env i + n/2 at the same tick), `promise` (labels permuted), `--shuffle-goals`,
`--shuffle-novelty`. Tests: 53 CPU tests (`python -m pytest couch/tests -q`), including two toy learning tests of the whole learner.
Size: couch/agent 1,725 lines (coach 429), scripts 359, tests 800.

## Measured today (own e1 frames; telemetry only for scoring)
- Single frames against a 16-step ladder written by Astra, labelled by Luna: inside-castle precision 0.95 / recall 0.55, the real
  arrival view called "basement" 41%, 8-15% of grounds frames called "in the course" (3-5% after a DINO student). Not payable.
- Strips with events the Director wrote after seeing own frames (380 strips): castle entry found 60/60, timing exact on 51; precision
  0.90 Clerk alone, ~0.98 with the second look (7% of true positives lost); never-true events 0/380 except "in the course" 8/320 on
  plain lawn (all 8 rejected by the second look; now also impossible by the 3-event window); adversarial strips (moat, held camera) 0/60.
- Promise: toward 1.00 / 0.69 / 0.44 / 0.17 for land frames < 800 / 800-1,600 / 1,600-2,500 / > 4,000 units from the door, water 0.02
  (new wording; the first wording collapsed to ~0 once the next event was indoors). Sink needs the Director's description: with it
  precision 0.96 / recall 0.54 on water, without it recall 0.12-0.33.
- Cost and speed: Luna 5-10 s per call (p90 14 s under load), ~6,500 calls per arm-hour; a full day of probes, smokes and two
  rehearsals moved the Codex week from 3% to 4%.
- Learner: 10.3 updates/s alone on a 4090; with a 12-env fleet on the same GPU ~200 ticks/s and 3.7 updates/s (each tick replayed
  ~45-60 times). Astra's review found two real bugs (a boot before arrival scored better than arriving late; a removed event could
  still be paid), both fixed with regression tests.
- Rehearsal (30 min, fresh weights): Clerk watched 95% of play, 0 failed calls, label age 26 s, promise head fit. One castle entry,
  confirmed and credited; looked at: Mario drowned, respawned on the porch, walked in, read Bowser's message, walked out. The Director
  audited it with the full strip and rewrote the event from the real room. It also deleted the moat sink (it could not see where the
  agent spends time; frontier(common) now shows it).

## G-GOAL (pre-registered: frozen goal arrival >= 2x a shuffled goal, else goals stay off): FAILED
Trained offline 50 min (22,029 updates) on ~860k own ticks of e1 films, then frozen play, 12 envs x 10 min, goals among the 256 nearest
cells, 600-tick timeout, arrival by the agent's own cell test: actor sampling 113/280 = 0.404 true vs 103/277 = 0.372 shuffled;
critic pick (16 candidates, 8-tick commit) 91/228 = 0.399 vs 75/220 = 0.341. Wandering reaches a near cell ~35% of the time and the
goal adds 3-6 points. The toy shows the code can follow goals; in SM64 the goal input is nearly ignored, as in three earlier attempts.
Suspects, unmeasured: per-tick Q differences below critic noise at 10 Hz (the critic scores one tick of a pad, the commit holds it for
8), goals too near to need direction, 50 minutes of training. Runs: runs/g1_off, runs/g1_{actor,pick}_{real,shuf}.

## x1 (LAUNCHED 2026-10-03 16:42 CDT, 180 min): does S2's knowledge move S1?
runs/x1/launch.sh from this worktree, detached. REAL (GPU 1) vs SHUF (GPU 2: `--shuffle-coach events,promise`), 12 envs each, seed
201 (paired init), fresh weights, new game every boot, 9,000-tick episodes, no goals, events seeded from the Director's list of the
strip probe (runs/x1/events_seed.json). Watcher runs/x1/watch.py every 10 min -> watch.jsonl; STOP on a traceback, a silent log,
first-person > 25%, disk < 15 GB, and at minute 90 if REAL castle entries in the last hour < 8 or < 2x SHUF.
Expected in hour 3: REAL castle entries >= 20 per hour (of ~80 episodes), SHUF <= 5; course 0-2; stars 0. Odds (mine): REAL >= 2x SHUF
with >= 20 entries 35%; a smaller real difference 25%; no difference 40%. Known risk: dying in the moat respawns Mario at the door, so
"enter the castle" may be learned through a death. Then frozen evals on new seeds, thinker off, and films.

## Open
1. Goal-following in SM64 (G-GOAL). Next cheapest tests: far goals only; a critic over held pads (semi-MDP, the form that measured
   42% vs 12%); longer training. Until it passes, exploration is promise-weighted novelty.
2. Imagination (G-IMAG): add imagined branches only if a three-arm test (replay / + imagination / + imagination with shuffled model
   actions) shows a frozen control gain; cosine alone is not evidence (+150-tick cosine is already 0.89 because the background is static).
3. hud.py still hard-codes SM64's counters and scenes; the Director should author the counter schema as it authors events.
4. The two shuffles should also be run apart (events only, promise only) once x1 shows an effect.

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v6 + labels, the reward sensor); runs/e1 (own play: films and traces, used for today's probes and G-GOAL);
runs/g1_* (goal gate); runs/x0_reh, x0_reh2 (rehearsals); runs/x1 (live); runs/s2/spot, p3/b, s1/r5a, e34 (old weights, unused).
