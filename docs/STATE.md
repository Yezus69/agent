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

## G-GOAL (pre-registered: frozen goal arrival >= 2x a shuffled goal, else goals stay off): NOT PASSED, but goal-following is now real
Trained offline 50 min (22,029 updates) on ~860k own ticks of e1 films, then frozen play, 12 envs, goals among the 256 nearest cells,
600-tick timeout, arrival by the agent's own cell test.
- First attempt: actor sampling 113/280 = 0.404 true vs 103/277 = 0.372 shuffled; critic pick (soft, sticky candidates, commit 8)
  91/228 = 0.399 vs 75/220 = 0.341. Nothing.
- Root-cause consult (Astra and Sol, opposed angles) agreed: the prior half of the candidates went through the hold (39% of sets
  offered no other stick direction), the pick was a soft sample, and the decoy could overlap the target's cell. Fixed: fresh prior
  candidates and the best candidate at acting time, a decoy at least 2 tau from the target.
- Second attempt, same checkpoint: commit 8: 71/197 = 0.360 true vs 36/163 = 0.221 decoy (1.63x, ~3 standard errors); commit 1:
  69/196 = 0.352 vs 52/173 = 0.301. The critic carries goal information and an 8-tick commit uses it; still under 2x, so goals stay off.
- Tried on the toy and reverted: masking rows already at the goal (0.74 vs 0.39; they carry the stay-or-leave signal) and a raw-space
  value read-out (0.60 vs 0.40; tail bins at +-20 amplify noise at these reward scales). Kept state: 0.95 vs 0.13.
- Not yet tried: a critic over held pads (score the 8-tick option that is executed), far goals only, longer training.
Runs: runs/g1_off, runs/g1_{actor,pick}_{real,shuf}, runs/g2_{c8,c1}_{real,shuf}.

## x1 (16:42-17:36, stopped by me at minute 55 for a harness defect, before its minute-90 rule): no S2 effect
REAL vs SHUF (`--shuffle-coach events,promise`), 12 envs each, seed 201, fresh weights, no goals. At the stop: castle entries 7 of 33
completed episodes (REAL) vs 7 of 39 (SHUF); swim share 54-66% vs 43-62%; ~1 death per episode in both; both arms enter the castle
~20% of episodes (e1's PPO: ~2%), mostly by drowning and respawning at the door. Events confirmed 6 vs 12; Codex week 4% -> 7%.
Why S2 did nothing, found in the run's own files:
- Director loop: a reworded event got a new id, counted as a first confirmation, woke the Director, which reworded again (94 calls and
  9 versions in 50 min in one arm); each rewording re-paid the event and reset the promise labels.
- Sinks written as behaviours over time ("repeatedly swims until the meter empties") cannot be judged on one cell frame: 3-13% of
  cells labelled sink while the agent swam half the time.
- Promise weights never reached NEW cells (written only to cells existing at the last fit), and the first visit is where novelty pays.
- Event credit is rare (6 in 55 min) and the sink weight was 0.1, toward 2.0 with count decay: too weak against the moat's supply.
Fixed (commits 6df5e72, next): rewordings inherit confirmations, labels and the first-confirmation wake; wakes >= 300 s apart; sinks
must be single-frame; sink cells pay 0, toward cells pay every episode without count decay; the accepted promise head weighs a cell at
creation. What the Director did well: it found the moat, the perimeter slopes and a lobby corner as sinks from frontier(common), and
rewrote the castle event from real frames.

## x2 (17:56-19:56, 120 min, the same question with the harness fixed): S2 changed behaviour, by paying for drowning
REAL vs SHUF, 12 envs, seed 202, fresh weights, no goals. Its minute-60 rule passed on swim share (0.485 vs 0.677). At minute 81:
episodes with a castle entry REAL 10/48 vs SHUF 6/57 (+0.10, CI [-0.04, 0.24]); course 0; 6,887 S2 calls -> 51 credits of +0.05.
Final (minute 121): castle-entry episodes REAL 12/75 vs SHUF 9/90; last hour 10/45 vs 4/51 with 0.76 vs 0.29 deaths per episode;
course 0, stars 0; swim share converged (0.45 vs 0.48); Codex week 7% -> 9%. Policies: runs/x2/{real,shuf}/policy.pt.
An independent check of the traces: in e1, x1 and x2 NO episode came within 1,500 units of the door before its first death; every
approach followed a death (dying respawns Mario at the door). REAL died 1.39 times per episode vs 0.83: the bridge, mat and hall
credits were collected after the respawn, so the event reward reinforced dying. Looked at: REAL walks ~4 min, drowns, respawns at the
porch, enters; SHUF swims the whole episode. Throughput audit: 110-131 ticks/s while learning (350-480 frozen); causes: OMP workers
spin-waiting (4-5 cores per arm), the ring lock held during an 80 MB gather, actor and learner on one GPU, the replay ratio cap.
Pointing probe: S2 boxes the castle door correctly when it is on screen (5% of own frames), fails on the lobby's star door (4/18).

## Owner's redirect (2026-10-03 evening) and the design it implies (NOT built)
Owner: the event list, the Director's notes and the promise labels are a dictionary in files that is looked up at run time; that is
not a trained agent, it will not carry to a boss fight, to all 120 stars or to another game, and old mechanisms are not to be
resurrected. Knowledge must end in the system's trained weights; learning means more backprop.
What follows (Fable): the one thing a teacher has to give a reinforcement learner is JUDGMENT of the learner's own attempts; the rest
is backprop. So System 2 becomes a judge and nothing else: it is shown pairs of short clips of the agent's own play (from the replay,
on-policy, some from matched situations) with the brief and answers which is better for the player's objective. A reward network on
the belief state is trained on those preferences (Bradley-Terry over clip sums); the critic and actor are trained on that reward plus
the game's own counters, with a death ending the return; the replay is re-scored as the reward network improves (the learner already
recomputes its streams at sample time). No events, Director, notes, promise labels or second look; nothing S2 wrote is read at run
time; with S2 off the agent keeps what it learned. This is preference-based RL (Christiano et al. 2017 learned Atari and locomotion
behaviours from a few thousand human judgments); the Clerk can give that many per hour. In today's design round Sol proposed this
family and I dropped it for the event list. Unknown, measure first: S2's accuracy on clip pairs (coarse differences are likely
fine: strips 0.90-0.98; fine differences were 0.59 on single frames) and whether on-policy re-judging outruns exploitation.
MEASURED the same evening (260 pairs of 6-second own clips, truth from telemetry): the judge is NOT usable as a dense reward.
gpt-6-luna: coarse situation pairs 48%, navigation 60%, water 80%, death 67%, a false preference on 68% of no-difference pairs,
order-swap consistency 54% (it favours the second clip). gpt-6.1-sol: 35 of 36 right when it commits, but answers "same" on 38% of
coarse, 50% of navigation and 81% of water pairs. Looked at: progress that is not visible in the frames (distance behind a hill,
a camera jammed on a wall) cannot be judged by anyone; lives on the HUD leak history. Four measurements today agree: S2 recognises
clear OUTCOMES (strips 0.90-0.98; sol 35/36) and never fine progress. So the dense signal cannot come from S2 in any form; it has to
come from the agent's own experience. The one learning result that moved today is of that kind: goal-following from hindsight on own
play went from nothing to 0.360 vs 0.221 after 50 minutes of offline training of a 6.8M network.
Done the same evening (general, kept under any design): one learner with 24 envs, acting on one GPU and learning on the other
(`CUDA_VISIBLE_DEVICES=1,2 ... --envs 24 --shards 8 --learn-device cuda:1`): 430-480 env-ticks/s and 6.7 updates/s (was 110-131 and
2.8 per 12-env arm); the learner thread still shares Python's GIL with acting (10.3/s alone). A death (HUD lives count down by one)
ends the task return and an env that died gets no event credit until its next scheduled episode. A goal critic over held pads
(`--commit`): toy online 0.53-0.88 true vs 0.08-0.11 shuffled (per-tick critic 0.48-0.78); needs on-policy commit data, only ~8% of
e1's ticks hold the full pad 8 ticks. 57 tests pass.
Proposed next (owner has not approved): put the compute into S1's self-supervised competence on one never-reset network (reach any
remembered state: option critic + commit acting online; predict consequences; far more updates), and keep S2 only as an outcome
recogniser with the stronger model's committed answers, distilled into a reward network, to say which reached states are worth
returning to and extending. No lists or notes. No known method learns an arbitrary sparse-reward 3D game in hours without
demonstrations; this is research, not a schedule.
More backprop: one network that is never reset, learner on its own GPU at 7-10 updates/s with 24 envs, world-model head trained on
every tick; imagination behind G-IMAG.

## Open
0. Delete coach.py's event/promise/Director machinery (owner). Decide with the owner: S1 self-supervised competence first (goal
   gate with the option critic online), S2 reduced to committed outcome judgments from the stronger model.
1. Goal-following in SM64 (G-GOAL). Next cheapest tests: far goals only; a critic over held pads (semi-MDP, the form that measured
   42% vs 12%); longer training. Until it passes, exploration is promise-weighted novelty.
2. Imagination (G-IMAG): add imagined branches only if a three-arm test (replay / + imagination / + imagination with shuffled model
   actions) shows a frozen control gain; cosine alone is not evidence (+150-tick cosine is already 0.89 because the background is static).
3. hud.py still hard-codes SM64's counters and scenes; the Director should author the counter schema as it authors events.
4. The two shuffles should also be run apart (events only, promise only) once x1 shows an effect.

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v6 + labels, the reward sensor); runs/e1 (own play: films and traces, used for today's probes and G-GOAL);
runs/g1_* (goal gate); runs/x0_reh, x0_reh2 (rehearsals); runs/x1 (live); runs/s2/spot, p3/b, s1/r5a, e34 (old weights, unused).
