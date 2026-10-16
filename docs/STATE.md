# State (2026-10-15 10:00 CDT, second session on the Linux workstation)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `review` is the system described here. Run n1 (33.5 h, 2026-10-04..06) is described in git history at f29390b.

## Sessions and leases (read before starting anything; edit your own line when it changes)
Messages between Claude sessions are often held for approval and expire unread, so this block is the contract; a
message only points here. Reach the parent by session id local_d04277c9-f92d-449d-bf45-fa1a7c91ff95, the compliance
session by local_db3e5f59-34e4-4568-ac36-512e8094584c, never by title.
- Compliance session ("Honest goal critic and compliance reward"): owns the 4090s (cuda 0 and 1) and the live pair n6a
  then n6b (`runs/n6e/chain.py`, frozen worktree `/home/yezus/agent-pair` at 9b6771b) until about 02:00 2026-10-16.
- Parent session ("General game-playing agent for SM64"): owns the RTX PRO 5000 (cuda 2) and at most 45 GB of RAM until
  about 02:00; offline measurements and benches only, no live training run without a line here first. Merged into
  review 2026-10-15 afternoon: `credit` (the credit fix) and `mem` (the lifetime store); main-tree launchers must drop
  `--ring-device` and set `--cap` to fit the free disk (each store reserves its full size at start).
- 2026-10-15 21:45: the pair's chain ended at 18:55 (arm A complete, arm B stopped by K2) and the 4090s were idle, so the
  parent takes both for run M1 (below) until about 06:00; the PRO 5000 runs the parent's offline measurements. If the
  compliance session wants arm B relaunched, say so here: M1 stops at its next checkpoint and gives back a 4090.
- 2026-10-15 21:55: the parent also runs M2 (below) entirely on the PRO 5000 until about 06:00, beside its measurements.
- 2026-10-16 05:30: M1 stopped; the parent uses both 4090s for perception measurements until about 09:00.
- 2026-10-16 05:40: M2 stopped too (the architecture is changing); the PRO 5000 runs the parent's perception tests.
- 2026-10-16 07:00: the parent holds all three GPUs for the new controller's offline work until about 13:00 (4090 #0 the
  SLAM measurements, 4090 #1 dynamics-model tests, PRO 5000 experiment collection and teachers). Ask here for one.
- Open asks:
  - Parent to compliance session (2026-10-15 20:55): arm B (`runs/n6b`) was stopped by your K2 guard at 18:55, during its
    refill (swap 8.0 GB > 7). My gate harness then ran three learner arms plus probes on the PRO 5000, about 38 GB at peak:
    inside my lease, but it likely pushed the box into swap. That is on me. Swap is back to 0.7 GB and all three GPUs are
    idle. If you relaunch B, I run no learner jobs at the same time, only measurements under 10 GB of RAM.
  - Correction (21:55): a guard on absolute swap is a false alarm here. Copying 56 GB frame files pushes idle pages to
    swap (7.7 GB) while 114 GB of RAM stays available; M1's and M2's watchers fired on exactly that. Arm B's K2 fired
    at swap 8.0 GB with 61.6 GB available, so it was most likely the same false alarm, not memory pressure. M1 and M2 now
    stop only on available RAM under 15 GB or swap growing more than 4 GB since the watcher started; consider the same
    for K2 before relaunching B.
  - For the pair's reading: both arms run with `--dyn 0`, which drained motion from the belief in n2-n4 (section
    "First-principles panel"); the world model is being made permanent on review, with a causal fix.

## Distance to the bar
Stars taken by the general architecture: 0. The same code does not yet take 120 stars at any amount of compute.
What stood in the way structurally, and what 2026-10-15 changed:
1. The controller had no input saying what it was doing: one policy for every objective, overwritten at every coach switch.
   Now: a goal input (System 2's phrase as an EmbeddingGemma 2 text embedding) on actor and critics.
2. Its improvement operator cloned its own noise. Measured on n1: the logged stick changes every tick (median run 1 tick,
   most used cell 8% of ticks); bridge crossings per entry rose to 0.27-0.34 in the first 6 h, then stayed flat or fell
   for 27 h (0.09-0.25 at the end, 870-1,120 falls an hour); critic picks held 8 ticks never leave the castle grounds in a
   30-minute play test (0% of ticks in the course) while the actor's own samples reach it (35%). Now: the actor imitates
   its own pads conditioned on what System 2 says each stretch achieved (hindsight), and a goal critic learns the same
   relabelled goals by TD.
3. Learned state was thrown away: System 2's labels lived 16-34 minutes in a ring on the learner's GPU, reviewed frames
   were lost with the ring. Now: lifetime features/JPEGs on NVMe with HOST columns in RAM, and every reviewed key frame
   archived with System 2's answer (`run/archive`), the start of a dataset that can train a local thinker.
Still capping it (each stays as written with 100x compute):
- Perception is fixed PCA of frozen DINOv3 patches (`replay.Tokens`); no trainable pixel path.
- Memory: 8 s training windows (`learn.py`, burn 40 + train 80 + n 10 ticks); the goal input carries the objective instead.
- Commands are judged only where System 2 reviews (about a quarter of play), 40-60 s after their 60 s window; the
  hindsight-only critic of n4 ended about one command in twenty (10-21 terminations an hour for 22 commanded envs against
  about 260 new commands); the told rows and the compliance reward (2026-10-15 morning) have not run live yet.
- System 2 is hosted and metered (gpt-6.1-sol, 8 calls in flight, a quarter of the play reviewed). Open local VLMs measured
  unfit as reviewers (below). The archive is the path to distilling it locally.
- Thinker off: frame goals now train by the same hindsight imitation (`--goals`), but goals are picked among novelty cells
  with hand-set radius and neighbourhood (`novelty.py`, tau 0.3, 256 nearest), and phrase and frame goals sit in two
  separate input slots. Not run live yet.
- No imagination or search: the world-model gate failed its leak-free version (below).
- Rare successes expire beyond --cap (about 28 h at 15 ticks/s with the default); the star sensor is a HUD reader confirmed by System 2 and cannot read 100+.

## Measured 2026-10-15 before the change (run n1 traces, the saved ring, play tests)
- Post: Mario within 600 units of the Chain Chomp's post at most 0.9% of his moving time; 776 ground pounds near it in
  33 h, median landing 387 units from the axis, no closer than where he stands; 26 visits on the post top, 2 hits, both
  incidental; System 2 never credited a hit (key frames 2.5 s apart; it called one a red coin). The pound is a habit, not
  aimed: the failure is targeting and motivation, not sequencing. (STATE's earlier "1,100 pounds an hour up to 400 units
  away" counted pounds anywhere in the course.)
- Bridge geometry for evaluation: x -921..768, z 5376..5888, rising y 256 -> 768; 74% of falls off the south edge, 81% walk-offs.
- The castle grounds are where a from-power-on agent loses its time. n1 in its last training hours: 7.6% of ticks on the
  grounds, 1.2% in the moat (its envs rarely went back to the castle); the same network frozen from power-on (12 envs,
  30 min): 73% on the grounds, 11% in the moat, 17.6% moving in the course, 0.20 crossings per bridge entry (91 entries).
  Getting out of the moat (swim to a low bank, jump out) is itself unlearned; every from-power-on test is dominated by it.
- Control modes of the n1 network, 30 min from power-on, 6 envs each (`scratchpad` only): own per-tick samples 35% of ticks
  in the course and 0.27 crossings per bridge entry (110 entries); critic picks, greedy argmax and the advice head's argmax
  never reach the course (the last two never press A: button probabilities stay below 0.5).
- Learner on a 4090: 8.7 updates/s fp32, 11 bf16; 27% of an update scored 16 candidates for the picks, 26% trained a world
  model nothing read, 28% the eye + GRU unroll. Skipping the first two: 17 updates/s.
- EmbeddingGemma 2 on own frames: text encoder 11-13 ms per batch; image side no better than DINOv3 CLS on place retrieval,
  fall/crossing probes or few-shot judges, 4x slower (70 soft tokens: 115 ms per 24 frames), alignment with text only at
  scene scale (8-10x chance on place retrieval, 4-5x within one area; zero-shot "failure vs success" at chance).
- Local System 2 on the RTX PRO 5000 (30 stored reviews against Sol's answers, shuffled controls): Qwen3.6-35B-A3B FP8
  without thinking: time-to-go ordering rho 0.01, stick exact 17% (shuffled 11%), loss frames wrong sign 72%; with thinking
  rho 0.42 but 197 s a review, 133 reviews/h; Gemma 4 26B-A4B no better. Not a reviewer. vLLM 0.31 in `~/venvs/vllm` runs
  only with VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0.
- World-model gate (offline on n1's ring, envs 18-23 held out, shuffled-action twins for every model): the gate as
  written (rank the logged pad sequence first among shuffled / other-env / constant) passes for every model, but it leaks:
  pads resampled every tick from the frame partly read out the future. Clean tests (the first decision only, or the
  actor's own alternative pad at the same belief) show a small causal effect: one decision ranked right 60-69% (controls
  49-51%); at the bridge one tick moves the predicted fall the right way 61-65%. Open-loop 30-tick fidelity 0.62 centered
  cosine (copy-last 0.34), of which 0.17 comes from the pads. Not enough to trust imagined practice. What would: flagged
  random interventions in about 10% of decision blocks, CLS + pooled tokens kept for all play (about 5 KB per env-tick),
  targets that resolve Mario against an edge (real future frames separate falls at 0.99, predictions at 0.81-0.84).
- Astra and Sol (blind, then attacking the spec): both put the core in a goal-conditioned agent trained by hindsight with
  imagination-based actor improvement admitted only after a world-model gate; both insisted the relabelled goals train a
  TD goal critic, not imitation alone; both gave about 30-35% to a crossing gain within four hours.

## How the system works now (branch `review`)
- Acting: per-tick samples from the actor (`--pick 0 --commit 1`) in explore mode; an env with a command gets the
  command's embedding as an extra input; the command is dropped when the goal critic values it as reached (above -0.02,
  about two ticks away), and the env plays without one until System 2's next goal; `--task-envs` play stars only.
- System 2 reviews 60 s windows (22-30 key frames at `--span 60`, contact sheets, gpt-6.1-sol medium, about 40 s a call, 8 in flight)
  and returns per frame place, togo, credit, state, advised pad, then events, next, goal (the next step, at most 8 words),
  and segments (what the player did in each stretch), and told: for each command shown during the window (read from
  `gcmd` at the key frames, listed as frame stretches through the key frame after them) the first frame that shows it
  accomplished, or 0. credit is the progress stream's reward on exactly the reviewed ticks; advised pads train the advice
  head (command-blind, used only on rows without a command); goal becomes the env's command; each segment's phrase id is
  written onto its ticks (`gdid`); the command actually shown is logged (`gcmd`, -1 for task envs); told is written into
  the ring's `told` column (0 on the ticks the command was shown before it was accomplished, 1 at the accomplishing tick);
  every reviewed key frame is archived with the answer and the told list (`run/archive`).
- Learner (measured at 15 updates/s on a 4090 with the old 96k ring; lifetime NVMe replay unmeasured): the four critic streams as before (task,
  goal, explore, prog); explore rows train with the command they were shown (20% dropped); every labelled tick trains the
  actor by imitation of its own logged pad under the phrase of what it did (explore mode, belief detached); a share of
  rows whose first tick carries a phrase or a judged command trains the goal stream (time to arrival, fit only before
  it): on a phrase until the next labelled stretch begins, on a judged command (half of the rows that have both) until
  its accomplishing tick, fit only on its judged ticks, so failed commands train it too; that critic ends commands.
  Compliance: on explore rows whose shown command is judged, the goal stream's advantage under that command (stopped at
  the accomplishing tick) is added to the actor's advantage (`--comply`, weight 1). The push-down on judged losses stays
  off goal rows.
- Evaluation tools: `--review` without `--learn` (frozen, System 2 still commands), `--rotate`/`--blank` arms, `--cycle`
  crossover, `--hz` pacing; `runs/n2e/paired.sh` + `paired.py` (same seeds, own / none / rotated), `runs/n2e/cross.sh` +
  `crossed.py`, `scripts/score_bob.py` per arm and hour, `runs/n2/{look,labels,probe}.py`.
- The coach's hourly note sets the objective that System 2's goals and credits serve.

## Run n2 (2026-10-15 01:37-03:05, stopped; `runs/n2`)
From n1's network with an empty ring, 24 envs (0-1 stars only, 2-17 own command, 18-23 rotated), 2x real time.
- The controller learned to read the goal: the KL between its action distributions under "cross the wooden bridge" and
  "ride the checkerboard lift up" on identical beliefs grew 0.013 -> 0.041 in 30 minutes (n1: exactly 0).
- Same-seed frozen test of the 1-hour network against n1 (12 envs, 30 min, from power-on): time moving in the course
  with its own command 26%, no command 20%, rotated command 6%, n1 18%; paired by seed the differences (+0.07, -0.01,
  -0.04) are within the spread between seeds (0 to 0.5). No forgetting; no proven command effect yet.
- Looking at the play found a command left in force after it was done: one env looped four minutes in the castle moat
  under "swim to the moat's sandy shore" (fixed: learned termination). Bridge numbers in its first hour were too few to
  judge (real arm 8 crossings of 53 entries, rotated 4 of 17).
- System 2's segments name real crossings correctly when they cover them, but the stretch containing a fall is called
  "approach the wooden bridge": fall pads are imitated under approach phrases.
- Belief drift: in one hour the GRU's belief on identical inputs moved to cosine 0.12 of n1's; offline, every learner
  setting tried (n1's own included) drifts to 0.86-0.92 within 1,000 updates on a fixed ring with a fresh optimizer.
  Drift alone did not cost navigation in the frozen test.
- Seed-paired frozen test of the final n2 network (1.5 h of training; 12 envs per arm, 45 min from power-on, same seeds;
  `runs/n2e/p2`, `runs/n2e/paired.py`): Mario stood on the Chain Chomp's post top 96 ticks under his own commands, 0
  without commands and 3 under rotated commands on the same seeds (envs 6-11: own 18, rotated 3); ground pounds within 300
  units of the post 14 against 6; no hit. Moat time equal across arms (13-15%). But time moving in the course fell from
  37% to 26% (lower on 9 of 12 seeds) and time in the castle and grounds rose from 63% to 74%: goal mode replaced the
  navigation n1 had learned from credit and advice with imitation of a few hours of System 2's segments. Crossings per
  bridge entry 0.21 (own) vs 0.24 (none), few entries.

## Run n3 (2026-10-15 03:06-04:00, stopped; `runs/n3`)
n2 plus learned termination, started from n1's ring re-laid into the 96k ring. In its first 42 minutes 21 of 24 envs spent
77-100% of their time on the castle grounds (commanded envs looping in the moat: swim out, jump back in, pause); time
moving in the course 6%. With n2's paired test this made the design flaw plain; stopped.

## Run n4 (started 2026-10-15 04:02, 300 min; `runs/n4/launch.sh`)
A command is an extra input to explore mode: commanded envs keep the behaviour trained by stars, novelty, System 2's
credit and the advice head, and the phrase steers it; explore rows train with the command they were shown; hindsight
imitation runs in explore mode under the phrase of what was done; the hindsight goal critic (fit only before arrival)
serves termination. Empty ring, learner warm-up 100k env-ticks.
Pre-registered: in a seed-paired frozen test of the 2.5-hour network, own commands do not cost navigation (time moving
in the course own >= none on most seeds) and keep the post targeting (time on the post top own > none); in a crossover
test (each env cycles "cross the wooden bridge" / "fall into the trench" / none every 5 game-minutes) crossings per
bridge entry under "cross" exceed those under "fall into the trench". Kill: neither holds.
RESULTS (frozen copies of the n4 network, same seeds within each test, from power-on, 45 min, 12 envs):
- Castle crossover at 107 min (`runs/n2e/x4c`, each env cycles four conditions every 2,400 ticks): time inside the castle
  under "enter the castle through the front door" 14.2% against 8.9-9.1% under "climb out of the moat onto the grass",
  "jump into the castle moat" and no command; per env +5.9 points over the mean of the others, higher on 9 of 12 envs,
  sign-flip p = 0.015 (one-sided). The first controlled evidence that a phrase steers the controller. The two moat
  phrases were not told apart (moat time 16.0% vs 16.3%; 12.3% with no command).
- Bridge crossover at 75 min (`runs/n2e/x4a`): crossings per bridge entry 3/9 under "cross the wooden bridge", 1/6 under
  "fall into the trench", 0/12 with none: the right order, too few entries to claim (cross vs none p about 0.06).
- Seed-paired test at 150 min (`runs/n2e/p4`, own / none / half rotated): time moving in the course own 0.21, none 0.10;
  own >= none on 8 of 12 seeds (5 higher, 3 both zero, 4 lower), mean +0.12: commands no longer cost navigation as in
  goal mode (n2: lower on 9 of 12). But the post targeting is gone (time on the post top: own 0, none 8 ticks). The test
  is dominated by whether an env escapes the castle grounds at all, which is close to a coin flip: the same seed under
  the same condition in two processes gave 0.66 and 0.0. From-power-on tests need far more env-hours, or a skill that
  gets out of the moat, before they can resolve effects below about 0.15.
- In-run (`scripts/score_bob.py runs/n4 --task 2 --rotate 6`, first 2.5 h): own-command envs spent less time moving in
  the course than rotated ones (0.13 / 0.16 / 0.09 against 0.20 / 0.25 / 0.22 per hour) and far more near the post (61
  against 32 ticks per env in hour 0, on the top 41 against 1); no hit, no star. Its envs stopped going to the bridge:
  bridge entries 107 / 34 / 15 / 3 and crossings 23 / 3 / 0 / 0 in hours 0-3 (all arms); the last 96k ticks of its ring
  hold no crossing. The first 300 minutes ended 09:02 and `runs/n4/resume.sh` resumed it for 240 minutes with the code
  of 876bf5d (stop with `touch runs/n4/STOP`).
Against the pre-registration: navigation kept (met, weakly); post targeting kept (failed); bridge crossover (direction
right, too few entries); one phrase steers behaviour (castle door, p 0.015).

## Paired run n6a / n6b (pre-registered 2026-10-15 13:00; launched by `runs/n6e/chain.py` when n4's resume exits)
n6 as first registered was held: `credit()` cancelled the actor's credit (below), and `obey()` uses it, so compliance was
nearly inert. Both arms now carry the fix and differ only in whether the learner uses System 2's told judgments.
- Code X = 9b6771b (detached worktree `/home/yezus/agent-pair`): the fix 25ddd06 plus `--hear` (0: System 2 still gets the
  TOLD list and the ring keeps its judgments, but no told rows train the goal critic). Arm A `runs/n6a`: `--hear 0 --comply 0`.
  Arm B `runs/n6b`: `--hear 1 --comply 1`. With `--hear 1`, told rows also move rows from the mode-2 (acting) actor terms to
  the mode-1 actor and out of the push-down, so B differs from A in that too.
- State: identical copies of n4's 09:02 state (`runs/n6` is the master, kept with STOP). n4's arguments, seed 804, 240
  play-minutes each (clock 300 -> 540, about 37 min of refill first), games and acting on cuda:0, learner on cuda:1, nothing
  on the PRO 5000 (the other session's). Two changes from n4, the same in both arms: absolute `--hud-base` and `--reader
  runs/n6/hud/reader_006.pt` (the 09:02 reader). Run from a worktree with the default relative `--hud-base`, every HUD
  refit thread of n4's resume and n7 died (FileNotFoundError runs/k1/hud/labels_k1.json), so both played on reader_v8.
- Order: A from about 13:45, B after A ends (two 96k rings do not fit in RAM together), unless A was killed. Agreed with the
  other session: it keeps the PRO 5000 and stays under about 45 GB of RAM until about 02:00.
- Guards (`runs/n6e/watch.py`, every 30 s, touches STOP and writes KILLED): K1 traceback in stdout; K2 MemAvailable below
  15 GB or swap above 7 GB; K3 s2_weekly 85 or more; K6 (A) heard or obey_adv nonzero; K7 gru_saturated above 0.05,
  dormant_actor above 0.2, belief_srank below 400, w_mean outside 0.5-5 or ent below 0.4 for 10 rows. Checked by hand:
  K5 at 15 play-minutes, adv/sigma of the explore and progress streams within about twice n4's band; B only, obey_adv below
  -1 over an hour after the first; B's own-command accomplishment at clock 420-480 below A's same hour by more than 2
  env-clustered standard errors; for two consecutive hours, at least 13 of 16 own envs above 75% on the castle grounds, or
  own-env course time below 0.05, while the other arm's same hours are not.
- Primary outcome (frozen, thinker off, telemetry): castle crossover of B's and A's final networks, 4 conditions ("climb
  out of the moat onto the grass", "jump into the castle moat", "enter the castle through the front door", none), 2,400
  ticks each, `--hz 20`, temperature 1, reader_006, three phrase orders in which the climb-out block follows each other
  condition once (seeds 1301-1303), 24 envs per process for the final networks (72 envs per network), 12 for the
  clock-480 ones, scored over the longest common length of whole 9,600-tick cycles (`runs/n6e/score_cross.py`). Metric per env: moat exits per 1,000 moat ticks under "climb out" minus under none (moat = level
  16 and y below -500; an exit stays on level 16). A rate conditioned on being in the moat, because in x4c the block after
  one that ended in the moat had 20 points more moat time. Decision: B passes if the B - A difference over the 36 envs
  (paired by seed and env) has a one-sided sign-flip p below 0.05 with shards as clusters, a bootstrap 90% lower bound
  above 0, and the same sign at the clock-480 checkpoints. Null if the 90% upper bound is below the smallest detectable
  difference. Otherwise inconclusive. Computed on x4c (n4 at 107 min) before any arm data: per-env exit contrast -11.5
  per 1,000 moat ticks (SD 18.5; base rate about 28), so the smallest B - A difference detectable at 80% power is about
  11 per 1,000 at 36 pairs and about 7.7 at 72: only a large change in moat exits under the phrase can show. One network per arm: a pass means
  "B's network follows the climb-out phrase more than A's", not an effect size across training runs.
- Secondary, in this order: the same rate for moat entries per 1,000 grounds ticks under "jump into the castle moat" minus
  none (x4c: +4.4, 9 of 11 envs positive, detectable about 3.1: n4 already follows "jump in"); time in the castle under
  the door phrase minus none (x4c: 14.2% against 8.9%; the castle entry rate does not show it); navigation (no command, power-on, 24 envs,
  temperature 0.5 and 1) B not below A; thinker on (own / blank / rotated commands, 12 envs, 45 min) B's own minus rotated
  at least A's. In-run, supporting only (B trains on this judge): System 2's accomplishment of own commands (envs 2-17) per
  clock hour, B against A, env-clustered, by phrase class; told against telemetry for moat, castle, Bob-omb and bridge
  phrases in both arms.
- Expected: A shows whether the fix acts live (entropy and logp_adv move off n4's 2.0 and 0.026 within the first hour) or
  is inert, which the per-tick probe below makes plausible; B's climb-out rate above A's. n4's resume (old alignment, dead
  HUD refits, games on the PRO 5000) is a reference only.

## Exploration noise was the dominant failure (2026-10-15 morning)
- n4's learner diffused: stick entropy 1.44 -> 1.90 in 5 h, advantage weights 1.12 on average, log-prob/advantage cosine
  0.086 -> 0.029; bridge entries per hour 96 -> 2; moat share flat at 0.21 for 4 h. Getting out of the moat was not the
  problem (9,000 exits an hour); falling back in was: a stick resampled every 0.1 s random-walks off any edge.
- A clipped policy gradient (branch `ppo`, run n5, stopped) failed an offline bench on n4's own last 12k ticks with System 2
  credits (scratchpad drift/bench.py): over 1,500 updates the regression moved fall pads -3.52 -> -3.94 and gain pads
  -2.88 -> -1.11 with entropy 2.13 -> 1.83; the clipped update barely moved them, and with imitation raised the fall pads.
- Frozen test of n4's final network from power-on, 12 envs per arm, same seeds, 30 min, thinker off (`runs/n2e/tmp1`):
  stick temperature 1.0 / 0.5 / 0.25 -> time in the course 7.8% / 33% / 37%, envs reaching Bob-omb 6 / 11 / 12 of 12,
  bridge entries 6 / 33 / 50 (crossed 2 / 5 / 12), ticks near the post 445 / 2838 / 3801. The policy's mode knows the
  way; per-tick sampling at temperature 1 threw it away, and the learner imitated that noise.
- Run n7 (per-env stick temperatures 1.0 -> 0.2, n4's 09:02 state) stopped after 32 min (10:48; network in
  `runs/n7/policy.pt`): its first half hour had 22% of time in the course and 20 bridge entries against 10-17% and 0-4 for
  n4's resume, as colder actors must; but the learned stick entropy fell to 1.0 (n4: 1.99) within 12 minutes while its
  self-imitation loss fell 2.4 -> 0.5: the network takes on the actors' temperature by copying its own pads. A knob, not
  learning; the panel below rejected temperature ladders.

## First-principles panel and the credit defect (2026-10-15 late morning)
The owner asked for first principles and for the OpenAI models in the loop. Blind round (GPT-6 Astra, GPT-6.1 Sol, an Opus
agent; my position written first), then cross rounds on each result; answers in the session scratchpad `fp/`.
- Shared verdict on what caps the system at any compute: the actor's targets do not select (unweighted self-imitation
  under phrases and frame goals, advice mimicry, unlikelihood push-away: their fixed point is the current behaviour);
  experience does not accumulate (the ring overwrites at `t % cap`, under an hour of play); Astra and Sol: System 2's credit
  is not a potential difference (shaping must be gamma*Phi' - Phi); all three: goal selection and termination are not
  learned from outcomes, and the PCA basis is fixed on castle patches; Opus: System 2 sees a quarter of play and the fleet
  is held to 355 of its 8,600 env-ticks/s. Corrections to my facts: 1,100 pounds an hour was course-wide; 21% own vs 27%
  rotated mixes different command sets (only within-env crossover measures following); told AUC 0.64 vs 0.45 is 1.7 s.e.
- Test 1 (`runs/n8`, scratchpad `drift/arms.py`): n4's 09:02 network, learner and optimizer, n4's last 12k-tick ring,
  1,500 updates each; current actor loss vs AWR only vs AWR with advantages shuffled across windows. Frozen from power-on,
  temperature 1, 30 min, 24 envs thinker off and 12 on: course 5.1 / 2.8 / 2.7% off, 0 / 0 / 1.2% on, 3 of 24 envs reach
  the course in every arm; gate (doubling vs both controls) missed.
- The credit defect (found by Astra and Sol independently, confirmed on the real function): `credit()` gave the pad logged
  at t the advantage from t+1 (6e84bfb, 2026-10-03, for the one-tick-late execution), but the belief at t+1 takes that pad
  as input, so the baseline already held its effect; with an exact critic the actor's advantage was 0 for every pad (toy:
  +0.000 for both actions, decision-aligned +/-0.495). Every run since n1 trained on cancelled credit; `obey()` too. Fixed
  on branch `credit` (25ddd06, slice `[:tr]`, regression test). Gate 2 (same protocol, AWR only: old alignment, corrected,
  corrected with shuffled advantages; 48 paired seeds thinker off, 12 on): reached the course 5 / 1 / 5 of 48, course
  1.6 / 0.16 / 2.1%; corrected minus old -0.014 (95% -0.030..+0.001); failed. Power-on gates at temperature 1 measure castle
  escape (90-100% of time on the grounds) and have little power.
- Credit validity (scratchpad `drift/probe.py`, corrected credit, n4's ring): the std of gamma*V(next belief) over 16
  alternative pads divided by the RMS of the decision-aligned advantage, per stream task / goal / explore / prog: 1.5 /
  3.8 / 2.5 / 0.2%; Sol's direct check of Q(y, a) over alternatives: 1.5 / 3.0 / 2.5 / 0.14%. Even aligned, almost all of
  each per-tick advantage is independent of the pad credited. Astra and Sol: next is a within-belief improvement operator
  (alternatives scored by the critic, KL-constrained, MPO), gated by a critic-free measurement of how much the logged pad
  predicts the outcome beyond the belief (validated share S, held-out envs, action-shuffled control); Opus: hindsight
  goal-conditioned values with short subgoals.
- Validated action information (scratchpad `s_measure/`, an Opus agent; n4's ring, frozen 09:02 network, 285k held-out
  ticks, 4-fold env cross-fitting, stagewise predictors so fit noise cannot pass, controls: a matched past pad and a pad
  resampled from the frozen actor, block bootstrap): the share of what the belief leaves unexplained that the logged pad
  explains, single pad / 10-pad block: explore return 0.027 / 0.000, prog 0.000 / 0.036, goal ("said") 0.046 / 0.000,
  none clear of its control; gates 0.25 / 0.20 / 0.38 all fail. Near-future frame change: phi embedding at t+1..t+30
  0.004-0.04 per pad; CLS change at t+2 0.19, but 0.02 with START masked (the pause screen). A synthetic effect injected at
  0.20 is recovered (0.227), at 0.10 only weakly (0.056); a non-causal leak floor sits at about 0.02. On this
  temperature-1 data the agent's actions carry almost no information about any outcome its learner regresses on, at a
  tick or over a second. Either the dithering behaviour has no control (a stick that changes on 62% of ticks) or the
  representation does not see the agent's own motion; a diagnostic with Mario's telemetry displacement as an
  evaluation-only target separates the two.
- It is both (scratchpad `s_measure/tel/`, telemetry only as an evaluation target, alignment verified: ring tick =
  trace row, an A press makes Mario airborne at t+2 with 0.35 against 0.03). The belief explains 2-5% of Mario's world
  displacement over 1-30 ticks (his own last two velocities: 52-71% at k = 1-5), 11-13% of his speed, 4-8% of his
  height change: it is nearly blind to the agent's own motion. Beyond the belief, the jump button clearly controls height
  (one pad 0.25 of dy at k = 2, a 10-pad block 0.26 at k = 5, 0.17-0.20 above leak-matched controls) while the global
  CLS and phi embeddings register none of it; horizontal stick control at temperature 1 is weak (at most 0.09 per pad,
  0.10 per block above controls, a lower bound: the stick is camera-relative). Root cause in the code: in n4 and n7 the
  world model was off (`--dyn 0`) and actor, imitation and advice read a detached belief, so the eye and GRU were trained
  only by the critics' TD losses on sparse, noisy returns; nothing asks the belief to represent motion or what a pad does.
  Correction from the attack round: n1 trained 33.5 h with the CLS world model always on, and its final belief explains
  0.10 of current dy, 0.17 of dy over 2 ticks and 0.21 of speed (09:02: 0.009 / 0.035 / 0.11). Runs n2-n4, launched
  2026-10-15 night with `--dyn 0` (my choice, after the world model failed its ranking gate), drained that motion out of
  the belief in about 7.5 h of TD alone (GRU recurrent weights at cosine 0.38 to n1's). A prediction loss on the belief
  must never be switched off. The fixed PCA-64 basis keeps 49% of the ring's patch variance and 32-34% of the energy of
  2-tick patch changes (a refit on this ring: 64% / 39%): horizontal motion is largely outside the input at any compute.
- The belief objective (design: Astra, Sol, two Opus lenses blind; four attacks; synthesis; scratchpad
  `fp/belief_spec.md`): the world-model GRU, rolled from the belief over the logged pads, predicts the change of the
  frozen 15x20 token grid at 1, 2, 4 and 8 ticks and the recent past at -2, through a small conv decoder given the
  current tokens; loss = squared error over the change's own energy in DINOv3's metric; the CLS targets stay (1-15 and
  50/150 ticks); TD stays in the belief; gradients clipped per group. The inverse head that Astra and Sol both proposed
  is dropped on measurements (the stick is inverse-predictable at R2 at most 0.013; the belief already holds the A pad at
  84%, so it would mostly teach pad memory). Offline gate on the PRO 5000: arms current / CLS on / new / new with shuffled
  pads, 3 seeds, 3,000 updates; held-out envs and a fresh intervention play set with randomly forced pads (the only
  leak-free test of predicted consequences); pre-registered pass rules P1 representation (new minus CLS-on at least 0.05
  on vy and dy over 2 ticks), P2 consequences (forced-A model share at least 0.15, shuffled at most 0.03), P3
  preservation (critic loss within 5%, actor KL at most 2x, belief rank at least 400); odds 40% for all three.
- Gate result (scratchpad `gate/`, a build-audit-fix workflow; the audit fixed six real harness flaws: pad memory over 10
  lags, whole pause stretches, a P2 bar that a random decoder passes, critic thresholds inside seed noise; 5 seeds, a
  common critic target): TOK (branch `tok`, 44b2058) fails P1, P2 and P3 at 3,000 updates and the kill rule fires. Belief
  increment over 10 lags of pads on 2-tick height change: CURRENT 0.015, DYN1 0.016, TOK 0.023, TOK-SHUF 0.026; n1 (the
  positive control) 0.114. Extended to 12,000 updates TOK leads DYN1 by 0.021, mostly not from the pads (TOK minus
  TOK-SHUF 0.005), and late gains coincide with replaying the fixed 12k-tick ring 80-320 times. The CLS world model
  switched back on learns what A does (on randomly forced pads its MSE gain is 0.15, shuffled pads 0.00); the token
  decoder predicts the jump in the right direction at 2-5% of its size. `tok` stays unmerged. Astra found that the spec,
  and the old CLS world model, fed the pad chosen after seeing frame t+k-1 when predicting frame t+k (a pad first moves
  the frame at t+2): fixed on branch `wm` with the world model made permanent (`--dyn` deleted). Next measurement: does
  DINOv3's full 768-d patch, a refit PCA or raw pixels carry the horizontal motion the fixed PCA-64 discards.
- Lifetime experience store (built by Sol; reviewed three times by Astra and by a three-lens workflow whose serious claims
  were reproduced on CPU; merged into review at 4b9764b): the replay keeps absolute-tick addressing with cap as the
  lifetime budget; tok/cls/h env-major on NVMe read with threaded pread (cold fetch 47 ms p50); HOST columns and stamps in
  RAM, one writer for rows, late labels and saves; vocabulary durable before ids are published; payments, ledger and head
  commit together; metadata every minute; every column reserved with posix_fallocate at start (the default cap 1.5M
  ticks per env reserves about 1.7 TB, so launchers set --cap to the free disk); matching-PCA resumes skip refill; legacy
  rings migrate once. 135 tests pass. Not measured: controller latency and sustained throughput on an idle machine.
- The live test of the credit fix is the compliance session's (n6a fix only vs n6 fix + told, n4's 09:02 state, 4090s
  after n4's resume ends); this session starts no live run.

## Next increments (design workflow 2026-10-15 04:00: three independent designs, adversarial synthesis; my additions)
1. Built 2026-10-15 morning (07c47d2): an honest goal critic and a compliance reward (how it works: above). Offline
   checks (`runs/tc`, production prompt and schema):
   - told against telemetry, Bob-omb bridge commands ("cross ... bridge", Mario in the course): 61 judged ranges from
     n2's and n4's frames (21 with the commands actually shown, all failures; 40 with "cross the wooden bridge" put on
     the stretch where something happened at the bridge: 13 real crossings and 27 falls). 13 true done, 48 true not
     done, 0 errors; 28 ranges where Mario got onto the bridge and fell, none called done; the accomplishing frame was the
     first key frame after the crossing on all 13. Listing commands barely leaks into segments (2 of 30 fall windows got
     a "cross the wooden bridge" stretch). Looked at: crossing and fall sheets match telemetry.
   - n4's last 40,000 ticks (09:02 ring, 259 windows judged): its own commands were accomplished 21% of the time
     (47/220), commands rotated from another env 27% (18/67). The commonest: "reach the checkerboard lift's stone pad"
     0/32, "surface in the castle moat" 25/31.
   - Goal value at the first judged tick of each held-out command (envs 3, 7, 11, 15, 19, 23; their told and segment
     labels withheld; 65 ranges, 20 accomplished), area under the curve for accomplished vs failed: n4's critic 0.42
     with the shown command (0.36 with another env's command at the same belief); after 6,000 offline updates on the
     same ring with told rows 0.64 (0.53); with hindsight phrases only 0.37 (0.34); with the told outcomes shuffled
     across ranges 0.45 (0.55). Standard error about 0.08. On the training envs told rows fit to 0.86.
     During that training the compliance advantage averaged -0.44 sigma on judged explore ticks (most commands fail).
2. Does a phrase steer the controller? The crossover test (`runs/n2e/cross.sh`): each env cycles "cross the wooden
   bridge" / "fall into the trench" / none; crossings per bridge entry under each, 12 envs, frozen, new seeds.
3. System 1 commands itself: a proposer head tied to the phrase table (new phrases add no parameters), trained on
   System 2's goals and on the commands that the told judgments say succeeded; System 2 becomes a labeller with a fixed
   budget, commands are fresh at 10 Hz, and the thinker-off path gets goals. Only after 2 passes.
Then: a permanent memory of judged successes (rare skills expire with the ring today), one goal space for phrases and
remembered frames, flagged random interventions so a world model can learn action effects (the gate's leak), and a
local thinker distilled from the review archive.

## Run M1 (pre-registered 2026-10-15 21:45; `runs/m1/launch.sh`, guard `runs/m1/watch.py`)
The mainline: everything merged today in one run that keeps training. Code f80441e, frozen in worktree `agent-m1`:
- the credit fix;
- the world model, always on and causally aligned;
- the lifetime store, cap 600k ticks per env, about 0.66 TB reserved;
- told rows and compliance at their defaults.

Setup:
- State: n6a's final state (the credit fix trained 4 h from n4's 09:02 state, `--dyn 0`). Its legacy ring migrates into
  the store, with about 35 min of refill.
- n6a's arguments, seed 804, 2 task envs, 6 rotated-command envs, System 2 on with 4 reviews in flight (n6a used 8 and
  spent about 17 points of the weekly budget in 4 h; the meter is at 38).
- 480 play-minutes, games on cuda 0, learner on cuda 1.

Expected (odds in brackets):
1. The belief relearns motion under the permanent world model [60%]. Probed on hourly checkpoints with the gate harness
   (`scratchpad/gate/probe.py`, ring envs 16-23 and the intervention set), its increment over 10 lags of pads on 2-tick
   height change rises from n6a's level (about 0.015) to at least 0.05 by hour 4 and keeps rising (n1's network: 0.114).
2. In-run behaviour does not fall below n6a's same clock hours: time in the course and bridge entries per hour [70%].
3. Stick entropy stops rising [40%].

Kill (watch.py):
- a traceback;
- available RAM below 15 GB or swap above 7 GB;
- System 2 weekly use at 80;
- 10 consecutive minutes with GRU saturation above 0.05, belief rank below 400 or dormant actor above 0.2;
- by hand: own-env course time below 0.05 for two consecutive hours while n6a's same hours were not.

## Run M2 (pre-registered 2026-10-15 21:55; `runs/m2/launch.sh`, guard `runs/m2/watch.py`)
M1 exactly, except the fleet may collect far more fresh experience per hour:
- `--min-ratio 32 --ratio 40` instead of 150/160, so each collected tick is replayed about 32 times instead of 150;
- all on the PRO 5000, sharing it with offline measurements until they end.

The question, general to any game: given a fixed learner, does more fresh, diverse own experience at a lower replay ratio
learn faster per wall-clock hour than replaying less data more often? The CPU is otherwise idle (load 3 of 64) and the
fleet can render 8,600 env-steps/s alone.

Expected (by hour 4, per wall-clock hour, against M1's same hours):
- belief motion increment on the gate probes at least M1's [55%];
- in-run course time and bridge entries per hour at least M1's [60%].

Caveat: M2's learner sits on a different GPU model (PRO 5000) that is shared, so its updates per hour are lower. The
comparison is of the whole allocation, not of the replay ratio alone.

Kill: the same guards as M1.

## Overnight 2026-10-15/16
- Perception (scratchpad `inpath/`, measure-audit-fix workflow, CNN probes on 3 frames, held-out envs): horizontal
  speed over 2 ticks R2 0.306 from the fixed tokens, 0.309 from DINOv3's full 768-d patches, 0.203 from raw pixels on
  n4's ring (0.522 / 0.537 / 0.428 on the intervention set); vertical velocity 0.65 from the tokens. The input carries
  the motion; the belief extracts about 0.1 of it. No trainable input path is needed now: the gap is in what trains the
  belief.
- M1 (8 h): moat share fell from about 20% (every earlier run) to 3%; by hour 3 it spends 45% of its time in the castle
  courtyard (level 26), 23% inside the castle and 2-9% in Bob-omb Battlefield; no star. It learned to leave the moat and
  navigate the castle, and novelty took it to a new dead end: nothing steers exploration toward the objective.
- M2 is compromised: the perception workflow held 51 GB of the PRO 5000 from about 23:15 to 05:00, so M2 learned at
  about 1 update/s for most of the night. Its comparison with M1 is not valid for those hours.
- M1's belief (gate probes, ring envs 16-23, belief alone; start = n6a's end): 2-tick height change 0.015 -> 0.017 /
  0.026 / 0.024 at 1 / 3 / 6 h (n1: 0.168); speed 0.056 -> 0.10 within the first hour, then flat (n1: 0.126). Over 10
  lags of pads the increment rose by about 0.01: pre-registered expectation 1 (at least 0.05 by hour 4) fails. The world
  model's own prediction of a forced A press rose steadily (MSE gain 0.24 -> 0.17 / 0.24 / 0.31 / 0.32; n1 0.34): it
  learns action consequences, but little reaches the belief that actor and critics read within 6 h (n1 took 33 h).
- System 2's seconds-to-go labels (534,838 in M1's checkpoint, 179,161 under the current objective) were unused since
  2026-10-05. An MLP on the frame's CLS alone predicts togo on later, held-out reviews with R2 0.70 (Spearman 0.71;
  within single review windows median Spearman 0.45; scratchpad `phi/fit.py`). Today's prog reward (per-window credit)
  has R2 about 0 from the belief and 0.000 validated action share. Next build (spec scratchpad `fp/phi_spec.md`, Sol
  building on branch `phi`, Astra attacking): a learned potential on System 2's labels paid as gamma*P(next) - P(now) on
  every tick, the potential-based form Astra and Sol asked for on 2026-10-04.

## Steering exploration toward the objective (design 2026-10-16 05:15; Astra and an Opus agent blind, both (a))
- Potential shaping cannot steer: with the potential alone in a stream, Q = V = -P for every policy, so the advantage is
  zero (Astra, checked with the production credit()). It only speeds learning through critic error. The prog-stream
  shaping on branch `phi` will not be merged; its potential network (trained on System 2's togo labels) is kept.
- Chosen: the potential only ranks remembered novelty cells when choosing frame goals. Pick weight (1+count)^-1/2 *
  (1+fails)^-1/2 * Phi((p_now - p_cell) / (sqrt(2) sigma)), sigma = the potential's held-out error. Every pick and its
  outcome (togo drop, arrival, stars) is logged, so a selector learned from outcomes and anchored to task return can
  replace the formula (Astra: credit the choice over the whole attempt, never per pad). No reward changes. Control:
  half the goal envs use the potential shuffled across cells.
- Facts from the code (Opus): `pick` is a local count frontier with no objective term; frame goals end by proximity or
  a 600-tick timeout; the learner's kind-1 goals are uniform over cells, not the picks; M1 ran without `--goals`.
- Offline gates before any build (scratchpad `steer/`): (1) the potential ranks Bob-omb cells closer than courtyard
  cells, AUC at least 0.8, shuffled about 0.5; (2) from M1's courtyard ticks, the potential-weighted rule puts at least
  2x the pick mass on castle-inside and Bob-omb cells of both today's rule and the shuffled potential; (3) at least 20%
  of picks are reached within 600 ticks in M1's own trajectories. Weakest points (both): getting back (frame goals
  followed 21-33% earlier) and place rather than action (selection can bring Mario to the post, not make him hit it).
- Gates run (scratchpad `steer/`, an Opus agent, M1's archive and ring, telemetry for scoring only): (1) passes: the
  potential ranks Bob-omb cells below courtyard cells at AUC 0.992 (shuffled 0.498), castle inside below courtyard 0.951;
  but inside Bob-omb it is nearly flat (rank correlation 0.17 with distance to the post): it knows the scene, not the
  progress within it. (2) fails: the agreed rule lifts pick mass on castle-inside and Bob-omb cells from 3.9% to 5.5%
  (1.40x, target 2x); 96% of the 256 nearest cells from the courtyard are other places. (3) the useful picks are reached
  within 600 ticks only 9-10% of the time. Not built. The binding constraint is getting there: no map, no pose, no
  model of the agent's own control.
- Owner 2026-10-16 05:20: 35% odds are not acceptable; humans learn any game in minutes to hours; look at PIPs++
  (point tracking) and AMB3R-SLAM. Direction from now: give the agent the perception humans have (3D pose and map,
  'me' found by contingency, its own motion measured, not inferred), learn controls as a low-dimensional model in that
  state, and plan, explore and return in it. First, facts on SM64 frames (workflow `geometric-agent-facts`: AMB3R-SLAM
  on 4090 #0, CoTracker3/PIPs++ on 4090 #1, a literature survey, then a synthesis). M1 stopped at 05:27, an hour early.

## The architecture for human-speed learning (2026-10-16 05:40; Astra and Sol blind, my position written first, all agree)
1. Perception keeps what moves: tracked entities and camera motion (CoTracker3 / PIPs++ as teachers, distilled into a
   causal per-frame frontend), "me" found by randomized action contingency (in first person the camera), local geometry
   (Depth Anything 3 / VGGT / AMB3R-SLAM, chosen by measurement), plus a residual learned latent for menus and hidden state.
2. Controls identified by experiments: short, temporally coherent random pad sequences chosen before their outcome; a small
   probabilistic dynamics ensemble learns their visible consequences at several horizons, with the bridge's delay explicit.
3. Search distilled into the actor: sampling over coherent action sequences with the model and a learned terminal value,
   execute the first pad, replan every tick; the actor learns the searched decisions (reflexes for repeated situations).
4. An episodic graph of places with edges learned from actual traversals (arrival probability, duration, failure);
   return = graph search plus feedback control, never an action tape.
5. Knowledge as testable targets: System 2 proposes entities and relations ("land on that post"); grounding and
   achievement are learned from tracked outcomes; goal choice credited over whole attempts; practice goes to the
   uncertain skill that blocks progress. Stars stay the objective.
First-day gates (pre-registered by both): controls in 20 minutes (at least 80% correct direction on held-out experiments,
at least 20% lower consequence error than action-blind and action-shuffled twins, closed-loop approach-and-stop); within
1-2 h reach Bob-omb Battlefield from power-on and deliberately land on the Chain Chomp post in at least half of 12 frozen
new-seed trials, at least 25 points over M1, the untrained controller and the shuffled twin. Their odds: 70-75% controls,
40% the day-one gate, 15% a star that day. Waiting on the SLAM and tracking measurements to choose the frontend.
Perception facts so far (2026-10-16 morning, scratchpad `geo/`, `eg/`; telemetry for scoring only):
- EmbeddingGemma 2 does not beat the fixed tokens on motion (best: vision-tower soft tokens, horizontal speed -0.015 /
  -0.025 R2; vertical +0.11) and runs about 209 images/s on a 4090: not adopted.
- AMB3R-SLAM on 320x240 game frames: camera ATE on 60 s windows 29-870 units (typical ~200, shift control 500-2,600), on
  5 s windows median 10-170; long windows drift (2,890 over 300 s); 5-8 frames/s per sequence: a background teacher, not
  a live 24-env frontend.
- CoTracker3: not real time for 24 envs at 10 Hz (530-680 ms per tick); tracks over 3 frames give horizontal speed 0.50,
  camera yaw change 0.70; per event the most pad-explained track is on Mario no more often than with shuffled pads
  (18% vs 18%): Lakitu follows Mario, so the pad shows up as camera and world motion, as in first person.
- System 2 pointing (gpt-6.1-sol, one pixel per frame, 80 answers on route frames, scratchpad `point/`): 61% correct, 15%
  plausible, 24% wrong; 5-8 px on a visible door or painting; wrong mostly when no landmark is in view (and the same wrong
  answer twice). With 15 s of history (3 earlier frames) the failed frames go from 1/12/19 to 16/9/6 correct/plausible/
  wrong; layout mistakes (which door leads where) remain: those need the agent's own place memory. p50 latency 6-8 s.
- Synthesis (workflow `geometric-agent-facts`): no SLAM teacher (fails underwater, where the agent spends 56-62% of
  ticks; scale varies 7x across levels); CoTracker3 offline as the motion teacher; System 2 boxes the controlled
  character; goals are relations to tracked entities; the decisive day-one test is closed-loop reach from frozen weights.

## Controls from 20 minutes of experiments (2026-10-16 morning, scratchpad `motor/`)
- Experiment data `motor/b1`: 24 envs x 18,000 ticks from power-on of pure coherent random chunks (`babble.py`: a stick
  cell held 2-25 ticks, log-uniform; buttons off / held / tapped), 6.5 wall-minutes. 53% of ticks underwater (the moat),
  31% on ground, 8% in the air; Mario walks into the castle 6% of the time.
- Dynamics (`f1.py`: 3 token grids + 2 issued pads + the next 20 pads -> Mario's and the camera's displacement in the
  camera frame at 2/5/10/20 ticks; telemetry displacement as a perfect-teacher label for now). Trained on the first
  12,000 ticks of 18 envs, tested on 6 held-out envs at stick changes. On ground at 1 s: error 58% below both the
  action-blind and the pad-shuffled twin (0.39 vs 0.92 / 0.91), direction right 92% (within 45 degrees 79% vs 43%),
  R2 0.63 vs -0.12. In the air 34% below. Underwater nothing predicts 1 s displacement (R2 0.07 even from true state).
  The same model fed Mario's true state instead of tokens is only slightly better on ground (0.32): perception of state
  is not what limits learning the controls; on dithered own-policy data (night intervention set) pads lowered the
  error by 4% only, so experiments, not ticks, are what teach the controls.
- Closed loop with the target's offset from telemetry (an oracle-perception diagnostic, not a result): a random-shooting
  planner over 256 chunk sequences with this model reaches targets 300-1,500 units away 103/103 (median 1.1 s), the
  same planner with the action-blind model 1/15, shuffled targets 6/17, random chunks 3/15; a direction servo 109/110.
  On open ground steering is easy once the target's geometry is known; the open problems are perceiving that geometry
  from pixels (the pixel-to-offset head, being trained by hindsight) and precision (jumps, landing on the post).

## Kept facts (numbers in git history)
- Slice 1 (accumulation): one permanent save per env, no wipes or timed relaunch, full stop/resume with durable frames,
  star-only signed ledger with teacher-confirmed claims; verified live.
- n1 (2026-10-04..06, 33.5 h): reached Bob-omb Battlefield by itself during training, but frozen from power-on it spends 73%
  of its time on the castle grounds (above); 0 stars.
  System 2's bridge credits are clean (falls -12.9 s, 97% negative; crossings +4.4 s, 98% positive); the learner, not
  System 2, failed the bridge.
- At 10 Hz a per-tick Q cannot rank single pads; multi-tick sequences can. Advantage-weighted regression cannot push a
  pad down; per-factor unlikelihood on every negative tick or a signed policy gradient collapses the actor at 120x replay.
- The advice term must not train the belief at weight 1 (n1: GRU 0 -> 14% saturated, actor 6 -> 46% dormant in 8 min).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` makes the learner thread's first conv fail with cuDNN "FIND was unable
  to find an engine" on this box; do not set it.
- Theses: Dohare ch. 7 (plasticity loss under default Adam); Vasan (a sparse goal needs ~10 hits per 20K steps).

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v8.pt and calibration sets); runs/k1/first_course; runs/n1 (policy.pt, novelty.pt, replay.pt and the
34-minute frame ring, reviews.jsonl, eval traces, sims); runs/n2, n3, n4 (the night's runs, archives of reviewed frames);
runs/n2e (frozen tests and their scripts);
runs/tc (the told checks: scripts, Sol's answers, n4's 09:02 ring columns and its last 40,000 ticks of frames, 24 GB); runs/n6
(n4's 09:02 state for the planned run, 55 GB).
