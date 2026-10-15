# State (2026-10-15 07:30 CDT, second session on the Linux workstation)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `review` is the system described here. Run n1 (33.5 h, 2026-10-04..06) is described in git history at f29390b.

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
   were lost with the ring. Now: a 96,000-tick ring in RAM (about 80 minutes at 2x real time) and every reviewed key frame
   archived with System 2's answer (`run/archive`), the start of a dataset that can train a local thinker.
Still capping it (each stays as written with 100x compute):
- Perception is fixed PCA of frozen DINOv3 patches (`replay.Tokens`); no trainable pixel path.
- Memory: 8 s training windows (`learn.py`, burn 40 + train 80 + n 10 ticks); the goal input carries the objective instead.
- The goal critic that ends a command learns only from System 2's hindsight phrases, which were achieved by construction:
  it never sees a commanded step fail, and nothing rewards the controller for doing what it was told (next increment 1).
  Commands come 40-60 s after their 60 s window.
- System 2 is hosted and metered (gpt-6.1-sol, 8 calls in flight, a quarter of the play reviewed). Open local VLMs measured
  unfit as reviewers (below). The archive is the path to distilling it locally.
- Thinker off: frame goals now train by the same hindsight imitation (`--goals`), but goals are picked among novelty cells
  with hand-set radius and neighbourhood (`novelty.py`, tau 0.3, 256 nearest), and phrase and frame goals sit in two
  separate input slots. Not run live yet.
- No imagination or search: the world-model gate failed its leak-free version (below).
- Rare successes expire with the ring (80 minutes); the star sensor is a HUD reader confirmed by System 2 and cannot read 100+.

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
- System 2 reviews 60 s windows (40-48 key frames, contact sheets, gpt-6.1-sol medium, about 40 s a call, 8 in flight)
  and returns per frame place, togo, credit, state, advised pad, then events, next, goal (the next step, at most 8 words),
  and segments (what the player did in each stretch). credit is the progress stream's reward on exactly the reviewed
  ticks; advised pads train the advice head (command-blind, used only on rows without a command); goal becomes the env's
  command; each segment's phrase id is written onto its ticks (`gdid`); the command shown is logged (`gcmd`); every
  reviewed key frame is archived with the answer (`run/archive`).
- Learner (15 updates/s on a 4090, a 96k-tick ring in RAM, `--ring-device cpu`): the four critic streams as before (task,
  goal, explore, prog); explore rows train with the command they were shown (20% dropped); every labelled tick trains the
  actor by imitation of its own logged pad under the phrase of what it did (explore mode, belief detached); a share of
  rows whose first tick carries a phrase trains the goal stream on that phrase (time to where the next labelled stretch
  begins, fit only before arrival), which is what ends commands; the push-down on judged losses stays off goal rows.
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
  against 32 ticks per env in hour 0, on the top 41 against 1); no hit, no star. n4 runs to about 09:04, then
  `runs/n4/resume.sh` resumes it for 240 minutes (stop both with `touch runs/n4/STOP`).
Against the pre-registration: navigation kept (met, weakly); post targeting kept (failed); bridge crossover (direction
right, too few entries); one phrase steers behaviour (castle door, p 0.015).

## Next increments (design workflow 2026-10-15 04:00: three independent designs, adversarial synthesis; my additions)
1. An honest goal critic and a compliance reward. Today the goal critic only sees System 2's hindsight phrases, which
   were achieved by construction, so it never learns that a commanded step can fail, and nothing rewards the controller
   for doing what it was told. The review lists the commands that were shown in its frames (from the ring's `gcmd`) and
   returns, per command, the frame where it was accomplished or 0 (`told`); a ring column marks judged / accomplished
   ticks; "told" rows train the goal critic under the shown command with failures included, and the goal stream joins
   the actor's advantage on commanded rows. Test: told against telemetry for bridge commands; AUC of the goal value on
   held-out outcomes against another env's command at the same belief. First offline check (`runs/n4/told.py`, n4's
   archive + the commands its ring logged): Sol judged 14 shown "cross the bridge" commands, agreeing with telemetry on 13
   (one false "done"); none of those windows held a real crossing, so recall is untested. Half of the "bridge" commands
   meant the castle's moat bridge, not Bob-omb's: phrases need the scene to disambiguate.
2. Does a phrase steer the controller? The crossover test (`runs/n2e/cross.sh`): each env cycles "cross the wooden
   bridge" / "fall into the trench" / none; crossings per bridge entry under each, 12 envs, frozen, new seeds.
3. System 1 commands itself: a proposer head tied to the phrase table (new phrases add no parameters), trained on
   System 2's goals and on the commands that the told judgments say succeeded; System 2 becomes a labeller with a fixed
   budget, commands are fresh at 10 Hz, and the thinker-off path gets goals. Only after 2 passes.
Then: a permanent memory of judged successes (rare skills expire with the ring today), one goal space for phrases and
remembered frames, flagged random interventions so a world model can learn action effects (the gate's leak), and a
local thinker distilled from the review archive.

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
runs/n2e (frozen tests and their scripts).
