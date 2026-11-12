# State (2026-11-11, evening): the recipe is built in the one network and measured link by link. 1 star of 120, no second star. Read this, then AGENTS.md

## Where the agent stands (read from all 15,232 body-hours on disk, R561)

- **One star, 'Behind Chain Chomp's Gate'**: 99 real takings (62 by frozen weights with the planner, 25 in closed-form runs,
  12 in training), no body ever held two. 6 of the 105 logged star events are false HUD reads.
- **What play in the course looks like**: the median visit lasts 63 s, 76 percent of visits end in a death, 94 percent of
  those by the Chain Chomp within 1,000 units of the post. 124,213 visits came within 300 units of the post, 4,995 stood
  on it, 2,438 landed a pound, 227 released the Chomp, 99 took the star.
- **Toward a second star nothing has happened yet**: no visit ever stood within 1,500 units of the summit (highest stand
  without a warp 2,742 of 4,293), Whomp's Fortress was entered 88 times (highest 1,398 of 3,584), the slide never; never a
  cannon, a shell or a heavy lift (the summit star needs one); pick-ups 0.13 per course body-hour.
- **The teacher cost 300,000 tokens per body-hour** (745.7 M over 2,482 body-hours); the star run O13-train spent 36 M.

## The recipe as built (scripts/one.py 2,2xx lines, couch/agent/one.py; commits 73478517 to today's last)

One network, three jobs, read under a goal sentence. For each part: its learning signal, why compute makes it stronger,
and what 11-11 measured.
1. **Predict what its presses do** (trunk, two latent models, decoders). Signal: its own next frames and senses. More
   bodies give more transitions. Measured: executed against shuffled presses 0.83-0.89 at 1-5 s (old); against other
   presses from the same moment the signal is small (see 3).
2. **Value in the game's own terms** (head `out`). Two forecasts fitted to what really followed, on real and imagined
   states, never to their own output: the counter events of the next seconds, and whether this life ends with the goal's
   event. Every row of every life is a label. Measured: a coin within 3 s at AUC 0.92 on held-out bodies, 0.83 on another
   day's run (R563). The whole-life forecast has had no star to learn from yet (no saved replay holds a star life).
3. **Search** (64 imagined 3-s futures per choice, scored by the progress sense, pay, death and the forecasts).
   Measured, frozen, same weights (R564): search lives enter the course 1.6 times as often as lives played by the policy
   alone, collect 1.7 times the coins and stand on the post top 2.5 times as often. So search does beat the first guess.
   The forecast in its score changed nothing (22.96 against 22.90 coins per hour of life); its edge offline is 0.60
   against 0.53. What search follows is the teacher-taught progress sense.
4. **Act** (policy). One rule moves it (`confirm`): imitate the pad played by how much more counter events really
   followed than the play-time forecast said, plus, in a life that took the star, by how little the star was expected;
   positive part only, zero when a death follows within 6 s. The credited pad goes through the policy's linear layer.
   Measured offline (R562, R563): through the deep head it memorises (+0.17 nats on credited bodies, +0.01 on held-out
   ones), through the linear layer it carries a little (+0.09, z 3.4). The old learner: +0.03, and +0.14 before deaths.
5. **Goals are sentences** (`--goal "a|b"`): a frozen local text encoder gives each a vector once, kept in the checkpoint;
   a linear map of it shifts the state read by the policy, the progress sense, the forecasts and search; a life that
   takes a star is filed under that star's sentence; frontier and pay reference are kept per sentence. Not yet measured live.
6. **The teacher, once per new thing** (`--judge-tokens`, `--teach`, `--judge-new`): a hard token budget, only lives of
   the named sentences, only lives that claim progress or found new places. Not yet measured live.
7. **What was learned before is held** (`--hold`, `--lr-warm`): the policy and the teacher-taught senses are pulled to the
   start network's reading on current play and on imagined states; only a confirming outcome or a fresh answer moves
   them. A cold optimizer warms up over 2,000 updates. A passed frozen read makes a checkpoint the next start network.

## What 11-11 measured live (every card has a prediction.json written before launch)

- **C3-search (R564)**: search against policy alone, and the forecast in search, above.
- **C4-learn (R565)**: 100 body-hours of the confirmed-choice rule, teacher off, without a hold: the route was lost. Its
  64-hour checkpoint, frozen beside its start network, entered the course 2.7 times per body-hour against 16.7.
  Causes found afterwards on stored play: the learner started with a cold optimizer (event sense moved 30 logit units
  squared in 10 updates, the trunk state 6 percent), and nothing held the teacher's senses once its rated rows had left
  the replay (imagined progress rise 0.29 to 1.45). Every checkpoint that gained a head since 11-05 started cold, so the
  11-06 verdicts 'the learner loses the route in 10-20 minutes' (R450, R453-R455) are confounded.
- **C7-hold**: the same run with warm-up and hold. RESULT PENDING.
- **C5-summit**: two sentences in one network, teacher budget 4.0 M tokens. NOT YET RUN.

## Which link fails, sized

- **Supply at the decisive spot.** A body is on the post top 3 s per body-hour and pounds there 12 percent of the time
  (R432). For the summit star the first link has never happened once in 6,931 course body-hours.
- **Credit is thin and partly miscast.** 86 coin events in 50 body-hours of replay; many credited pads are a still stick.
- **Search's own guide is the teacher's.** In the game's own terms search has no slope before the first success.
- **Learning online needs the hold.** Without it the player is gone within 64 body-hours.

## How to run

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (236 tests). After any change to the loss, a
  two-minute learning smoke on 8 bodies before a launch: the unit tests do not run mixed precision or the learner process.
- **Memory first.** One learning run holds 39 GB of shared memory and about 6 GB more; `/dev/shm` is 63 GB, the box has
  125 GB and no swap. One learning run at a time; frozen reads (5 GB each) fit beside it. Check `free -g` before a
  launch. The code refuses to start under `--mem-floor` (16 GB) and stops itself at half of it.
- **Nothing heavy beside a real-time read** (a CPU test run took late pads from 1 to 20 percent).
- A frozen A/B (two 4090s, real time): `scripts/one.py --run <dir>/a --ckpt <net> --frozen 1 --rt 1 --envs 32
  --minutes 80 --device cuda:0 --gpus 0 --seed <s> --archive 1 --plan-share 0.5 --judge-every 0`, the other arm on
  cuda:1, then `scripts/frozen_read.py <dir>/a <dir>/b` (stages, and lives split by search and policy alone).
- A learning run: `--envs 32 --hours 100 --ckpt <net> --resume-from <run>/learn --device cuda:2 --gpus 2
  --learn-device cuda:0 --mem 1 --ev-pay 0 --judge-every 0 --hold 1`; with the teacher add `--goal`, `--teach`,
  `--judge-tokens <millions>` and say the budget first.
- Networks: start network of record `runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt`; the same with the fitted
  forecast head `runs/lab/C2-forecast/20261111-135210/fit/net.pt`; replay to resume `runs/lab/O13-train/20261105-122530/learn`.
- Surgery: `scripts/one_surgery.py <run> --device cuda:1 --out <file>.json` (credit on coin, star and death rows
  against random rows, the forecasts' fit, policy pull by term). This session's reads: `runs/lab/C0-reads/20261111`.

## Next, in order

1. Read C7-hold: is the route kept with warm-up and hold. If yes, C5-summit (4.0 M tokens).
2. A new sentence should first re-read stored play: let the teacher review the 50 farthest-ranging stored lives under the
   summit sentence (about 1.2 M tokens once) before any body plays toward it.
3. Search by whole decisions: commit to the picked plan for about a second (held pads reached 2,742 on the mountain
   and died a tenth as often; the planner replans every 0.3 s).
4. Credit the cause, not the last second: confirm a choice by the forecast's rise across it, not by the coin alone.

## What the record says (details in docs/FAILED.md; grep it before proposing anything)

- A drive the agent can satisfy cheaply is farmed: novelty, rarity, learning progress, a learned predictor of reward.
- One tick of one pad carries almost no information about any return; held decisions and chunks do.
- The teacher rated places, so the weights learned the commute it graded and nothing past it.
- Views are not places, and the agent moves the camera.
- Hand-written behaviour buys a number and leaves nothing learned.
- A deep head given a few thousand credited decisions memorises them; a forecast given every row generalises (R562, R563).
- Runs do not repeat per seed on this box. Batches of 8 have misled many times.
