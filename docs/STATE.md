# State (2026-11-14): 1 star of 120, no second star. Nothing is running. Read this, then AGENTS.md

**New on 11-13 (R582-R585): the agent has a memory of its own star lives (`Way`, `--way 1`). Nothing learned acts
on it yet, and no star has come from it.** It keeps its own states and pads as it plays; each time it takes a star it
refits one linear read in closed form, in 4-6 s on a 4090, with no gradient step and nothing else in the network
touched. Given the 22 kept star lives:
- **The reads are right on fresh play** (13 releases on 11-13, every arm): the forecast 'this life ends with the star'
  is 0.002 before the pounds and 0.67 at the median 10-40 s after the release (above one half in 9 of 13); the way read
  orders true distance to the star at rank correlation 0.82 (0.84 within 300 units, 0.56 at 600-1,200, 0.13 at
  2,000-3,000, 0.002 beyond).
- **It refits at play**: a body took the star, the loop added that life and refitted in 5.6 s while playing (R584).
- **The agent's learned parts cannot act on it.** After a release the policy holds the stick still on 91-95 percent of
  ticks and the world model loses the freed world when it imagines walking, so search with the read does nothing.
- **A rule I wrote by hand to act on it is out of the code (D072, 11-14).** On 11-13 I made a released body stop
  practising and hold a stick direction while the read rose. That is not the agent's learning; the owner called it and
  it was removed. What it showed stays as a fact about the read, not about the agent: one body stood under the star
  27 s after the release. **Do not write the action by hand again.**
- Memory arms together: 3 stars in 472 body-hours; the control 2 in 89. Every memory arm was on the post top less
  often than the control (2.6-3.1 episodes per body-hour against 3.7); I found no mechanism and have one control arm.
- **Ask the owner before any run longer than an hour.**

## Where the one star's time goes (R582, R584; telemetry, evaluation only)

- A frozen run of 98 body-hours is on the post top for 154 s in 272 episodes, lands 54 pounds in 33 lives, frees the
  Chomp 7 times, takes 4 stars. Today's control (88.7 body-hours, `--kappa 0.25`): 43 lives with a landed pound, 17 with
  two, 5 releases, 2 stars.
- In the kept star lives the three pounds fall within 2-8 s and the star comes 200-1,120 s later (median 443 s). After
  the release the policy holds the stick still on 91-95 percent of ticks and pounds the ground 16-21 times a minute;
  two of the control's five releases were ended by the agent's own lost-restart (the teacher's progress sense reads
  the freed world low). So credit aimed at the last 60-120 s before the star (R581, C12-C17) never reached the pounds.
- The star is taken 170-480 units above the ground, in a jump.
- The state forgets: 20 s after a body leaves the sight of the freed Chomp its forecast is back at 0.02 (R585).
- **Count releases by the post's height** (`runs/lab/E1-memory/20261113/releases.py`: standing on the post at 783, or
  a third landing). `scripts/post_read.py`'s three-landings rule misses a third pound that lands at 798; the record's
  227 releases are an undercount.

## The memory (`couch/agent/one.py` `Way`; `scripts/one.py --way 1 [--way-from <way.npz>] [--ww 1]`)

1. **Kept**: every third tick of every body, its trunk state and the three pads played after it (0.8 KB), the last
   400,000 decisions; a life that took the star is kept whole for good. `way.npz` is saved when a run ends and resumed
   with `--way-from`; `runs/lab/E1-memory/20261113/way.npz` is the 22 kept star lives. It holds no teacher's label, so
   a frozen read may carry it.
2. **The shortest remembered time to the star**: each remembered decision is linked to the next of its life and to its
   16 most alike moments of other lives, at the price of the time the agent's own state takes to change that much
   (measured from its own lives each fit; nothing less alike than its state after 3 s); shortest paths to the takings.
   The kept lives' own time to the star is 318 s at the median, the shortest remembered 28 s.
3. **One read, one closed-form fit**, lives without the star counted at their true share of play: the way = (this
   life ended with the star) x 0.997^(that time), on the state the world model imagines one search horizon ahead
   (`net.way`, read by search at `--ww`, off by default). The same fit on the state itself, and the forecast that the
   life ends with the star, were measured with `runs/lab/E1-memory/20261113/way_check.py` (as of commit 5ab5816d); the
   loop no longer computes them because nothing learned reads them.
4. **Nothing else acts on it.** The memory is a correct sense with no learned hands.

What the offline reads on left-out lives say is in R582; what failed offline (a read by nearest moments on imagined
states, recall of pads, a read of the forecast's coming rise, the time-to-star as a value for every state, straight
runs among search's candidates) is in docs/FAILED.md.

## In play on 11-13 (frozen weights, no LLM, lock-step, power-on, `--kappa 0.25`; one control arm, same hour)

Tests 3 to 6 played the hand-written rule that is no longer in the code (commit 5ab5816d has it).

- **Control** (88.7 body-hours): 5 releases; stars after 613 and 1,305 s; two ended by the lost-restart (192 and
  1,956 s); one cut by the end. After the release still 0.87-0.93 of the time, 1,770-2,519 units from the star.
- **Test 1, the way read in search** (`--ww 1`, 88.2): 2 releases; one star after 167 s, faster than each of the 17
  kept lives; one body 23 minutes without coming within 600 units. Before the release the arms are the same (R583).
- **Test 2, plus practising less by a draw against the forecast** (73.9): 4 releases; stars after 453 and 1,882 s; one
  924 s without it; one cut. Still 0.69-0.89: the standing is the policy's habit, not the practice routine (R584).
- **Tests 3 and 4, the hand-written climb with the forecast read each tick** (67.5 and 47.3): no release in test 3; in test 4 both
  releases ran off, forgot the release within 20 s and were restarted as lost at 100 s (R585).
- **Test 5, the forecast held for the life, the climb on run averages, no buttons** (34.2): 1 release; within 600
  units of the taking spot after 27 s (control 376 and 854 s, or never), under the star for 100 s, never jumped, then
  drifted away for good. Film: `runs/lab/E1-memory/20261113/films/test5_climb1_b4_release_then_climb.mp4`.
- **Test 6, the same with A, B and Z the policy's own** (160.9): **no release, so no answer.** 24
  lives landed two pounds and none a third; earlier frozen runs of this network spread the same way (0 of 18 in three
  of them, 25 of 53 in three others), and I do not know what separates the processes.

## Which link fails now

- **The three pounds** are as rare as before: nothing here touches play before a release (course entries, deaths and
  coins are the control's in every arm). No read from 22 lives resolves the post top (AUC 0.54-0.75 against ground
  within 300 units of it).
- **The policy and the world model have not learned the freed world**: the policy proposes standing there, and the
  world model loses it when it imagines walking (straight runs were picked in 12 percent of decisions). They have seen
  it 14 times in 561 body-hours and no credit ever reached it. This is the part of the agent's own learning that
  fails after a release, and only learning from its own play can fix it. The search read also seems to cost before
  the release (2.99 post-top episodes per body-hour against 3.73, 1.4 standard errors on pound lives): leave `--ww 0`.
- **The agent does not remember what it did this life** beyond 25.6 s: 20 s out of sight of the freed Chomp its
  forecast is back at 0.02.
- A new goal still has no slope past ground already stood on, and teacher tokens do not fall by themselves (11-11).

## How to run

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (239 pass). After any change to the loss, a
  three-minute learning smoke first.
- **Memory and disk first.** A learning run takes about 50 GB of memory and writes 42 GB; a frozen arm of 32 bodies
  takes 6 GB and writes 4-7 GB (plus 0.2 GB for `way.npz`). `free -g` and `df -h /` before every launch. Disk: 164 GB free, each one-hour test of three processes writes about 23 GB.
- **Start fleets one after the other**: two started in the same second race for ports and hang (wait for
  "Loading weights" in the first one's log).
- Lock-step, 32 bodies on a 4090: 60 body-hours per hour. A frozen arm with the memory:
  `scripts/one.py --run <dir> --ckpt runs/lab/O56-three/20261108-013218/merged/net.pt --frozen 1 --envs 32 --minutes 55
  --archive 1 --dump -1 --plan-share 1.0 --judge-every 0 --kappa 0.25 --way 1 --way-from
  runs/lab/E1-memory/20261113/way.npz --device cuda:0 --gpus 0 --seed <s>`; the control drops `--way 1 --way-from`.
  With the rule gone this arm differs from the control only if `--ww 1` is added. Read with
  `runs/lab/E1-memory/20261113/final_read.py` and `releases.py` once every `meta.json` exists.
- A learning run: as on 11-11 (`--mem 1 --ev-pay 0 --judge-every 0 --hold 1`, replay from
  `runs/lab/C7-hold/20261111-181147/learn`); `--way 1` works there too and survives the learner's publishes.
- Networks: start `runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt`; the network of the kept star lives and of
  today's runs `runs/lab/O56-three/20261108-013218/merged/net.pt`.
- Surgery: `scripts/one_surgery.py <run> --device cuda:2 --out <file>.json`.

## Next, in order

1. **The policy learns the freed world from its own play, with the memory as its critic.** Offline first, no box
   time: fit the policy's linear layer to the agent's own pads after a release, each weighted by how much the way read
   rose in the second that followed (what moved it along the shortest remembered way, not the 80 percent of
   standing), other play held; score left-out lives: does the stick leave neutral there, and do their moves toward
   the star become more likely than their moves away. My odds that it shows offline: 50 percent. Only then a frozen
   read of that network (about 10 releases, two hours on three cards; ask the owner first): odds that released bodies
   reach the star sooner than the control's 10 and 22 minutes, 25 percent.
2. **The three pounds are the binding link**: 2.5 releases per 100 body-hours today; a burst of two landed pounds gets
   its third in 50 of 179 over 17 earlier runs and the Chomp hits within 1.4 s in the rest. First read, offline: what
   differs between processes that convert (25 of 53) and processes that do not (0 of 18) under the same code.
3. **Credit where the forecast jumps**: `confirm`'s star term credits every row of a star life before the star was
   expected (500 s of walking); fitted instead to the 10 s before the forecast's jump, the policy's linear layer
   carries to left-out lives (+0.17 nats, +0.26 on the post top, A where pressed 0.33 to 0.40, Z 0.34 to 0.38,
   R585). Put that window into the learner, smoke it, then a frozen read of lives with a landed pound.
4. **What the life has done so far**: the `mem` state exists and is not trained
   to carry it. Needed before any goal that takes more than 25 s out of sight of its cause.
5. From 11-11, unchanged: a slope for a new goal (the teacher orders places, once per new place); `--kappa 0.25` as
   the default after an 80-minute real-time read; coin credit without the commute tax.

## The recipe as built (11-11, unchanged; details in R561-R581)

One network (`couch/agent/one.py`), one loop (`scripts/one.py`), read under a goal sentence: it predicts what its
presses do (two latent models); values in the game's own terms (`out`, `win`); search over 64 imagined 3-s futures
(a sharper pick, `--kappa 0.25`, is worth more of everything search values: R574, R576, R579); the policy learns a
choice only when the real outcome confirms it (`confirm`, through its linear layer); goals are sentences; the teacher
once per new thing on a hard token budget; what was learned before is held (`--hold`). Since 11-13: the memory above.

## What the record says (details in docs/FAILED.md; grep it before proposing anything)

- A drive the agent can satisfy cheaply is farmed: novelty, rarity, learning progress, a learned predictor of reward.
- One tick of one pad carries almost no information about any return; held decisions and chunks do.
- The teacher rated places, so the weights learned the commute it graded and nothing past it; rating lives is weaker.
- Views are not places, and the agent moves the camera.
- Hand-written behaviour buys a number and leaves nothing learned.
- Few positives are memorised by a deep head and carried by a linear read of the state.
- A hold on every row silences any signal that speaks on few rows; hold only what nothing is teaching.
- Runs do not repeat per seed here; batches of 8 have misled many times. Read an arm only after its `meta.json`.
- When a learned part cannot act on a correct signal, that is the finding. The next step changes that part by
  learning from the agent's own play; never a rule that decides a pad (11-13, D072).
- A forecast is conditional on the play that made its data: check what the agent does where the forecast is high
  before acting on it (11-13: 'sure of the star' meant standing and pounding).
- Run a new read through `plan` on recorded moments before any run: its spread against everything else search knows,
  and its rounding noise (11-13).
- The decisive moment of a success can be minutes before its reward; find it from the agent's own forecast, not from
  the clock.
