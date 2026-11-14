# State (2026-11-14, 15:00): 1 star of 120. With movement in its own play at the post a released body takes the star (5 of 8 against 1 of 14); the network has not learned that walk. Read this, then AGENTS.md

**The last test of 11-14 (R596, R597; the owner said yes to it, then objected to what it is: D074).**

- **A practice try that holds one full stick direction, drawn at random, for its 3 s** (`--wander 1`, 8.1 percent of tries,
  about 1,400 units a try; the buttons stay the policy's) against the same run without it, 66.9 and 68.2 body-hours, same
  session: **stars 5 against 1; of released bodies 5 of 8 against 1 of 14 took the star (Fisher p 0.011), 24.6-349 s after
  the release (median 86.6) against 510 s.** In four of the five a held 3-s run carried the body from 1,214-1,650 units to
  129-562 and the star followed 1.4-32 s later. No released body of the control held a full stick for 2.7 s even once.
- **Its price on the way there**: course entries 30.4 against 34.7 per body-hour, post tops 5.32 against 7.88, pound landings
  1.69 against 2.05 per body-hour, releases 8 against 14, coins 33.1 against 39.1 per hour of life.
- **It is the practice routine's draw, not a learned choice, and the network has not learned the walk from it** (R597): refit
  on the memories those runs ended with, the value and world model make an imagined run from the post worth +0.32 to +0.37
  over standing (+0.06 before), but the stick really used on 23 real runs ranks 9th of 16 whether the run went toward the
  star or away. So "wander off, memory carried" was not played.
- **The lost-restart ended five control bodies 19-56 s after they had come within 600 units of the star**, two while the
  agent's own value read 11 and 25.
- **The owner's direction (D074)**: a random action that deep into the game is not intelligence; running, jumping, pounding,
  the camera and walking to what it sees should be skills learned into the network. `--wander` stays a switch (default 0)
  for finding first successes; the work is the learned skill (Next, 1).

**Earlier on 11-14 afternoon (R592-R595, card G1-policy, scripts and outputs in `runs/lab/G1-policy/20261114`). No second
star; the star taken in R596 is the same one as always.**

- **After a release every sense the network acts on points back to the post or is flat** (26 recorded releases, 181,047
  body-ticks, R592). The teacher-taught progress sense reads 9.4-9.6 around the post and falls to 8.0 beside the star; the
  network's own value reads 0.155 at the post and -0.005 beside the star; its star forecast reads 0.001 everywhere. The value
  was the value of the habit (the star came 200-1,122 s after the release in the kept star lives), so it had no slope.
- **The play at the post is the practice routine's.** After a release the stick is still on 0.939 of ticks, A is down on 0.235
  and Z on 0.233; the progress read is above the practice routine's try line 0.606 of the time. Every learned proposer stands
  there: the policy 0.77-0.88, the goal head's own pads 0.88 (its reach from the post to frames near the star 0.0007), search
  0.85-0.91. The only play the agent ever had at the post is still-stick button tries, so nothing learned from that play can
  propose, value or imagine a walk there.
- **The memory's likeness value (R587) was not calibrated and is out of the code**: on a whole run's memory it marked 0.809 of
  all moments above 1 (median 14.2; a star pays 50). That is why the drive distilled from it took bodies off the route (R589).
- **The value head now learns the agent's own outcomes during play** (`--val-steps 2000`, in the memory's learning rounds beside
  `--wm-steps`): it is fitted to the discounted pay that really followed each remembered moment in its own life (stars 50, coins
  0.1, deaths -1) as a two-hot distribution tilted to the 0.9 expectile, on real and imagined states. No bootstrap, so it is
  bounded by the best return really seen (largest read 49.84-49.97 against 49.85 over 40 offline rounds and two live runs).
  On five star lives left out of its memory it reads 17.9 within 300 units of the star, 9.2 at 300-600, 1.8 at 600-1,000, 0.19
  at 1,000-1,500 and 0.01 beyond; in the castle 0.0000. Search already reads this head at the end of every imagined future.
- **In play it keeps the route and has changed no rate yet** (R594, 47.6 against 50.9 body-hours, same session): course entries
  34.85 against 34.76 per body-hour, post tops 6.87 against 6.23, coins 40.99 against 41.14 per hour of life, deaths 27.61
  against 27.50, releases 4 against 4, stars 0 against 0. No released body of either arm came within 1,480 units of the star,
  and the value is 0 beyond 1,500: it had nothing to act on. Seven of the eight released bodies were ended by the lost-restart
  after 91-355 s.
- **My first value learner failed in play** (R593): fitted by bootstrapping, it crept from a median of 0.03 to 45-48 in 16
  rounds and cost the route (course entries 18.8 against 36.4, coins 19.3 against 40.4). Five offline rounds had not shown it.
- **Search no longer leans to standing on the route** (R595: still share policy 0.10, search 0.10 on the castle grounds; 0.155
  and 0.157 on the course), but fitting the policy head to search's implied choices changed nothing on the route in a 25-round
  offline loop and cemented standing after a release (0.76 to 0.97). Written, simulated, stripped, never played.

From the morning (R586-R591, card F1-hands), still standing: the world model refit on the agent's own play quadruples releases
(R588, `net_refit.pt`); it learns during play (`--wm-steps 2000`, R590); without the lost-restart one released body took the
star after 767 s and lost bodies are no longer recycled (R591).

## Which link fails now

- **Movement at the frontier, and no learned way to make it.** The practice routine explores with button schedules and a
  still stick; it stamped standing into the policy, the goal head and the world model's coverage. Given held runs by a
  random draw, released bodies take the star (R596), so the walk was the missing play; but nothing the network learned
  chooses that walk (R597), and a draw is not a skill (D074).
- **The value's reach.** It is right within about 1,000 units of the star and 0 beyond; it grows outward only when a life that
  takes the star gets there faster than the last ones.
- **The lost-restart** reads the teacher's sense and ends released bodies in 91-355 s.
- **The teacher's sense is still the only engine to the post** (R586: without it in search post tops fall 55 percent) and the
  only thing search prefers after a release, where it prefers standing (+0.03 of a +0.03 score gap, R587).
- **The policy still does not learn.** Search's first-pad choices are too noisy per decision to copy (R595); own-outcome credit
  through the linear layer is 25 times weaker than the habit (R587).

## How to run

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (240 pass; one adapter test, closing a game, failed once in a full run and passes alone). After any change to the loss, a
  three-minute learning smoke first; after any change to the loop, a three-minute smoke on the exact command.
- **Launch through `capped`** (the machine rule from 11-14: every heavy job shares one 96 GiB pool, `runs.slice`, so a
  run that outgrows it is killed alone and ssh stays up): `nohup capped --name <label> ~/venvs/gpu/bin/python
  scripts/one.py ... > <log> 2>&1 &`, as one plain command (after `cd x && ... &` the `$!` is a wrapper shell, not
  `capped`). The log's first line names the unit; its last lines give the result and the memory peak. Checked on 11-14
  with two frozen smokes of 8 bodies (`runs/lab/F1-hands/20261114/capped_smoke_a`, `_b`): 4.7 GB peak each.
- **Memory and disk first.** `free -g`, `systemctl --user show runs.slice -p MemoryCurrent` and `df -h /` before every
  launch; the run's own `--mem-floor` guard reads the whole box, not the pool. A frozen arm of 32 bodies takes 6 GB of
  memory and writes 4-7 GB; with the memory and learning at play (`--way 1 --wm-steps --val-steps`) a process peaked at
  9-15 GB of memory on 11-14 afternoon (set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). 170 GB free on 11-14 at
  13:40.
- **Start fleets one after the other** (wait for "Loading weights"). The PID to wait on is the run's own:
  `systemctl --user show -p MainPID --value <unit>`. Stop a run with `touch <run>/STOP`. Killing `capped` or
  `systemctl --user stop <unit>` is the hard stop: every process gets the signal at once, the games die under the
  loop, and the run exits with an error after writing a `meta.json` of what it had (smoke_b: gone in 1 s; not tried
  on a learning run). So a `meta.json` alone does not show a full arm: check its `body_hours`. Never kill by pattern
  (on 11-14 a `pkill -f` matched its own shell).
- Lock-step, 32 bodies: a 4090 plays about 58 body-hours per hour, a process on half of the PRO 5000 about 33.
- **The frozen read of record from 11-14 on**: `scripts/one.py --run <dir> --ckpt runs/lab/F1-hands/20261114/net_refit.pt
  --frozen 1 --envs 32 --minutes 55 --archive 1 --dump -1 --plan-share 1.0 --judge-every 0 --kappa 0.25 --device cuda:0
  --gpus 0 --seed <s>`. Read with `runs/lab/F1-hands/20261114/wm/read_wm.py` (copy, set the arms) once every
  `meta.json` exists.
- The memory: add `--way 1 --way-from runs/lab/E1-memory/20261113/way.npz`; the world model learning from it during
  play: add `--wm-steps 2000`; the value learning from it: add `--val-steps 2000` (each round swaps what it fitted into
  search and saves it to `<run>/world_model.pt`; a round of both takes about a minute beside play). With learning at play a
  4090 plays 36-43 body-hours per hour with 32 bodies and half of the PRO 5000 12-14: two processes per arm give about 50
  body-hours and 4-6 releases in 55 minutes.
- The wander try: add `--wander 1` (default 0). With a learning round every 300 s (`--way-every 300`) a 4090 plays about
  49 body-hours per hour and half of the PRO 5000 about 23: 67 body-hours and 8-14 releases an arm in 55 minutes.
- Before a new learner runs at play: run its rounds offline for more rounds than the run will make, on a memory a run ended
  with (`runs/lab/G1-policy/20261114/stability.py`), and watch its largest read against the largest return really seen.
- A learning run: as on 11-11 (`--mem 1 --ev-pay 0 --judge-every 0 --hold 1`, replay from
  `runs/lab/C7-hold/20261111-181147/learn`).
- Surgery: `scripts/one_surgery.py <run> --device cuda:2 --out <file>.json`; tonight's targeted reads are in
  `runs/lab/F1-hands/20261114` (terms.py: search's score by term; still_parts.py: which part of the policy;
  dyn_refit*.py: the world model against "nothing changes"; heads_check.py: heads on imagined against real states).

## Next, in order

1. **A learned skill for 'go and take the thing that pays'** (the owner's direction, D074), inside the one network, from the
   agent's own outcomes. Two parts the record already holds in pieces: (a) what pays: the patch that vanished from the screen
   when the agent's own counter rose (R477-R478 found the star that way from one own star, on the full DINOv3 patch; the
   64-number tokens do not tell a star from a coin; stripped with the hand-written reflex on 11-11); (b) how to get it,
   learned and not written: every coin the agent picks up (about 2,500 per arm-hour) is an example of approaching a thing in
   view that then paid, and the star behind the gate is one more such thing. First an offline gate on recorded play with
   full tokens (a frozen hour with `--dump 3`, about 10 GB a process): from the seconds before its own pickups, can a head
   on the frame say where the paying thing is on the screen, and do the agent's own pads there depend on it; then whether
   that carries to the recorded walks to the star. My odds that the gate passes: 60 percent; that a skill learned from coins
   takes the star after a release as often as the draw does (5 of 8): 35 percent, over two or three sessions.
2. **The lost-restart** should read the agent's own value before it ends a life: it ended five bodies beside the star (R596).
   The value is now large there (11-14 on unseen bodies, R597).
3. **More star lives with a direct approach** make the value and the world model reach the post (R597: the size came in one
   hour, the direction did not). `--wander 1` finds them at 7.5 stars per 100 body-hours; collect them with `--dump 3` so
   the same runs feed step 1.
4. **The policy**: revisit fitting it to search only with targets averaged over many searches of the same moment or whole
   chosen futures, and after the score stops preferring standing after a release (R595).
5. From 11-13, unchanged: credit where the forecast jumps (R585); what the life has done so far; a slope for a new goal;
   `--kappa 0.25` as the default after a real-time read.

## The recipe as built (11-11, unchanged; details in R561-R581)

One network (`couch/agent/one.py`), one loop (`scripts/one.py`), read under a goal sentence: it predicts what its
presses do (two latent models); values in the game's own terms (`out`, `win`); search over 64 imagined 3-s futures
(a sharper pick, `--kappa 0.25`, is worth more of everything search values: R574, R576, R579); the policy learns a
choice only when the real outcome confirms it (`confirm`, through its linear layer); goals are sentences; the teacher
once per new thing on a hard token budget; what was learned before is held (`--hold`). Since 11-13: the memory; since
11-14: the world model refit on the agent's own play, and the world model and the value head learning from the memory during
play.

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
- Measure the world model against "nothing changes" on the play it serves before trusting search (11-14: it captured a
  third of the change and was worse than no model after a release; refit, releases rose 4.4 times).
- A sense that is right on average is not a controller: the memory's value orders distance to the star at 0.85 and,
  acting, took bodies off the route (11-14).
- A term that dominates search must have been fitted where search will use it (11-14: a drive fitted on the course took
  every body off the route in the castle).
- A value that bootstraps on its own reads can creep for an hour before it shows; fit it to returns really seen, or run it
  offline for more rounds than the run will make (11-14: median 0.03 to 45 in 16 rounds, the route lost).
- What the agent has never done at a place, nothing learned from its play can propose, value or imagine there (11-14: the
  policy, the goal head, search and the world model all stand at the post, where its only play was still-stick tries).
- Read a value on ordinary play before using it: the share of ordinary moments it marks is the first number (11-14: the
  memory's likeness value marked 81 percent).
