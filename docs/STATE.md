# State (2026-11-14 morning): 1 star of 120. The world model now fits the agent's own play: releases 4.4 times as often. Read this, then AGENTS.md

**New on 11-14 (R586-R591, card F1-hands, scripts in `runs/lab/F1-hands/20261114`).**

- **The world model the network was trained with did not fit the play it serves.** Over 3 s it captured about a third of
  the change the agent's own trunk makes (course: cosine 0.819/0.846 against 0.730 for "nothing changes"), and after a
  release it was worse than no model (0.841/0.862 against 0.877). Its errors inflated the teacher's progress sense in
  imagination by +0.14 on average (R587).
- **Refit offline on the agent's own frozen play** (338,000 samples, only the two dynamics trained, no teacher), it captures
  57 percent (course 0.882, castle 0.900, after releases 0.913, on play it never saw). **In play, same session, 83-85
  body-hours per arm (R588): post-top episodes 7.03 against 2.88 per body-hour, pound landings 129 against 55, releases
  13 against 3 (15.7 against 3.6 per 100 body-hours), course entries 36.0 against 25.4, coins 39.5 against 29.3 per hour
  of life; deaths 28.6 against 20.7; stars 0 against 1.** Both processes of each arm agree. The network:
  `runs/lab/F1-hands/20261114/net_refit.pt`.
- **The world model learning during play** (`--wm-steps 2000`, fed by the memory's remembered states and pads): every
  120 s both dynamics are fitted again and swapped into search. Against the same network with a fixed world model, 55.8
  and 72.8 body-hours (R590): post tops 6.36 against 3.50 per body-hour (last third 9.30 against 3.91), pound landings
  1.51 against 0.96 per body-hour, course entries 33.8 against 24.7, coins 40.8 against 30.2; releases 3 against 5 (few,
  noisy). The world models it ended with score 85-90 percent of the offline refit's gain on play they never saw. The
  first fit, at minute 2 on the kept star lives alone, already moved play. This is the first part of the network that
  learns at play from the agent's own experience and changes the next minutes of play.
- **After the release nothing changed:** released bodies stand 77-97 percent of the time, and the lost-restart (which reads
  the teacher's progress sense, low in the freed world) ended 19 of 20 releases in the refit network's default arms. Without
  it (R591) one of 4 released bodies took the star after 767 s, but lost bodies are not recycled: course entries 26.3
  against 36.1 per body-hour, releases 4 against 7. Pooled, the refit network freed the Chomp 20 times in 168 body-hours,
  the old one 8 times in 157.

## Why the agent stands in new places (surgery, R587)

- After a release the **deep policy head alone proposes standing 88 percent of the time**; the fast linear layer, the only
  part that learns from outcomes, has a logit spread of 0.15 against the deep head's 3.7-3.9. The policy cannot learn new
  behaviour at a useful rate: what learns is 25 times weaker than the held habit.
- Search puts 89 percent of its pick on standing there, and **the whole score gap is the teacher-taught progress sense**
  (+0.033 to +0.048 of +0.036 to +0.048); coins, value, death, pain and pessimism are within 0.004.
- **The teacher's sense is also the only engine to the post**: without it in search, post tops fall 55 percent and lives
  with a landed pound from 12 to 3 (R586). There is no own-outcome drive yet that can replace it.

## The agent's own progress sense (the memory, `Way`; `--way 1`)

- Every third tick of every body: trunk state, pads, coins, deaths; lives with a star kept for good; `way.npz` saved at
  the end and resumed with `--way-from` (comma-separated). Every `--way-every` (120) s every remembered moment is valued
  by the best remembered way on to the agent's own outcomes (star 50, coin 0.1, death -1): its own life's next 3 s, or a
  jump to the most alike moment of another life at the 10-s likeness bar, priced at the time the agent's own state takes to
  change that much. 625,000 moments refit in 9 s on a 4090.
- **Right on real states, no teacher**: median value 41, 38, 31, 17, 13, 8.7 from within 300 units of the star to beyond
  3,000; distilled into a smooth head it orders left-out star lives by closeness to the star at Spearman 0.85 after the
  release (R587).
- **It cannot act**: followed step by step it never reaches the star even inside the memory (0 of 15); its likeness links
  join moments that are not on one route. Acting through search (remembered continuations, R586) cost 89 percent of the
  post tops; the distilled value at full weight with held runs (R589) took every body off the route in the castle. Both
  are stripped (code at commit b857430c).
- What it feeds: the world model's learning during play (the remembered states and pads).

## Which link fails now

- **After the release**: standing (the deep policy's habit, and the teacher's sense in search) and the lost-restart.
  With 15.7 releases per 100 body-hours this is now the binding link and it can be measured in one hour.
- **The policy does not learn**: credit moves a layer 25 times weaker than the held habit.
- **No own-outcome drive that search can use without losing the route**: the memory's value is right where it has data
  and points nowhere where it has none.

## How to run

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (240 pass). After any change to the loss, a
  three-minute learning smoke first; after any change to the loop, a three-minute smoke on the exact command.
- **Memory and disk first.** `free -g` and `df -h /` before every launch. A frozen arm of 32 bodies takes 6 GB of memory
  and writes 4-7 GB; with `--way 1` it holds up to 20 GB on its card (the memory's snapshot and the allocator's cache;
  set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). 241 GB free on 11-14 after clearing the bulk of eight old touch
  batches (`runs/CLEANUP_LOG.md`).
- **Start fleets one after the other** (wait for "Loading weights"). The PID to wait on is the python process
  (`pgrep -f "run <dir> " | tail -1`), not the launcher. Never kill by pattern (on 11-14 a `pkill -f` matched its own
  shell); stop a run with `touch <run>/STOP`.
- Lock-step, 32 bodies: a 4090 plays about 58 body-hours per hour, a process on half of the PRO 5000 about 33.
- **The frozen read of record from 11-14 on**: `scripts/one.py --run <dir> --ckpt runs/lab/F1-hands/20261114/net_refit.pt
  --frozen 1 --envs 32 --minutes 55 --archive 1 --dump -1 --plan-share 1.0 --judge-every 0 --kappa 0.25 --device cuda:0
  --gpus 0 --seed <s>`. Read with `runs/lab/F1-hands/20261114/wm/read_wm.py` (copy, set the arms) once every
  `meta.json` exists.
- The memory: add `--way 1 --way-from runs/lab/E1-memory/20261113/way.npz`; the world model learning from it during
  play: add `--wm-steps 2000` (each refit swaps both dynamics into search and saves them to `<run>/world_model.pt`).
- A learning run: as on 11-11 (`--mem 1 --ev-pay 0 --judge-every 0 --hold 1`, replay from
  `runs/lab/C7-hold/20261111-181147/learn`).
- Surgery: `scripts/one_surgery.py <run> --device cuda:2 --out <file>.json`; tonight's targeted reads are in
  `runs/lab/F1-hands/20261114` (terms.py: search's score by term; still_parts.py: which part of the policy;
  dyn_refit*.py: the world model against "nothing changes"; heads_check.py: heads on imagined against real states).

## Next, in order

1. **Make the world model's learning on the play it serves the default** in every frozen read and learning run
   (`--wm-steps`), and find why the learner's own world model fits its training windows (34-45 percent of the change)
   but not the 3 s search reads on the play search acts in (57 percent after a focused refit): train the dynamics on the
   endpoint search reads, on recent play, with their own step. Odds that the learner, so changed, keeps R588's gain
   through a learning run: 60 percent.
2. **After the release, with releases now 15.7 per 100 body-hours**: an own-outcome drive fitted on the run's own memory
   (castle and course, coins and deaths as well as the star) and weighted by how much the memory holds near the state,
   checked offline first on castle moments (does it keep the route: the best candidate's course entry rate) and against the
   teacher's sense at releases, before any live arm. Odds that a released body reaches the star sooner than the
   control's within two one-hour tests: 35 percent.
3. **The lost-restart ends 19 of 20 releases** because it reads the teacher's sense; without it (R591) one released body
   took the star, but lost bodies elsewhere are no longer recycled (course entries -27 percent). It is hand-written and
   should go when something the agent learned decides when a life is lost (the own-outcome drive of step 2 is the
   candidate: low remembered value and no rise, not the teacher's sense).
4. **The policy must be able to learn**: what learns is 25 times weaker than the held habit. With an accurate world model,
   re-measure offline whether search's picks still lean to standing (R432/R450 collapsed copying them) before any
   distillation of search into the deep head.
5. From 11-13, unchanged: credit where the forecast jumps (R585); what the life has done so far (the `mem` state is not
   trained to carry it); a slope for a new goal; `--kappa 0.25` as the default after a real-time read.

## The recipe as built (11-11, unchanged; details in R561-R581)

One network (`couch/agent/one.py`), one loop (`scripts/one.py`), read under a goal sentence: it predicts what its
presses do (two latent models); values in the game's own terms (`out`, `win`); search over 64 imagined 3-s futures
(a sharper pick, `--kappa 0.25`, is worth more of everything search values: R574, R576, R579); the policy learns a
choice only when the real outcome confirms it (`confirm`, through its linear layer); goals are sentences; the teacher
once per new thing on a hard token budget; what was learned before is held (`--hold`). Since 11-13: the memory; since
11-14: its own-outcome value and the world model refit on the agent's own play (and learning from it during play).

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
