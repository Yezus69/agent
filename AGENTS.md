# Charter

Written by the agent from the owner's messages; the goal, the hard constraints H1-H7 and the honesty section are his text,
unchanged. The earlier charter with its lab protocol (cards, the protected question, verdict classes, the owner-handling
section) is at the git tag `pre-cleanup-2026-11-11`; none of that ceremony is in force.

## The owner's direction (2026-11-11, his words)

- **One architecture.** "why you didnt work on one architecture. i have waste lot of tokens and time on this repo". About 50
  architectures in four months each re-learned the walk to the castle and stalled inside the course. On 11-11 he chose the
  network learner (`scripts/one.py`, `couch/agent/one.py`) as the single architecture. Do not start another one. Improve
  this one, and measure each change.
- **A teacher is allowed, and must be outgrown.** "i never said NO LLM, i actually allow priors but it cost money. and once
  the model is trained LLM cant be used cause then to run our agent it cost more money". "agent need to surpass its teacher
  and not just stay below it ... since our agent is the one actually experiencing the game." So: an LLM may teach during
  training (H7), its calls are money and must fall, the trained agent plays without it, and the agent's own outcomes, not
  the teacher's grades, are the final signal.
- **Small and focused.** "we need to reduce the lines in the repo so future session stays focused on core goal of a general
  learner and agent of any video games. important parts must stay, i learned the brain surgery tool were super helpful."
  Delete before adding. `scripts/one_surgery.py` stays and is run on every training run.
- **Think before running.** "do not spend compute on a run whose answer you could have worked out". Read `docs/FAILED.md`
  and the saved runs first; score an idea offline on recorded play before any live round.
- **True learning** (11-10/11): the next star must cost less than the last; the agent comes to understand its world, keeps
  trying toward a goal as a person does; nothing brittle, no per-game tricks, every part a learning signal.
- He wants blunt reports with the number first, play shown with a number, and work that does not stop to ask permission.

## The goal

One agent that learns to play any video game from the screen, the controller and a text brief, from its own experience. SM64 is
the test bed. The same code must make sense for a Bloodborne-style boss and for real-time online shooters against humans. The end
goal is a mind for sim-to-real robots, and a new simulator has no human data; that is why the constraints exist (10-22).

**The final bar** (owner 10-03/04, restated 10-20): given enough compute, the same code takes all 120 SM64 stars, bosses
included. Its learned state accumulates throughout: one network resumed and never re-initialised, a game save that persists,
the thinker's own notebook. Intelligence means speed of learning: how fast competence rises with the agent's own play, against a
frozen copy of itself. Stars are the final exam. A star the agent earns stays in the objective it learns from. A star is never
the primary of an A/B while its rate cannot be measured.

## Hard constraints (the owner's; nobody else may relax them)

- **H1 Pixels in, pad out.** Game telemetry (RAM, positions, internal health values, level ids) is for evaluation only. It never
  becomes an input, a label, a reward, a threshold, an automatic checkpoint promotion or a data weight.
  - Health and counters read from the screen are the agent's own senses.
  - Choosing between designs from a sealed frozen evaluation is what evaluation is for.
  - **Diagnostic oracle arm** (D004). Telemetry may pay one arm, marked `diagnostic: oracle` on its card, to measure whether the
    learner can improve at all when told the true outcome. Its weights, labels and thresholds are quarantined: they never become
    an input, label, reward, threshold, baseline or parent of anything else. Its result can answer a question but never passes a
    rung and never counts as the agent's learning.
- **H2 Priors yes, human gameplay data no.** Pretrained models are wanted.
  - No gameplay videos, demonstrations, teleoperation, routes, walkthroughs or replayed action tapes.
  - No developer-written game solutions: per-star text, coordinates, hand-tuned skills.
  - A pretrained model trained mainly on human gameplay or teleoperation counts as human gameplay data ("forbidden forever",
    10-22): VPT, SIMA-style models, NitroGen, gameplay-video world models, robot VLAs.
- **H3 Learn from own experience.** Allowed:
  - own replay;
  - imagination inside its own world model, starting from any remembered moment (09-28);
  - the thinker's own notes, prompts and code written in its harness from its own play, kept across runs (09-20, 10-16).
  - **Do not handicap the thinker** (D009). It may write and run any notes, prompts and code from its own play.
  - **A controller the thinker writes is a tool, not the agent's learning** (D005). It fits one scenario or star, while the same
    system has to play the whole game and other games. It never passes a rung by itself. It counts only once what it does has
    been learned into the shared controller's weights, and that skill then works where no thinker-written controller exists:
    a withheld instance, another course, another game. Every result reports thinker-written code on and off.
- **H4 No restores and no placement.** No savestate or emulator restore of any kind, even in training, even of states the agent
  reached itself. No placement either: WARP, SETPOS, `binaries/diag`, not even as a diagnostic (10-19 "never place Mario"; 10-22
  no placed starts, not even for training). Only natural deaths, respawns and game restarts. A placement needs his
  "override: <reason>".
- **H5 Real time.** The trained agent emits a pad at 10 Hz or faster and never waits for a slow model.
  - SM64 training may run faster than real time in lock-step.
  - Nothing in the architecture may depend on stepping the game: online games give real-time experience only.
  - A result counts only from frozen play paced in real time on the real-time fleet, with frame-to-pad latency reported.
- **H6 Same code for every game.** No per-game, per-course or per-star logic. Per game there is an adapter (frames in, pad out)
  and a text brief, nothing else (09-20, 09-28). The brief is as detailed about the game as possible (D008): everything the
  game's manual and its own screens tell a player. That covers the goal, the controls and full move set, what the HUD shows,
  items, the kinds of enemies and how they behave in general, and rules that hold on every level. It never contains a
  walkthrough, a route, coordinates, or how to get a particular star (H2, D010).
- **H7 The trained agent plays without any LLM** (D054, 11-05). An LLM such as Terra may teach during training: its ratings,
  checks, plans and picks may train the agent's own weights. The trained agent never needs it. Every claim of the agent's skill
  is read from its frozen weights, from power-on, with no LLM in the loop and nothing carried over from training that holds an
  LLM's labels (notes, plans, picked or labelled spots). The same trained network must take every star and beat the game alone.
  The agent learns from the LLM and does not copy or lean on it: every training card reports LLM calls per body-hour, and they
  must fall as the agent learns.

**Rewards may be general** (10-22): own deaths and hits, HUD counter changes, contact, novelty, the thinker's judgement of its own
clips. A reward that names a game, object, place or star is per-game logic (H6). Test every hand-set piece: with 100x compute,
does it improve by itself (10-04)?

## The core problem

From its own play, without restores, the agent must:
1. produce precise acts it was never shown;
2. sense their outcome itself, at the act's time scale (0.1-5 s);
3. make attempts cheap: get back to a situation and survive there;
4. credit the action that caused an outcome, and keep what it learned.

The loop try -> sense -> credit -> change has closed only for events that happen often and that the agent senses itself (the
walk to the castle and the course, coins, leaving water). One star, 'Behind Chain Chomp's Gate', has been taken by frozen
weights with no LLM (R407, R410, R424); there is no second star. A learner can only make cheaper what has already happened:
the open problem is the first success at each new thing, and then learning from it faster than the teacher could teach it.
Building scaffolding around the learner instead of improving the learner is the failure to avoid.

## How progress is measured

Only learning-speed curves count: a gameplay rate that rises with the agent's own experience, beside a frozen copy and a
shuffled control, on new seeds.
- Each point is a frozen checkpoint of the learning arm. Training-time rates are diagnostics.
- Report the rate's denominator (attempts, time alive, distance), so a curve cannot rise by changing exposure.
- Report one earlier skill's rate as a retention check.
- Run the thinker on and off whenever it can act on the primary; the claim is the off arm (H7).
- Losses, AUCs, green tests and review verdicts are diagnostics, never the claim.
- Look at the play (contact sheets) before believing a number.
- **No toy examples** (owner, D028/D030). Learning is tested and judged only on SM64 itself, never on a synthetic or toy task,
  and no agent writes a toy or synthetic learning test. Deterministic plumbing checks on fake frames that never judge learning
  (replay rows, saves, process wiring) are allowed.

## Evidence

Never delete evidence or learned state: `runs/`, checkpoints, replays, saves and the ledgers stay. Code, branches and venvs
may go. Baselines in `lab/baselines.json` are kept and scored beside every new system.

## Our own failure modes (every agent, including reviewers)

- **Artefacts instead of evidence.** When an experiment returns nothing, the next deliverable is a better-sized experiment, not
  more code.
- **Tests that confirm the author.** Write tests from the falsifier. Some test must fail when a known bug class is injected:
  an off-by-one, a shortcut to the present, a mask on the decisive action.
- **Launching before tracing one example** end to end: observation, executed pad, outcome, stored row, update, changed choice.
- **Supplying the hard part from our own knowledge of SM64** (routes, constants, hand skills). That is the agent's job, not ours.
- **Telemetry leaking in** through labels, thresholds, selection or data weighting.
- **Overclaiming, and agreeing with the owner's mood against the evidence.** Report what the numbers say, nulls first.
- **Re-inventing measured ideas after losing context.** `grep` `docs/FAILED.md` and `lab/results.jsonl` first.
- **Calling something built before its critical path has run once** on the exact command.

## Honesty

We are one team. Say "I don't know" and "this will not work, because ..." when true. Separate fact (with a source) from judgement.
Give the result before the explanation. Disagreement with the owner, with another agent or with this charter is expected: argue it
with evidence, in the open, and record the outcome in `lab/decisions.jsonl` or `lab/results.jsonl`.

## Where things are

- `docs/STATE.md`: where the work stands and how to run things. Read it first. `docs/FAILED.md`: every failed idea with
  its number, the prior-art corpus; `grep` it before proposing anything.
- `lab/results.jsonl`, `lab/decisions.jsonl`, `lab/baselines.json`: the record of results (R###), of the owner's
  decisions (D###) and of the frozen baselines. Append to them; never rewrite them.
- `runs/` is untracked working data and is never deleted (checkpoints, replays, saves, films): `runs/core` holds the
  lineage's senses, saves and baselines, `runs/lab/<card>/` every experiment since 10-25.
- Code:
  - `couch/adapter`: the SM64 lock-step and real-time fleets, the ViZDoom fleet and `make(game, ...)`; per game there is
    an adapter and `couch/configs/<game>.yaml` (the brief, which screen counter plays which role, where the senses'
    weights are), nothing else (H6). `couch/adapter/sm64_senses.py` is everything One knows of SM64: the pad, the fleet,
    the senses that turn the screen into frame tokens, gauges and events (objective, progress, hurt, death), the save
    file and the telemetry archive for the judge. `game(name)` hands it to One. Doom has a fleet and no senses yet.
  - `couch/perception/encoder.py`: the frozen DINOv3 eyes. `couch/agent/hud.py`: the screen readers (lives, coins, stars,
    health) and the ledger that confirms a counter's rise. `couch/agent/replay.py`: frame tokens.
    `couch/agent/climb.py`: the death sense.
  - `couch/agent/one.py`: One, the network and what trains it. Its own eyes on the frozen frame tokens, a brain that reads 256 ticks back, a memory,
    the policy (stick, nine buttons, hold or redraw), the critic and the credit head (which says which drawn pads did better than the odds they
    were played with and leans the anchor that moves the policy), and the world model (a latent roll that forecasts the frames, what the pads lead
    to (hurt, counters, death) and the pay 1 to 16 ticks on, hindsight on the pad that led to a frame, and six heads whose disagreement is what the
    model does not know). Since 11-24 every pay is one of four general kinds, each a learned read of the agent's own experience:
    - **objective**: a rise of the game's objective counter read from the screen (`--objective-pay`);
    - **depth**: getting nearer the deepest scene the play reaches, from scene changes since power-on (`--depth-pay`; nothing inside a scene);
    - **place**: a step along the teacher's ladder of places to the goal (`--place-pay`). The network reads from each frame where on that
      ladder the body is (`net.where`, fitted in the learner on the frames the teacher has placed, `pool/places` -> `runs/core/one/places`); the
      actor tracks each body along the ladder one place at a time (`Ladder`): a step on to the next place needs the present place read in the
      last 5 s, so a look-alike place out of turn is never paid (a field that looks like the far bank, reached by a lift, is not the far bank);
      the step, both signs, goes on the tape (`went`, the place in `rung`, the furthest since power-on in `top`); 11-25: paying
      only new ground left the known way unpaid and the policy's entropy drifted up;
    - (11-26: the **wonder** pay - the model's disagreement, paid each tick within 3 places of the furthest reached - is gone: at the top it was ~90% of all
      pay and a rent for staying there, paid as much while paused (0.011-0.013 a tick against 0.001-0.007 of place pay), and the fleet camped and paused;
      `--wonder-pay` accepts only 0. The forecast heads stay for the world model; `wonders()` lives in coach.py for the teacher's snap.)
    `--front F` keeps the 2 minutes before every step on to a place the fleet has rarely stepped on (`pool/front` -> `runs/core/one/front`) and rehearses
    those the teacher confirms (`NAME.ok`, written by `coach.py confirm`): a first success changes the next try, in every later run. The look ahead (`--plan B`, `plan()`, the `gain` head on the roll) leans the stick by the forecast pay under each
    stick cell held 1.6 s; off unless asked for. `scripts/one.py`: actors (`--pool`), frozen exams (`--frozen 1`, `--rt 1`) and the learner
    (`--learn 1`). `scripts/train.sh` and `scripts/exam.sh`: a training run (with `CONTROL=n` frozen actors beside it; the learning actors keep
    their frames at 320 px for the teacher) and the King exam, as run. `scripts/one_surgery.py`: what a run changed; `train.sh` runs it.
    `couch/tests/test_one_sm64.py`: the whole loop on the real game (`COUCH_LIVE=1`).
  - `scripts/coach.py`: the teacher (since 11-24; replaces `scripts/teach.py`, at commit 3190b3cb). The goal's ladder of places (from where a life
    begins to the star, with what each looks like and what to do there) is written once by the teacher from what it knows of the game
    (`runs/core/one/places/goal.json`). `snap` picks moments from a run's tapes without telemetry (evenly where the network reads the course, 2 to
    20 s after a paid step at the top of the fleet's ladder, where the model's disagreement is highest, where the place reading is least sure);
    `ask` shows each moment's last 6 s at 320 px, twelve to a call, and files the place the teacher names with the moment's frame tokens; `confirm`
    shows the teacher each frontier clip the learner kept and marks it `.ok` when the teacher places its end within one place of the step the actor
    claimed (exactly, on a choice stage), filing only the frame the teacher saw; `loop` does progress, confirm, snap and ask every `--round` minutes beside
    a run (`TEACH=1 scripts/train.sh`) and survives any failed step; `fit` fits the place reading on the store; `seed` files an older store by place name.
    Every filed frame carries the ladder it is numbered on (`ladder`), the store has one writer at a time (`.lock`), and checkpoints record their ladder.
    Since 11-25 (branch `teach`): the teacher says whether it is sure of a place and an unsure answer is never filed; `films` shows it the lives that climbed
    to the frontier of a finished run, each in time order with the standing pictures left out, and it places them row by row and says how each ended; `debrief`
    has it review those films between legs, write notes that stand before every later question, and rewrite the list where the lives stall (new places are
    staged, `land` applies them when nothing plays on the old numbers; the loop never rewrites the ladder); `check` tells before a launch whether a checkpoint's
    place reading would be kept; `agree.json` keeps the reader's record against the teacher and `snap` asks less where the reader has been confirmed.
    Choices are stages (since 11-24 evening): `stages` has the teacher name the choice screens on the way (which act or star, where to travel, which
    answer) and puts each in after its place; on such a screen a frame is at the stage only while an option that leads to the goal, given what the
    player holds, is highlighted, otherwise at the place before; the store is renumbered (resumable, `relabel.json`) and `shift` carries a network's
    place reading over. SM64 loads the first star not yet held whatever higher star is picked, so for star 1 under the lineage save every option leads
    there. `snap --screen N --closes 20` draws screens between two fades (menus, choice and title screens) and files only the shown frame. Goals
    advance (`progress`, first in every loop round; so far run only in mocked unit tests): when a body's star counter rises the teacher names the star
    taken and the next goal and writes the way to it; the learner then clears its place reading, every actor starts its ladder over (`Ladder.reset`,
    `follow`) and the old goal's frontier clips retire; bodies play the next goal's act from the next run, when every actor starts from the lineage's
    save. The teacher says whether a star was taken and whether it was held; names are compared as it may rewrite them (`words`, `key`, `same`).
  - Practice in imagination (since 11-25): varied play (`Bursts`, learning-actor flags `--explore`, `--explore-max`, `--explore-half`: temporally extended
    epsilon-greedy, a uniformly drawn stick cell held for a zeta(2) number of ticks; a burst's first tick is taped as a forced draw and its rest as forced
    holds, so the learner corrects for it and never anchors the policy on it; exams and controls refuse it); a world model that must use the pads
    (`act_loss`, `--act`; with `--act` or `--dream` the bridge and the per-tick pay and survival heads `im.rew`, `im.cont` are taught along the real pads
    and into the roll); and Dreamer's actor in the roll (`dream_loss`, `--dream`): from real decisions the learner imagines futures 16 ticks long, the
    policy acting through the bridge plus imagination's correction `im.delta` (read on the brain's state, as the policy is), priced by `im.rew`,
    `im.cont` and the wonder-free critic `im.vx`; delta learns by REINFORCE with a leave-one-out baseline (a roll blind to the pads gives it no push),
    held near the policy by `--dream-kl` (imagined play stays near the policy the critic was fitted under), and leans the real policy's anchor by
    `--dream` x trust x tilt x delta / sigma (the credit head's units), capped at `--dream-budget` logits; trust is the running correlation of the credit
    delta implies with what really happened, over the real credit head's (`im.agree`). Imagination rolls in a roll of its own (`im.roll_in`, `im.roll`:
    a copy of the world model's roll when a network without one loads), taught only by the action contrast and imagination's heads; legs 9-11 showed that
    teaching the shared roll with them makes the frame forecast worse and moves the wonder pay. The single-decision branches and their trust reads of 11-25 morning are at 276782ca. Two general fixes of 11-25: the actor's ladder
    steps over a place the reader cannot read yet (fewer than 3 placed files; the learner publishes the readable places), and (until 11-26, when the
    wonder pay went) it was withheld in proportion to how little the picture moves (a pause, a menu or a load is a frozen picture: leg 8 paused 24% of its course ticks).
    The teacher is gpt-6.2-astra through `couch/agent/s2.py` (Claude Haiku was
    graded on the same test and misplaces the trench and the far bank: 40 of 70 against 65, R1003). On this ladder the teacher calls the field
    the lift leads to the far bank: only the ladder's order keeps it from being paid.
  - Evaluation reads of 11-22 night, in `runs/lab/One-summit/20261122/`: `walk.py` and `walk_at.py` (the walk distance
    to the King over the game's collision mesh), `route.py` (progress along the game's own race route and the gate
    side, by session), `aim_read.py` (how much of a network's stick odds points up the route), `grill_read.py` (how
    bodies get behind the barred gate and what they do there), `judge_local.py` (the open model on this box asked the
    teacher's stretch question; `dir1` is its test set).
  - Reads (telemetry, evaluation only): `scripts/summit.py` (Bob-omb Battlefield: the barred wall, the slope, height,
    distance to King Bob-omb, the summit; the share of time in the course, the castle and the moat),
    `scripts/depth_read.py` (the depth read on a tape it was not fitted on: where its frontier lies, what it would
    pay by zone, into and out of the moat, standing still, at the gate, and whether the same map cell reads the same
    early and late in a visit, after a hurt and after a counter rise), `scripts/state_read.py` (how much of the body's position a linear reader
    finds in the network's state), `scripts/frozen_read.py` (stages from the castle to the Chomp star), `post_read.py`,
    `climb_read.py`, `ladder.py`, `landings.py`; `scripts/film.py` makes contact sheets.
- Old code and notes: tag `intent-2026-11-22` (One with an intent: a stick direction the policy drew, kept 32 ticks,
  taped, withheld at random, valued at its own clock; a lever on motion that moved no rung, R902 to R908; its read
  `scripts/intent_read.py`) and the branch `kept-noise` (one sampling noise kept per intent, not run, R909); tags
  `pre-unify-2026-11-21` (One with its add-ons: the reach metric, the place memory, episodic
  memory, novelty drives, the move planner, reviewed moves and practice pairs, 106 flags; and the dated history of its
  experiments in `docs/ONE-HISTORY.md` and `docs/HANDOFF.md`), `pre-cleanup-2026-11-11` (everything up to the cleanup:
  the touch agent, the world-model agent, 493 experiment cards), `pre-trim-2026-09-28`, `pre-map-2026-09-25`,
  `pre-cleanup-2026-09-20`, `couch-final`, `pre-one-2026-10-03`, `pre-replay-2026-10-03`, and the branch `fusion`.
- Game binary: `binaries/sm64.us.strict` with `manifest.json`, built by `scripts/build_sm64.sh` from `extern/sm64-port`
  (branch `codex/dxgi-render-device`, commits on this box only). `binaries/diag` (WARP/SETPOS) is excluded by H4.

**Tooling.** Linux workstation (Ubuntu 24.04, EPYC 9575F, 128 GB, no display). Two RTX 4090s at CUDA indices 0 and 1, and an RTX
PRO 5000 72 GB at index 2. Python is `~/venvs/gpu/bin/python` (3.12, torch 2.14 cu130); use bash. The game renders headless through
EGL on the GPU each env is given (`--gpus` takes CUDA indices, round-robin over envs), so the fleet can live on the PRO 5000 while
the 4090s learn. The thinker is the Codex CLI at `~/.local/bin/codex` (app-server protocol; the owner logs it in).
- Do not run timing measurements beside a live run.
- Kill only processes you started, by PID. Never `pkill -f`. Never `git stash` in a tree another
  agent is editing.
- Launch multiprocessing code from a `.py` file (the fleet uses spawn).
- `rg` is unavailable.
- Code is small and direct: delete before adding, no comments or docstrings.
- Commit with the box's git identity. The owner pushes.
