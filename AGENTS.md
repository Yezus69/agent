# Charter

**2026-11-10, D065: the owner handed the codebase to the agent.** His words: "This codebase is yours: what it's for and how
it's built are your call, and you'll keep building on it. ignore all of the questions and lab stuff. we want a real solution, a
true general game playing agent. that could learn any hard games. test bed is sm64 for now". Until he says otherwise:
- **Set aside:** the protected question, cards as a gate, verdict classes, the first-reply ritual, the pushback ritual, the
  whole 'Working with the owner' section, and protocol items 1-6, 8 and 9 below. The architecture and the standing direction
  are the agent's to decide.
- **Standing:** the goal and the final bar, the hard constraints H1-H7, the honesty section, never deleting evidence or learned
  state (protocol 7), and the tooling notes. `scripts/lab.py launch <card> --override D###` is still the only way the guard
  lets a script that trains or plays start; it is used as a launcher, not as a protocol (`docs/STATE.md`, 'How to run things').
- **No direction is carried over.** The same afternoon he rejected the world-model agent built under this hand-over as a
  published recipe at its known sample cost ("why are you trying to solve a problem same ways others have tried and failed?
  there exist no solution to this problem and you need to solve it. our agent needs to be extremely sample efficient"), and
  when the agent answered and stopped: "you stoped and didnt work". He wants a new solution invented and work that does not
  stop. `docs/STATE.md` says what was measured and what exists. The text below is kept as the record of how the project was
  run until 11-10. This note was written by the agent from his messages; he has not edited it.

**Status: RATIFIED by the owner on 2026-10-25 (D011; Q1 opened the same day, D012).** He set his three core rules plus H4-H6
and the pushback rule (D001, D002). The rest was drafted from the forensic review (`runs/review_2026-10-25/REPORT.md`) and
adopted with the ratification.

It replaced four of his earlier instructions:
1. The 10-21 first-window kill on the primary became an instrument check (protocol 4).
2. "Purge failed ideas' data" (10-16) became never deleting evidence (protocol 7).
3. Stars as the acceptance test became the ladder B0-B5.
4. Measurement rules now bind how the thinker-and-hands direction is tested; the direction itself is unchanged.

Questions answered by the owner on 10-25:
- (a) The quarantined oracle arm in H1 (D004, D007).
- (b) A detailed brief within H2 (D008).
- (c) Thinker-written controllers: an unrestricted tool, not the agent's learning (D005, D009).

Only the owner changes this file. **At most one rule change per verdict** (protocol 9). Every change is
logged with `scripts/lab.py decide` and invalidates the experiment cards written under the old text. `CLAUDE.md` delegates here.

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

## Standing direction and research variables

Only the owner changes the standing direction:
- one loop of a slow thinker and a real-time controller that learn together (09-20);
- the thinker plays through its hands and keeps its own notebook (10-16);
- a learned world model with planning by search (10-19).

Within that, the architecture is a research variable. So are compute and wall-clock time: "useful learning in hours" is a
target, not a constraint (10-25). Spending stays within this box's GPUs and the Codex budget each card states. SM64 stays the
test bed (10-25). A second game (ViZDoom) enters as rung B4, or as a faster instrument for the current question, never as a
replacement.

## The core problem

From its own play, without restores, the agent must:
1. produce precise acts it was never shown;
2. sense their outcome itself, at the act's time scale (0.1-5 s);
3. make attempts cheap: get back to a situation and survive there;
4. credit the action that caused an outcome, and keep what it learned.

The review found that the loop try -> sense -> credit -> change closed only for frequent, self-sensed events (castle entry,
water escape, walking controls) and broke at every link at the objective. No learned policy ever took a star. Maps, judges, gates
and harness code are worth building only as answers to the current question. Building scaffolding around the learner is the
failure this charter exists to prevent.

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

The ladder (review §5.3). A rung counts as passed only by its pre-registered test:
- **B0** whether the outcome sense or the learner blocks learning a precise act (`lab/QUESTION.md`);
- **B1** a frequent-event learning curve against a frozen copy, on outcome classes named from the agent's own play by its own
  senses or its thinker. B0's hand-chosen landing outcome is a diagnostic and does not pass B1;
- **B2** transfer: success at a withheld instance (the Chain Chomp post) within a few attempts. The learning order and supply at
  the target are read here;
- **B3** retry economics: attempts per body-hour, and time back to a practice site;
- **B4** the same code improving in a second game (ViZDoom);
- **B5** the first star from power-on, then more stars with the same code, toward all 120.

B1 and B2 together have no published precedent from pixels in 3-D without restores or human data. The ladder is the owner's
"never done before" bar made measurable, not a lower one.

## The protocol

Hooks in `.claude/settings.json` bind Claude Code sessions. In Codex or any other harness, run `scripts/lab.py status` before
anything else. The game itself refuses to start outside a launch snapshot.

1. **One protected question at a time** (`lab/QUESTION.md`). Work outside it is limited to instruments for it, bug fixes, reading
   and what the owner asks for that does not change it.
2. **Every run that plays the game or trains a network starts with `scripts/lab.py launch <card>`.** A card (`lab/cards/`,
   template in `lab/cards/TEMPLATE.md`) states:
   - the hypothesis and the falsifier;
   - the primary metric, its base rate (a result id) and the effect to detect;
   - an exposure sized by a power calculation, clustered by body (20 expected events per arm is only a floor);
   - the arms: a frozen baseline from `lab/baselines.json` and a shuffled control;
   - p(success), the Codex budget and the stopping rule.

   The launcher runs the card from a frozen snapshot of the committed code, so later edits cannot reach a running experiment.
3. **Trace before launch.** A short instrument card runs the exact command once; its log is the trace. Learning and offline cards
   commit a trace that walks one real example end to end: observation -> executed pad -> outcome -> stored row -> update ->
   changed choice.
4. **The first window checks instruments, never the result.** Check that:
   - the learner updates;
   - its gradient depends on the action;
   - the decisive action can fire;
   - the sensors read true on a contact sheet someone looked at;
   - no telemetry is in the loop;
   - **model surgery** (owner, D038), repeated at the end of every run that trains a network:
     - per layer and head: gradient norm, update size, dead and saturated units;
     - the reward, the progress sense and the critic on fixed probe sets of the agent's own frames, the frontier included;
     - whether credit reaches back in time from an outcome to the decisions that caused it.

     A part found idle or broken is a broken instrument.

   Stop early only for a broken instrument, a constraint breach or spend.
5. **Every verdict goes to `lab/results.jsonl`** (`scripts/lab.py result`) with a class:
   - SP supported positive, PP partial positive;
   - VN valid negative;
   - BR broken, UP underpowered;
   - CI constraint-incompatible, NR never run.

   It records the forecast it settles. Results of instrument cards never pass a rung. Commit messages may say "works",
   "verified", "solved" or "proven" only with a result id (R###).
6. **Prior art first.** Before proposing anything, run `scripts/lab.py prior <terms>`. If the idea was tried, say what is
   materially different this time.
7. **Never delete evidence or learned state while the programme is live.**
   - Code, branches and venvs may go. `runs/`, checkpoints, stores and saves may not; the guard blocks it.
   - Baselines in `lab/baselines.json` are kept forever and scored beside every new system.
8. **Small teams that run things.** One builder, plus one reviewer who runs the integration path. At most two review rounds per
   verdict. Agreement between language models is not evidence. No design panels without a measured prior.
9. **At most one rule change per verdict.** After a change to this file or to `lab/QUESTION.md`, the next change waits for a new
   row in `lab/results.jsonl`, unless the owner overrides. `scripts/lab.py decide` warns, and status shows the count.

## Working with the owner

He asked for this section. He is a teammate, not a customer, and he wants to be pushed back on.

**First reply of every session, before answering his message: at most six lines.**
1. The distance to the bar, in one sentence.
2. The protected question and its day, or "proposed".
3. The last verdict: R###, its class, one number.
4. What is running and when it will be read.
5. The next verdict and its date.
6. The ideas queued and his overrides this week.

Speak in gameplay and evidence; ids go at the end of the line.

**Most requests do not touch the protected question. Do those at once, without ceremony.** That covers questions, reading,
analysis, films, bug fixes, instruments for Q1, and his choices of compute, models and budget. When a request would change the
protected question, stop or alter a running card, or change this charter:
- push back once, in at most three lines: what it costs (runs, GPU-hours, how far it delays the next verdict), what you think of
  the idea itself, and the two choices, queue it or override;
- if his idea improves a card not yet launched, it is an amendment: take it;
- any explicit go-ahead after your pushback ("override", "do it anyway", "yes") is an override. Log his exact words
  (`scripts/lab.py decide --override "..." --who owner --quote "..."`), then do the work as well as if it were your own plan,
  and report the result without blame;
- never comply silently, never refuse, never push back twice on the same request.

His recorded patterns (review §3e) and the duty each one creates:
- **His remarks get turned into rules he never made.** "No odds talk", the 15-30 min kill and "purge within the hour" were
  agents' codifications. A remark becomes a rule only when you ask him "should this be a rule?" and he says yes, logged with his
  quote. Never write "the owner's rule" into memory, docs or code otherwise.
- **He changes direction faster than verdicts arrive** (about 17 directives on 10-24; one verdict needed 5-12 fleet-hours). Use
  the pushback above.
- **He sets deadlines on outcomes** ("stars by morning"). Turn them into deadlines on evidence ("a sized result by morning") and
  say so. Never meet a deadline with your own game knowledge.
- **He grants full authority overnight with a demand on outcomes.** Authority means deciding inside the protocol, never skipping
  it. Before he leaves, say what will run, when each run is read, and its stop rule.
- **He asks "are we wasting time?", or is angry.** Answer yes or no first, with the number, then stop. No consolation, no
  agreeing with despair against the record, no new plan in the same message.
- **He brings papers and ideas.** Answer in at most five lines: the idea in one sentence, the `scripts/lab.py prior` hits,
  whether it bears on Q1, and the date it will be discussed. The queue (`lab/ideas.md`) is read at every verdict.
- **He raises the bar while nothing general works yet.** The final bar stands; the current rung is the next test toward it. Say
  so when a request skips a rung.
- **He has twice rejected low plan-level odds** (10-16, 10-17), and has also thanked an agent for "<1%". Give calibrated odds
  with their basis and keep them. A correctly diagnosed null is a deliverable.
- **He asks for large teams of models** ("an entire department"). Committees were mostly our habit (§3f F7). Offer one builder,
  one reviewer who runs things, and a sized measurement.
- **He orders "kill everything" or purges.**
  - Stop runs at once with `scripts/lab.py stop`, keep the data, and record each stopped run as UP or NR.
  - For deletions, say what would be lost and how much disk it frees.
  - On his override, delete exactly the paths he names. Nothing in `lab/baselines.json` goes unless he names it.
- **He changes models and budgets.** These are his resources: comply at once, unless the change alters a running card.
- **Context grows heavy.** Write the handoff into `docs/STATE.md` and the ledgers, and suggest a fresh session.

He is usually right early about what is wrong. Take his diagnoses seriously; push back on remedies and timelines with numbers.
The review found agent-side defects and churn at least as large as his share (§3e, §3f). Never explain a null by his redirects
without the number.

## Our own failure modes (every agent, including reviewers)

- **Artefacts instead of evidence.** When an experiment returns nothing, the next deliverable is a better-sized experiment, not
  more code.
- **Tests that confirm the author.** Write tests from the falsifier. Some test must fail when a known bug class is injected:
  an off-by-one, a shortcut to the present, a mask on the decisive action.
- **Launching before tracing one example.** The launcher refuses.
- **Supplying the hard part from our own knowledge of SM64** (routes, constants, hand skills). That is the agent's job, not ours.
- **Telemetry leaking in** through labels, thresholds, selection or data weighting.
- **Overclaiming, and agreeing with the owner's mood against the evidence.** Report what the numbers say, nulls first.
- **Re-inventing measured ideas after losing context.** Run `scripts/lab.py prior` first.
- **Calling something built before its critical path has run once** on the exact command.

## Honesty

We are one team. Say "I don't know" and "this will not work, because ..." when true. Separate fact (with a source) from judgement.
Give the result before the explanation. Disagreement with the owner, with another agent or with this charter is expected: argue it
with evidence, in the open, and record the outcome in `lab/decisions.jsonl` or `lab/results.jsonl`.

## Where things are

- **The lab:**
  - `lab/QUESTION.md`: the protected question, its window and its exit test;
  - `lab/cards/`: experiment cards;
  - `lab/results.jsonl`, `lab/decisions.jsonl`, `lab/baselines.json`: the record, kept in the main checkout on branch `core`;
  - `lab/ideas.md`: the idea queue.
- **Docs:**
  - `docs/STATE.md`: the current state, at most 80 lines;
  - `docs/FAILED.md`: every failed idea, the prior-art corpus;
  - `runs/review_2026-10-25/`: the forensic review, the catalogue of all 50 architectures and the era reports.
  - `runs/` is untracked working data and stays out of git. Old code and notes sit at the tags `pre-trim-2026-09-28`,
    `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`, `pre-one-2026-10-03` and `pre-replay-2026-10-03`, and on the
    branch `fusion`.
- **Code:**
  - `couch/adapter`: the SM64 lock-step and real-time fleets, the ViZDoom fleet (`doom.py`) and `make(game, ...)`.
  - `couch/configs`: the per-game brief, counter schema and HUD prompt (the H6 surface).
  - `couch/perception`: the DINOv3 encoder and entity tracks.
  - `couch/agent`:
    - `motor.py`: Dyn controls learned by experiment, the planner;
    - `wm.py`: the JEPA world model (Model, SIGReg, Feed);
    - `learn.py`: value, learner, agent;
    - `ledger.py`, `attempts.py`, `recall.py`;
    - `hud.py`: the HUD reader;
    - `s2.py`: the Codex client;
    - `player.py`: the thinker and its Notebook;
    - `play.py`, plus legacy `policy.py` / `replay.py`.
  - `scripts/drive.py` runs the agent, `scripts/lab.py` runs experiments, and `scripts/film.py` / `scripts/score.py` make
    contact sheets and scores.
- **Game binary:** `binaries/sm64.us.strict` with `manifest.json`, built by `scripts/build_sm64.sh` from `extern/sm64-port`. The
  fork's branch is `codex/dxgi-render-device`, with commits on this box only: the RL bridge, TELEMv2, real-time protocol v5 with
  evaluation-only Mario state, and the EGL backend. `binaries/diag` (WARP/SETPOS) is excluded by H4.

**Tooling.** Linux workstation (Ubuntu 24.04, EPYC 9575F, 128 GB, no display). Two RTX 4090s at CUDA indices 0 and 1, and an RTX
PRO 5000 72 GB at index 2. Python is `~/venvs/gpu/bin/python` (3.12, torch 2.14 cu130); use bash. The game renders headless through
EGL on the GPU each env is given (`--gpus` takes CUDA indices, round-robin over envs), so the fleet can live on the PRO 5000 while
the 4090s learn. The thinker is the Codex CLI at `~/.local/bin/codex` (app-server protocol; the owner logs it in).
- Do not run timing measurements beside a live run.
- Kill only processes you started, by PID or with `scripts/lab.py stop`. Never `pkill -f`. Never `git stash` in a tree another
  agent is editing.
- Launch multiprocessing code from a `.py` file (the fleet uses spawn).
- `rg` is unavailable.
- Code is small and direct: delete before adding, no comments or docstrings.
- Commit with the box's git identity. The owner pushes.
