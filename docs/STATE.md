# State (2026-11-10, 14:30): NOTHING RUNNING. The owner is starting a fresh session to invent a new solution. Every approach tried here has failed on his measure, sample efficiency; no direction is carried over. Read this, then H1-H7 in AGENTS.md

## What the owner wants (his words, 11-10)

- The goal: an agent that beats SM64 and, "same code with minimal changes", learns and beats "any other harder games like
  Bloodborne ... with our HARD constraints. This is why its an open research problem and any traditional will failed very
  badly. Think about 3d world with extremely sparse reward env and structure ... A new solution is needed".
- "This codebase is yours: what it's for and how it's built are your call ... ignore all of the questions and lab stuff."
- True learning: "if it figures out how to get one star, it shouldn't take the same amount of compute and time to get
  another star"; "an understanding of the world it is in like gravity and physics"; "persistent and keep trying to achieve
  some goal"; "We can not make the system brittle or fragile in any way. Each part must contribute something in terms of
  learning signals and optimization pressure."
- "our agent needs to be extremely sample efficient"; "why are you trying to solve a problem same ways others have tried
  and failed? there exist no solution to this problem and you need to solve it"; "we did get a star once before with LLM
  but that shit was expensive"; "dont waste your and my time".
- He does not want a reply that answers and stops ("you stoped and didnt work"): keep working on the core problem.

## What is fixed

- H1-H7 in AGENTS.md: pixels in and pad out (telemetry for reads only), no human gameplay data or models trained on it,
  own experience only, no savestates or placement, real time at 10 Hz, same code for every game, no LLM in the trained
  agent (one may teach during training; its calls must fall). The rest of AGENTS.md is history.

## What failed, with the number that matters (details: docs/FAILED.md, lab/results.jsonl, runs/review_2026-10-25)

- **Model-free RL (Sept-Oct):** learns exactly what is paid, fast, and forgets the rest; curiosity (RND) farmed the camera.
- **Hand-made pays on a frozen network (to 11-10 noon, scripts/one.py):** every pay was maximised at its cheapest point
  within an hour - new views through the camera (R543, R549), true height up a dead-end slope (R548). Never the path.
- **World-model agent with curiosity, the published recipe (11-10 afternoon, couch/agent/world.py):** from nothing, 1.1 M
  played ticks (32 body-hours) before the first body walked through the castle door (R558); a person needs under a minute.
  Started from a copy of the old policy, its learner made that policy worse in 20 minutes (R557). Its world model does
  predict this world from own play and the pads matter (R554) - the one sound piece.
- **An LLM teaching (to 11-05):** the only stars ever taken (four overnight, R402-R405), at a token cost he rejects; and
  the trained agent may not use an LLM (H7).
- Standing: 1 of 120 stars, never learned by the agent's own weights. With what exists there is no route to beating the game.

## Facts about the test bed worth having (for reads only, never for the agent)

- From power-on: castle grounds (level 16) -> castle (6) -> painting -> Bob-omb Battlefield (9). The first star needs a
  2-3 minute climb round a mountain (a warp alcove at height 2,683 jumps to 3,835 near the top) and then a boss.
- The best any policy here has stood on that path is 2,741; a visit above 1,300 happens about once per 6 course body-hours.
- Read reach with scripts/climb_read.py path_held_5s and a map of where bodies stood; look at a sheet of frames before
  believing any number (two results were wrong for five hours on 11-10 for want of one look).

## What is in the tree

- Game: couch/adapter (lock-step and real-time SM64 fleets, ViZDoom), frames in, pad out; 24 bodies per process.
- Eyes and senses: frozen DINOv3 tokens (15 x 20 x 64), screen-read health, lives, coins, stars, deaths
  (scripts/one.py Senses, Scalars; couch/agent/hud.py, climb.py). scripts/one.py is the old 3,500-line learner; only its
  senses are still used.
- The world-model agent: couch/agent/world.py, scripts/learn.py (offline on recorded play, or online), scripts/act.py
  (actor; stamps deaths, coins, stars on their tick), scripts/watch.py (reads), couch/tests/test_world.py.
- Data: runs/lab/O103-dump/20261110-043217 (99 GB: an hour of the old policy's play, 9 arms, tokens every third tick,
  pads, screen numbers, true positions); networks in runs/agent/main/pool and runs/agent/scratch/pool. runs/ is 2.2 TB,
  976 GB free; never delete from it.

## How to run things

- Box: two RTX 4090 (cuda:0, cuda:1), an RTX PRO 5000 72 GB (cuda:2), 128 GB RAM, no swap. The DINO encoder caps play at
  about 1,300 frames a second per 4090.
- A hook lets a script that trains or plays start only through scripts/lab.py launch <card> --override D###, where D###
  is an owner override with his quote from the last 24 h: log his opening message of the new session with
  scripts/lab.py decide --override "..." --who owner --quote "..." (a plain command, no semicolons in the text). D065
  runs out on 11-11 at 12:30. Cards (lab/cards/W4-main.md is a template) carry the charter hash printed by
  scripts/lab.py status; under an override a run may last 240 h.
- The hook also blocks shell text that contains training calls: write such files and cards with the Write tool. It lets
  .claude/settings.json, AGENTS.md and the ledgers change only after an owner decision is logged with his quote.
- Since 11-10 14:45 (D066) nothing is injected into a new session here: CLAUDE.md is empty, the session-start and
  per-message hooks are gone, the old memory is set aside. Work in this checkout on branch core; other branches and the
  old worktrees still carry the old charter.
- Stop a run by touching STOP in each actor directory and the pool directory. Never pkill -f; never git stash.
