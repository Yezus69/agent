# State (branch `core`, 2026-10-26)

Read `AGENTS.md` (the charter) first, then `lab/QUESTION.md`. History: `runs/review_2026-10-25/` (`REPORT.md` on why nothing
learned, `CATALOGUE.md` with all 50 architectures); the last long state file is `s4-int:docs/STATE.md` at 664f96d. Keep this
file under 80 lines. Results go to `lab/results.jsonl`, not here.

## Where the project stands

- No learned policy has taken a star. Learning from own experience worked only for frequent, self-sensed events (R001-R010).
  Every precise act at the Chain Chomp post came from authored code (R012, R013).
- Charter ratified 10-25 (D011). Q2 (thinker off) closed by D019 (R049 UP, R052 VN). **Q3** (proposed 10-26, not ratified):
  thinker on in every arm, a 10 Hz controller that never waits. D020: build, then C0 with 30 Codex points; C0-a's numbers go
  to the owner before C1 and before he ratifies Q3. R053 VN: clean Sol pointing through the old hands, BoB 0/16.

## Q3 build (10-26, commits 1c578d4..8c02dde; two review rounds, 27 tests in `couch/tests/test_two.py`)

- `couch/agent/two.py` (`--learner-module couch.agent.two --goals think|reflex`): tries at carried point targets (success,
  stalled, gave up, died, lost, cut; fades read by `climb.Sense`), answers wait for a running try and for light, edges 10 s,
  the f5_sol head between answers (thinker off it plays exactly like `hands.Hands`: 900 ticks x 8 bodies of real frames),
  asks every 12 s at most with frames 15/10/5/0 s old, a fade, cut or restart after the ask voids it. A view change within
  1.5 s of an own camera press is a camera turn (carried, not voided); the hands press a C button on ~32% of ticks, so ~95%
  of token-jump cuts are turns. Learner: chunk head with a target input on try chunks (positive 2.2 s before a success, each
  try weighted once, bodies i%4==3 held out), pad-swapped twin, forced ticks logged (`two/forced.bin`), `gate()` at marks.
  No resume yet: a learning run refuses to resume (C1 must run in one segment or build resume first).
- `couch/agent/player.py` `Thinker`: new PLAY text `HANDS` (names nothing absent from the brief), schema, REFLECT reused;
  meter, notes, image encoding and REFLECT off the loop thread; read-only in reads. `couch/agent/s2.py` `Slots`: at most 4
  thinker calls in flight across every process (lock files in `~/.codex-s2-slots`), starts 1 s apart, 10-min pause after
  repeated timeouts.
- `q3_parent` (`lab/baselines.json`, R057): f5 Dyn/foot/flow, f5_sol reflex, constant chunk heads at w 0, and the manifest
  (PLAY, REFLECT, brief, model, effort, cadence, notebook) that `two.load` checks. The thinker model is read from the
  manifest (`parent3.py --model`). The time-zero notebook (R054, Sol's prior, one REFLECT on the brief alone) names courses
  and stars and per-star methods (14 of 16 assignments name a course); a report under R043's rule, the same in every arm.
- Evaluation only: `scripts/ladder.py --q3` (zones grounds..lawn with BoB rings around the entry, visits, the band rule),
  `scripts/q3read.py` (C0-a's numbers), `scripts/q3senses.py` (C0-c), `scripts/q3trace.py` (C0-d).

## C0 status (cards in `lab/cards/`, all committed)

- **gpt-6.1-sol is throttled by day** (R056, R058, R059 BR): after 4-5 calls it answers HTTP 429 and locks out for 10 minutes
  (three lockouts 11:00-11:31), even alone and capped at 4 in flight; the meter shows 0% and no limit. gpt-6-luna answered 8
  of 8 at once. On 10-25 at ~22:00 Sol served 16 at once (R043). **Owner (D021): keep Sol; run C0-a off-peak tonight at 2
  windows x 8 thinker bodies, the same concurrency for every later read.** Probe Sol with a small burst inside the cap first;
  if it refuses, wait and retry later in the night (a background until-loop on the clock), never switch models.
- `Q3-C0a-base` is ready on the Sol parent (16 reads, 10.7 body-h, 22 points max; C0 total 30, meter 0 at 11:45). Then
  `Q3-C0c-senses` (rules declared before any C0-a telemetry; launch after C0-a ends), then C0-d on Sol if capacity allows.
- **R060 (Luna pipeline trace, decides nothing about the model):** every link closes (ask frames, carry, try, the next
  prompt's report, rows, 900 head steps, a changed ranking, a note through a rewrite). But the hands rarely reach targets:
  63% of tries end with the target carried off the frame, 2.3% succeed; 194 of 450 answers became edges. The hands hold a C
  button on ~40% of body-ticks and the planner keeps the target fixed in screen space while the camera swings. Expect a low
  follow rate in C0-a; on R043's films the grid moves 126 px in 7 s (p90 304), mostly real camera and body motion.

## Open defects (fix before relying on the measurement)

- **`scripts/lab.py stop` misses instrument runs** (R058): an instrument command runs under `timeout`, which starts its own
  process group, and `stop` signals only the launcher's group. The parent session is fixing it under D022; until that is
  committed, end runs by PID (SIGTERM the `drive.py` process; its Codex server then exits), then `lab.py stop <card>`.
- `scripts/lab.py launch` snapshots lack `runs/` and the `extern/sm64-port` submodule (card commands name `runs/` paths
  absolutely). The guard reads a ';' inside a quoted owner quote as chaining, and inline Python that writes files in a
  command that mentions `lab.py` or a record path; split such commands.
- Owner quotes are checked against Claude Code's transcripts (D017, R036). A deliberate agent can still forge files; say so.
- Real-time replay logs the chosen pads, not the acknowledged ones. `test_close_quits_and_releases_lease` is flaky.

## What exists and is measured (use it; do not rebuild it)

- **Fleets.** Lock-step SM64 fleet (`restart_every`), real-time fleet (protocol v5), ViZDoom adapter (never trained on).
- **Perception.** Frozen DINOv3 ViT-B/16 tokens (PCA-64). **Controls.** Dyn f5 (`f5_dyn`), its planner; f5_sol pointer
  head (R043); thinker-off base read R045 (castle 11/32, painting room 8/32, BoB 0).
- **Senses an agent may load:** lives (R041 head), coins, Dyn's foot head, the fade/death rule with the floor case (R044,
  R046). H5 thinker-off: fleet p99 at most 77.7 ms at 2 x 16 (R047).
- **Evaluators** (telemetry, evaluation only): landings (R030), the ladder (R035, R039) with Q3 zones, the own-sense scorer.
- **Stores.** About 1.65 TB of own play; the clean list is `runs/s5/learner/CLEAN_STORES.json`.

## Lessons with evidence (run `scripts/lab.py prior` before contradicting one)

- Value and consequence heads trained on logged play learn the scene, not the choice, unless the outcome is frequent in that
  play (FAILED.md). Harm-only objectives buy avoidance, not progress (R015).
- Appearance novelty is farmed through the camera (R019). Per-tick sampling at temperature 1 destroys behaviour (FAILED.md).
- Codex capacity varies by model and hour: size thinker concurrency from a measured burst, cap calls in flight, and check the
  Codex log (`~/.codex-s2-sqlite/logs_2.sqlite`, `responses_retry`) for 429s before calling a thinker run broken.
- A running minimum of a per-tick visibility head drops almost every carried point within 10 s; use the current tick's.
