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
- `player.Thinker`: PLAY text `HANDS` (names nothing absent from the brief), REFLECT reused, all I/O off the loop thread,
  read-only in reads. `s2.Slots`: at most 4 calls in flight across processes, starts 1 s apart, 10-min pause after timeouts.
- `q3_parent` (`lab/baselines.json`, R057): f5 Dyn/foot/flow, f5_sol reflex, constant chunk heads at w 0, and the manifest
  (PLAY, REFLECT, brief, model, effort, cadence, notebook) that `two.load` checks. The thinker model is read from the
  manifest (`parent3.py --model`). The time-zero notebook (R054, Sol's prior, one REFLECT on the brief alone) names courses
  and stars and per-star methods (14 of 16 assignments name a course); a report under R043's rule, the same in every arm.
- Evaluation only: `scripts/ladder.py --q3` (zones grounds..lawn with BoB rings around the entry, visits, the band rule),
  `scripts/q3read.py` (C0-a's numbers), `scripts/q3senses.py` (C0-c), `scripts/q3trace.py` (C0-d).

## C0 status (10-26; cards in `lab/cards/`; about 4 of the 30 C0 points spent)

- **C0-a read (R062 PP)**, gpt-6.1-sol, 16 reads x 40 min (2 windows x 8 thinker bodies, D021; concurrency frozen at that
  for every later read, at most 4 calls in flight): door 15/16, castle 11/16, BoB 1/16; answer age p50 7.6 s; 0 failed
  calls; H5 holds at 8 bodies per process (C0-b, p99 at most 52.8 ms); 0.375 points per body-hour. **Follow rate 3.1%**
  (25 of 801 targets reached): 57% of tries end with the target carried off the frame. **The declared painting-room zone is
  wrong** (Q2's stage 3, an x-z circle with no height test, takes in the lobby's west staircase and landing; frames looked
  at): the declared obstacle painting room -> BoB is an artifact; with the room at level 6, x < -3300 (post hoc,
  `runs/lab/Q3-C0a-base/20261026-123710/room_boundary_*`) the obstacle is castle -> painting room (11 reach, 3 pass, 0.13
  passes per visit, 0 passes during tries). The corrected zone must be declared before C1; R045's painting-room counts used
  the same flawed zone.
- **C0-c (R063 VN):** the carried target sits on the named thing in 3 of 24 looked-at tiles (bar 16), so C1 waits (Q3);
  the try outcome cannot be scored at the obstacle (no try passed it); the death rule calls 40/40 health deaths but misreads
  door wipes at 0 lives as deaths (6 of 46, floor case).
- **Thinker capacity:** Sol was throttled by day (R056, R058, R059: 429 then 10-min lockouts) but served all of C0-a from
  12:37 with no retry. gpt-6.1-terra (R064, replay of 120 C0-a prompts): 2.6x faster, agrees with Sol on 9 of 12 pairs,
  Sol better on 2. Luna pipeline check R060. **C0-d (R065 SP)** on Sol: every link of one answer closed with learning on
  (ask, carried point, try success, report in the next prompt, 29 rows, 10 updates, rankings changed, w 0), a note
  reached a rewrite, 0.5 points per body-hour; D023/D024 invalidate the card for the new design.
- **Owner, 10-26:** D023 made gpt-6.1-terra the thinker and asked for a pixel hand-off fix; D024 (14:14) dropped that fix
  and asked for a design, checked against prior art and sized, of a command-based link (short plans in the thinker's
  words, a controller conditioned on them that learns from hindsight descriptions, the thinker's grades and its own
  senses, a thinker that learns what the body can do), brought to him before anything is built. The pixel fix was
  built and tested but never run: parked in `runs/lab/Q3-handoff-fix/` (patch, match calibration, and a one-life death
  rule that removes R063's 6 false deaths offline).

## Open defects (fix before relying on the measurement)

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
- **Evaluators** (telemetry only): landings (R030), the ladder (R035) with Q3 zones. **Stores:** `runs/s5/learner/CLEAN_STORES.json`.

## Lessons with evidence (run `scripts/lab.py prior` before contradicting one)

- Value and consequence heads trained on logged play learn the scene, not the choice, unless the outcome is frequent in that
  play (FAILED.md). Harm-only objectives buy avoidance, not progress (R015).
- Appearance novelty is farmed through the camera (R019). Per-tick sampling at temperature 1 destroys behaviour (FAILED.md).
- Codex capacity varies by model and hour: size thinker concurrency from a measured burst, cap calls in flight, and check the
  Codex log (`~/.codex-s2-sqlite/logs_2.sqlite`, `responses_retry`) for 429s before calling a thinker run broken.
- A running minimum of a per-tick visibility head drops almost every carried point within 10 s; use the current tick's.
