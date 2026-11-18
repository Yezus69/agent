# State (2026-11-18): 1 of 120 stars. Big Bob-omb on the Summit remains unearned.

The final frozen replication produced zero new stars in 192 starts and 175.97 real-time body-hours. The learned recovery reached the rolling-ball slope on five distinct course visits versus three with the matched ordinary controller. The closest learned player died below the summit. The recovery and motor-request experiments were retired from active One, and the queued motor exam was canceled. All game and training jobs for this study are stopped. [Gameplay and save audit](../runs/lab/Astra/20261117/plan/family_replication/independent/RESULT.md)

## State (2026-11-17, 13:45): **no new star, no summit visit; the lineage save still holds 1 of 120. Nearest approach today 3,850 units from King Bob-omb (lineage 3,689).** In frozen real-time play at 10 Hz with no LLM (R657, corrected by R658), g6's learned network beside live7, per life: lives last 4.8 against 1.5 minutes and get further - the passage 47 against 19 percent of lives, the low ground before the ball slope 16 lives against 1, inside 5,000 of King 2 against 0 - and handle the Chain Chomp better (0.42 against 0.67 deaths per life reaching its plateau; 58 against 6 percent back off beyond 1,500 units within 10 s of a bite); about two thirds of lives still end in death. **The funnel (rt6, 44 body-hours an arm): course visits -> nearer than 6,000 to King -> nearer than 5,000: live7 1,423 -> 40 -> 0; g6 297 -> 111 -> 2 (both in X0).** The 6,000 bar sits beside the progress read's own peak: the network learned to go where it is paid, and 2 of 111 went on. **What binds, measured and re-derived by a separate reviewer session (R653-R655, R658):** by count of lives, death on the Chain Chomp's plateau first (in live7's frozen play 90 percent of deaths, 0.67 per life reaching it); then, for the lives that pass, nothing pays the way up. The 47 recorded approaches (nearest point inside 5,000 of King; 40 go up the rolling-ball slope west of the mountain, height 1,200-1,500) see the progress read rise toward King (Spearman +0.39/+0.53), but the pay is a new life-best and the read has a false peak on low ground 6,155-6,773 from King, about 0.5 above the slope, so 12 of 16 and 25 of 31 approaches are paid nothing. The teacher (gpt-6.1-terra) cannot rank the slope above that ground from frames - absolute 37.2 against 38.8, concrete height 16.2 against 16.8, pairwise 5 against 5 of 12 (gpt-6-luna inconsistent) - and the agent's own earliest-time-to-reach is a clock (0.965 with life age on trunk states; pooled by place on HUD-masked frames it still ranks the slope approach 0.96 below the low ground 1.20). One signal of the agent's own does rank the slope above the low ground: rarity, 1 - max cosine of the trunk state to other runs' course states (0.132 at the life-best point, 0.179 at the nearest point, higher in 42 of 47 approaches, no drift with life age; flat along the slope; the western hill is rare too), measured by the peer; as pay it would spread over everything rare. The 44 recorded "climbs" above height 1,600 are a western side hill (38 of 44), not the way up: nearness to King is the bar, not height. Read this, then AGENTS.md.

**What was built and kept (runs/lab/J1-follow/20261117, NOTE.txt lists every launch; scripts/one.py, couch/agent/one.py Follow and shortcut, couch/tests/test_follow.py).**
- *Follower, training only* (`--follow refs.pt --follow-kappa 3 --follow-temp 1.5`): each body follows one of the agent's own kept lives, matched by what it sees over several frames (sequence-consistent cosine of frame embeddings, threshold 0.88), and the pad that life pressed at the matched frame gets +kappa logits (episodic memory); past the life's end the plain policy explores at a higher temperature and re-follows after 30 s. Lives are loop-erased (`shortcut`: a return to a place cuts the loop; one 10-minute life 1,985 -> 325 entries). With kappa 3, arrivals within 6,000 of King rose 2.5x per body-hour against a frozen twin (R650); the goal head's tilt alone gave 1.02x and is stripped (R649). Pin tests: a long rare life is followed for its first half and lost (single-frame matches gave false ends; sequence matching cut them 5x). The trained agent plays without it.
- *Curator* (`--curate 1 --follow refs.pt`): takes the lives play processes offer when they reach ground unlike its memory of seen states, admits at once a life that finished a followed life and went further, has the teacher label time-ordered 3-frame strips with its own milestones, and every 20 minutes (`--curate-review`) shows the teacher the points the player keeps reaching without going further: it marks dead ends and rewrites its milestones (goal_v2.json: the Chain Chomp detours are dead ends; the stall is "the foot of the lower rolling-ball slope, a difficult route onward"). No token budget; `--curate-weekly 98` stops at the Codex meter. The frontier never moved under it (no extension admitted past the slope's foot), because its ranking is the teacher's, which is at chance there.
- `--rl-pain` (a hit seen by the agent's own health sense costs pay), `--rl-refs/--rl-bc` (the plain policy imitates the curated lives; offline +0.08 nats on held-out lives, positive in 8 of 8).
- *Stripped after failing their measure:* the goal head's tilt and hindsight loss, boredom pay (about 1 percent of it would land on climb states), new-ground decay of the life's best (pays walking back as much as walking on), frame-input reads and depth curation (clock).

**Results.** R648 goal head (+0.2 nats, cross-life 93-100 percent); R649 tilt follower (no); R650 episodic follower (arrivals 2.5x, frontier no); R651 g4 learner + followers (within 6,000 1.41 vs 0.86 per body-hour, no visit within 4,000); R652 teacher-refit read (fold leak; does not pay the climb); R653 the pay is zero on real approaches; R654 teacher at chance; R655 depth is a clock; R656 g6 (within 6,000 2.16 vs 0.77 per body-hour, within 5,000 4 vs 0, nearest 3,862). Every live gate today was stopped early except g4; the frozen real-time result is R657 (rt6, in the headline). Teacher spend: 1.02 M tokens logged (curators, 376 stretch labels, probes, reviews); Codex meter 1 percent at 11:00.

**Independent results from Astra (GPT-6.2, another app; runs/lab/Astra/20261117, ASTRA.txt):** the frozen world model knows short-horizon action effects (executed pad beats a matched alternative for the 0.3-s screen change 69.1 percent, control 53.6) and can choose at forks the pad whose forecast lands nearer a requested future image (67.5 percent vs 50). Proposed gate: random requested outcomes at revisited starts, judged by a pixel check, base vs matched-swapped control.

**How to run.** Learning gate: `runs/lab/J1-follow/20261117/launch_g4.sh <dir> 55 <refs.pt> /dev/shm/<pool>` with `READ=... LEARN_ARGS=... ACTOR_ARGS=... FARGS="--follow-kappa 3 --follow-temp 1.5" TOKENS=0 CARGS="--curate-goal goal_v2.json --curate-runs <dir>/A0,<dir>/A1,<dir>/A2"` (learner on cuda:1, followers A0-A2, frozen live7 twin P0, curator). The claim: `launch_rt.sh <dir> 55 <learned net_rl.pt> [twin]` (frozen, --rt 1, no follower, no read, no LLM). Evaluation: `g3eval.py`, `arrivals.py` (telemetry, evaluation only; filter position (0,0,0) and report approaches inside 4,500 and 4,000 separately).

**Kept without a passing measure of its own (the strip is owed if the next measure fails):** curator admissions (none admitted past the slope's foot), the teacher's ranking of lives (at chance at the frontier), `--rl-pain`, loop erasure and sequence matching (never isolated; rt6 changed several things at once).

**Next (one question): what pays going forward up the ball slope and not coming back?** The rarity-gated pay failed its offline falsifier before any code (R662): its gate adds nothing, and measuring rises from the low point pays any rise after any dip in either direction. Approach windows are 0.026 percent of play; the Chain Chomp plateau takes most of the time and the deaths. Astra (runs/lab/Astra/20261117, R659-R661 and its king/ runs) holds the fleet for frozen comparisons against g6 plain, the incumbent.

## Before the J1-follow session (2026-11-17, 04:35): **the learned network holds its gain frozen, in real time at 10 Hz with no LLM and no teacher read: 10.3 times its start network's visits within 6,000 units of King Bob-omb (R647: 41 in 43.9 body-hours against 4 in 44.0; latency p95 62-84 ms), with more of its play in the course (0.66 against 0.50).** The network's own policy now learns from its play (V-trace on its whole policy head and value head, self-imitation of its furthest lives, a KL to the start policy), paid by how far each life beats its own best on a progress read the teacher distils from full-resolution frames toward the star the teacher names itself (Big Bob-omb on the Summit). It takes bodies toward the mountain 14-16 times as often as its frozen twin (R640), and after a vault rebuilt with the one life that climbed the ball trench on top, a read refitted on the teacher's progress numbers and a rescaled pay (changed together) the rate kept rising (R642-R643: 3.06 and 3.32 visits a body-hour within 6,000 units of King Bob-omb against the twin's 0.11); the lineage's nearest approach went from 5,446 to 3,689 units and the first visits above 2,000 came (2,203 in R642 and 2,249 in live6 are wall jumps in a crevice off a ledge at 1,613 on the mountain's east side, not climbs; 2,108 unexamined). The one climb (R640 A0 body 21, ball trench and winding path) is repeated about 14 times a run since (0.05-0.07 a body-hour, 0 in live1) and never extended (R645). All these are training-time lock-step rates; the frozen real-time read is rt7. **The highest ground stood on is the 1,613 ledge; no visit above 2,250 (the summit is at 4,242), no second star; the lineage save still holds 1 of 120.** What binds: the read only knows ground it has labels for and the teacher's labels stop being consistent at the frontier. Single-frame labels mislabel the frontier; time-ordered stretches give one ladder (field 25 < corridor 35 < lower path 39-41 < ball trench 48-49 < winding path 52-54) but the teacher's absolute progress drifts between calls (the corridor 35 in one call, 40-41 in another), and once five unpublished rounds of stretches entered the label pool the refit's held-out pair agreement fell from 0.94 to 0.73 (02:05). A read calibrated by each call's two anchor frames with the failed rounds' labels set aside (read_bob_c1) passed its gates but lowered the learner's rate toward the mountain in its one run (R646: 2.03 against 2.97-3.32). Next: label only the approach of the lives the agent's own vault ranks furthest (teach/vault_label.py) into the calibrated pool, and read every claim from a frozen real-time run as rt7 did (runs/lab/I1-rl/20261116/launch_rt.sh <dir> 55 <net_rl.pt>). Read this, then AGENTS.md.

**What was built (11-16 evening, runs/lab/I1-rl/20261116; commits f47ce1dc, de57c2bf).**
- `scripts/one.py --rl-learn 1 --rl-pool <dir on /dev/shm>`: the learner process. It plays no game; it trains the network's `pi` (deep head, button-history input and fast layer), `v` and a running-best input to the value (`best_w`, `best_b`) by V-trace (gamma 0.995, lambda 0.95, rho and c clipped at 1) on every tape in the pool, with self-imitation on a vault of the 64 lives that reached furthest on the read (`--rl-sil`), and a KL from the start policy (`--rl-kl`, `--rl-prior`). It publishes `<pool>/policy.pt` every 30 s, saves `net_rl.pt` and `vault.pt` at the end, and re-scores the vault whenever the read file changes (`relabel_life`). Resume with `--ckpt <run>/learn/net_rl.pt --rl-prior <start net> --rl-fresh-v 0 --rl-warm 0 --rl-vault-from <run>/learn/vault.pt`.
- Play processes with `--rl-pool <dir> --frozen 1 --read <read.pt> --ev-pay 0` write a tape per tick (`couch/agent/one.py` `Tape`: the trunk state the policy saw, the pad, its probabilities at fresh ticks, pays, life id, cuts) and load the published policy. The progress pay is `--rl-w` times the amount the smoothed read beats the life's best so far; deaths cut the episode at the death row and mask the dark rows after it; the learner trains a row only after `--rl-lag` rows so late star and death pays have landed. They reload `--read` when its file changes. `--archive-stride 3` keeps full-resolution frames every third tick (a run of four processes: 62 GB instead of 170).
- Removed: `Credit`, the direction field, recall, widen (the live learner replaces them) and the read's optimism term (its heads disagree 0.05-0.12 milestone units on real play, so it added nothing).
- Tests: `couch/tests/test_rl.py` (late pays reach earlier rows, the death cut, the leak a missing cut would cause, the policy learns a paid pad, vault relabelling); the whole suite 252 passed.
- The teacher, the same code for any game (runs/lab/I1-rl/20261116/teach, built by a fork of the session): `goal.py` (the neutral goal call: 12 clusters of the agent's own state, 4 full-res frames each; it named Big Bob-omb on the Summit with 20 milestones, three grabs and throws among them), `rank2.py` (16 full-res frames a call, 2 anchors, a level field and a 5-s-earlier inset; order plus milestone), `a1.py`/`a2.py` (time-ordered stretches of single lives), `fit.py`/`refit_t.py` (3 MLPs on the whitened trunk state: Bradley-Terry on within-call orders plus regression on the teacher's progress number where a stretch gave one, else the median stretch progress of the milestone; held-out bodies; a penalty on the read's slope with time-in-life, which the trunk carries almost linearly, R^2 0.78), and `frontier.py`, a daemon beside a run that labels states unlike any labelled ones, both high-read and those that follow a life's frontier, publishes onto the live read only if held-out pairs two or more groups apart agree >= 0.9 and the time slope is under 0.03, and throttles itself (`--min-files 100 --every 15 --min-new 20 --cap-round 30000 --cap-total 600000`).
- Telemetry, evaluation only: `scripts/summit.py <run>` (per BoB visit: highest point, nearest approach to King Bob-omb, visits above heights and within distances, grabs of a heavy object, stars, the Chomp share of course deaths); `runs/lab/I1-rl/20261116/arms.py [--after=<minutes>] <run>...`.

**Results (R637-R641).**
- R637 offline (167 k ticks of R619/R620): critic bounded, P(still) and P(C-up) flat; an entropy bonus pushed every button toward half and is off.
- R638 teacher: rankings of full-res frames gave a read with held-out pair agreement 0.965, Spearman 0.70 with height in BoB; flat past the Chomp field until frontier rounds; the teacher cannot tell Whomp's Fortress from BoB.
- R639 live1 (learner as first built, lr 5e-5, vault by total pay): 1.55x the twin within 6,000 units, not significant; the policy barely moved (KL 0.026).
- R640 live2 (lr 1.5e-4, KL 0.02, SIL 1.0, vault by furthest point): 13.7x the twin (16x in the last half hour), nearest approach 3,808, Chomp share of course deaths 0.19-0.25 against 0.28-0.29; still stick rose overall only because bodies spend more time in the course (level by level it fell).
- R641 live3 (four learning processes, no twin): flat against live2 (1.94 visits a body-hour within 6,000 units, nearest 3,830, no visit above 2,000); the ten closest approaches of live2 came over ground the read rated 6-7.5, never through its corridor peak.

- R642 live4 (vault rebuilt from live2-3 under a read refitted on the teacher's progress numbers; its top the one life that climbed the ball trench): 3.06 visits a body-hour within 6,000 units (R641 1.94), within 4,000: 4 (R641 1), first two visits above 2,000, nearest 3,749.
- R643 live5 (the same, the daemon's stretch source on): 3.32 within 6,000, nearest 3,689, none above 2,000; the daemon's five paid stretch rounds (100 k tokens) published nothing and it was stopped.
- live6 (self-imitation 3.0 on a vault of 16, no daemon): 2,249, the session's highest, at minute 25; teach/vault_label.py labelled the approach of its one new vault-top life (12 k tokens; milestone 7, 'stone tunnel entrance'), and the refit failed its gates (0.73) because the pool now holds the stopped daemon's unpublished stretches; nothing was published, read_live.pt is still r24.

- R646 live7 (read_bob_c1, all else as live6): 2.03 visits a body-hour within 6,000 units, nearest 3,914, none above 2,000; worse than live4-6, partly within their spread.

**Spend.** Teacher tokens this evening and night: 928 k (goal and rounds 1/1.5 333 k, the daemon 522 k, targeted stretches 60 k, vault_label 12 k). Disk: runs/lab/I1-rl/20261116 about 510 GB after live7 (the full-frame archives of live1-2; live3-5 on stride 3; live6-7 on stride 30); 700 GB free.

**How to run (this evening's commands).** `runs/lab/I1-rl/20261116/launch.sh <dir> 55 <read.pt> 32 /dev/shm/<pool> [<twin gpu>|0]` with `GPUS="0 1 2 2"`, `RESUME=<earlier run dir>`, `LEARN_ARGS="--rl-lr 1.5e-4 --rl-kl 0.02 --rl-sil 1.0 ..."`, `ACTOR_ARGS="--rl-w ..."`; then the daemon (one only: check `systemctl --user list-units 'capped-frontier*'`), `teach/frontier.py <run>/A0 ... --novel-q 0.95 --after-frac 0.5 --min-files 100 --every 15 --min-new 20 --cap-round 30000 --cap-total 600000`. Stop a daemon with `touch teach/STOP_FRONTIER`. `rebuild_vault.py <out.pt> <read.pt> <runs>...` rebuilds a vault from dumps under a read.

## Before this evening (2026-11-16, 18:37): a second star was taken once and NOT kept; the lineage save still holds 1 of 120. A body of the network alone, its stick tilted by a direction field learned from recorded play, went through the 1-star door, into the window, down the Princess's Secret Slide and took its star (R625: A21 body 8; the game's count 1 -> 2), then left the save menu without saving, and the hourly game restart dropped the star. The way to the slide is learned from the agent's own play and holds in real time at 10 Hz with no LLM (R632: latency 30 ms median, 32 ms at the 95th percentile, 0.007 percent late decisions; the room 3.7 and the slide 0.77 visits a body-hour against the twin's 0.15 and 0). **The star was not repeated. By the track (the review of 11-16 afternoon, R633-R634; `rides.py` had measured every ride against a ride that left the track), 433 rides reached the lip of the slide's steep straight and 26 got round its first turn; 2 reached the end room, both under the first two fields, none in the 439 rides since.** The owner's question, 'if it achieves a star then how is it forgetting that experience': nothing built in the morning could use one success; since then the teacher labelled the whole slide (66 k tokens), the agent's own star is in the value, a success is credited against what other bodies got from the same state, and a recall of its own successes moves the whole pad (R628-R631); the recall and widening verdicts were read with the blind yardstick and are not settled (by the track 6 of 90 and 3 of 50 lip rides got round the first turn, against 0 of 47 for field_v4 alone). **What binds now: the field's own refits unlearned the first turn (round it per lip ride: field_v2 13 of 84, field_v4 0 of 47), because the 3-s outcome it regresses on does not count a fall; past the first turn the third stops all but one rider; and a star the body does not save is lost.** The evening's question (`runs/lab/H3-review/20261116/next_session_prompt.md`, R635): can the field be refitted on the agent's own play without losing what its earlier play could do? Not with the two outcomes the brief allowed, and no game was played: the 10-s credit turns it right at the lip (186 of 212 held-out lip rides; field_v2 70, field_v4 10) and loses part of the door (landing to room with the field 0.686 against field_v4's 0.731, in 6 of 6 processes); the 10-s value change keeps the door (0.796) and is undecided at the wall; both fail the agent's own credit check, which cannot see the wall (it prefers field_v4 to field_v2), and at the fortress that credit pays the fall. Read this, then AGENTS.md

**Disk: 1.9 TB free after the cleanup of 11-14 evening** (the owner's order; `runs/CLEANUP_LOG.md`, every path in
`runs/lab/CLEANUP_2026-11-14_bulk.txt`): the frame archives and state dumps of runs before 11-14 are gone (1,626 GB), and the
touch agent's films and choice images (146 GB). Kept: every checkpoint, replay, reserve, vault, memory file, telemetry, log
and result; `runs/core`; all of F1-hands and G1-policy except `val` and `val2`; the full-frame recordings (O22-eyes, O59-trace,
O60-trace); the archives of the nine runs that hold the 22 kept star lives. Films and contact sheets of the other old runs
can no longer be made. **The owner said on 11-14 evening: do not start a new run for now**; his yeses since were for
the hour of R609 and the three hours of R610, and on 11-15 he asked for the blockers to be solved: one test of 55 minutes was
played under that (R613; its cap was one test), and his 'Yes, run it' was for the two hours of R614. The afternoon's brief
(`runs/lab/G1-policy/20261115/next_session_brief.md`) allowed two tests of 55 minutes; one was played (R618) and the session
stopped there as the brief orders. 282 GB written in `runs/lab/G1-policy/20261115` (48 GB of it `drive`); 1.6 TB free. Ask
before the next run. Tonight's lineage-save test wrote 61 GB in `runs/lab/H1-save/20261115` (32 GB of it the full frames of `test/L2`); 1.5 TB free.

**The second star, once (R623-R627, 11-16 morning; `runs/lab/H2-prog/20261116`; predictions written first, `test/prediction.json`; 0 teacher tokens today).** The owner's ask: a star the agent does not hold, what is missing found and built, no hand-coded routes.

- **A fault in last night's read (R623).** The teacher gave each frame a 'last milestone passed' and a progress of 0-100. The milestone is history: it stays at 'entered the slide' after the fall back to the lobby (16 of its 37 top-level frames are lobby frames). The progress is place: lobby 10-18, landing 15-25, door 18-26, room 30-35, 42 to 71 down the slide, 15-18 after the fall. read v6 was a linear ridge on the milestone. Refitted on the progress with a small nonlinear head (`fit_prog.py` -> `read_p1.pt`), on R622's play, which no fit saw: of the states at or above the room's median read 48 percent are in the room and 18 on the slide (v6: 3 and 2, with 51 percent in the lobby and side rooms); first-person gap 0.06 SD (0.16); the world model foretells what the pads do to it in the castle at 0.30 (0.115). 94 percent of last night's 1.13 M tokens labelled ground the agent already knows (353 of 7,824 frames past the lobby).
- **What is built.** (1) `couch/agent/one.py` `Read`: a read file may hold small heads; `scripts/one.py --read <file>` puts a taught read in the place of the progress sense everywhere the loop uses it (search's rise, the lost-restart, the frontier, the dump, Credit's outcome); `--goals 0` makes every plan a free one. (2) `fit_ahead.py`: a look-ahead value of the read from recorded play alone (each recorded state is given the read averaged over its next 10 s in the same life, 0 after a death) -> `ahead_all.pt` (1,015 body-hours). (3) `field_mlp.py` and `Field`, `--field <file> --field-beta <b>`: a direction field - which way of the stick raised that value over the next 3 s - learned from every recorded moment (4.28 M) as six heads, each on three of the eighteen recorded processes; the policy's stick logits are tilted along their mean, less where they disagree. Nothing in it names a level, a place or a star, and it decides no pad: it is a learned head on the trunk state, fitted to the agent's own play.
- **Why a field and not Credit or search (R624).** On held-out processes Credit's 3-s step ranks the decisions that led to the room at 0.49-0.53 under every signal tried. Search on the read walks to BoB (its 64 futures are the policy's habits; smoke: 69 percent of play in BoB, stalls on the star-select screen). The field foretells what the stick did to the look-ahead value at 0.62 on processes it never saw (grounds 0.79, castle ground floor 0.41, BoB 0.57), against 0.035-0.05 for Credit's per-decision read: it regresses the 3-s outcome on the whole 3 s of stick, in two numbers per state, from every tick.
- **At play (R625: 55 minutes, the network alone, three arms of 72 bodies on the lineage save, one process of each on each card; T twin 80.7 body-hours, A1 field at 2 91.0, A2 field at 4 90.4; lost bodies restarted by the look-ahead read in all three).** Visits per body-hour: east landing **0.73, 4.96, 2.69**; the slide's room **0.149, 0.462, 0.100**; slide entries **0, 6, 2**. Bodies of 72 reaching the landing 28, 71, 58; the room 4, 20, 6; the slide 0, 6, 2. The castle is 0.29, 0.89, 0.90 of play and deaths fall from 21.8 per body-hour to 1.0 and 0.4.
- **The star.** A21 body 8 (field at 4), in one life: the room at tick 22,178, the window at 22,610, 200 s on the flat start, the slide in 49 s, 748 s in the end room, the star at tick 32,576 (telemetry 1 -> 2; its own HUD sense logged `held 2`). Sheets: `test/sheet_A21_body8_room_window.png`, `_slide_ride.png`, `_star.png`. **Not kept**: it left the save menu without saving (its save file was never written), held 2 stars for 342 s, and the scheduled game restart at tick 36,000 booted it from the old save. Two stars of R614 were saved by their bodies; this one was not.
- **Where the field is wrong.** At the door: room visits per landing visit 0.20 (twin), 0.093 (field at 2), 0.037 (at 4). Offline the same: landing moments followed by the room have the stick against the field 196 times, with it 55. The look-ahead value falls from 2.38 to 2.22 over the 15 s before the door on real entries (views at the door read low) though its average per place rises all the way. Recorded play there was thin (3,463 landing moments, 765 room moments) before today; today's run holds 753 landing visits, 63 room visits and 8 slide rides.
- **Round two: the field refitted with its own play (R626; `round2/`, 55 minutes, C the first field at 2, B1 the value and field refitted with R625's nine processes at 2, B2 at 3; about 88 body-hours an arm; no scheduled game restart).** Visits per body-hour, C, B1, B2: east landing **5.63, 16.87, 19.50**; the room **0.342, 2.353, 2.106**; the slide **0.046, 0.503, 0.387** (4, 44, 34 rides). Bodies of 72 reaching the room 12, 54, 51; the slide 4, 36, 27. Room visits per landing visit 0.061, 0.139, 0.108: the door is half mended. No star.
- **Round three (R627; `round3/`, C the second field at 2, D1 the value and field refitted with R626's play too at 2, D2 at 3; 88 body-hours an arm).** Visits per body-hour: the room **1.85, 2.40, 3.06**; the slide **0.34, 0.81, 1.08** (30, 71, 95 rides); the landing flat at 14-17. Slide entries per room visit 0.18, 0.34, 0.35; bodies of 72 on the slide within the 55 minutes 28, 46, 60. Offline, each process read by the heads that never saw it, landing moments followed by the room have the stick with the field 3,819 times, against it 1,343 (the second field 450/336, the first 55/196). No ride passed the turn, no star.
- **The slide's turns are what bind (corrected 11-16 evening by the review, R633-R634).** The rides leave the track where the steep straight (x -1,000 to 4,000, y 2,770 to 200) meets the first of three sharp turns; the void returns Mario to the main hall. By the track (the reviewers' yardstick, `runs/lab/H3-review/20261116/out/redteam2/stages.py`) 433 rides of the day reached the straight's lip and 26 got round the first turn; of the 25 of those that fell, 3 left before the second turn, 13 before the third, 9 just past it. Two reached the end room: R626's B20 body 16 by the track (it then stood 1,381 s there without the star until the run ended), and R625's star life by a jump and a dive off the straight onto the track below. Rides do not fall alike: 214 of the 432 lip rides that fell were on the straight's left wall at the lip and 3 of them got round; of the rest 22 of 218 did. The field's refits pushed bodies onto that wall (left-wall share 20 percent with field_v2, 74 with v3, 57 with v4) because its 3-s outcome, held through a faller's dark frames, pays steering left on the straight (-0.20 per unit of stick). This paragraph first said every faller falls alike, read with `rides.py`, which measured every ride against the star life's dive and is blind from the top of the straight to the lower track. Bodies stand 100-120 s on the flat start before riding.
- **After the owner's answer (R628-R632, 11-16 mid-morning).** His words: "Yeah label them but you do know the trained agent will have to play in real time or at 10 hz right? Also if it achieves a star then how the fuck it is forgetting that trajectory or experience? ... think about how a human would play the new game."
  - *Why it forgot.* The field moves only the stick and the star life passed the turn with a jump and a dive; the value was blind past the turn and did not hold the agent's own star; and a regression pooled over every moment gives one success in 286 rides no weight.
  - *Labels* (`teach2/`: `bank3.py`, `ask2.py`; 437 frames, 66,223 tokens, cap 100 k): stretches chosen without telemetry - the two minutes before its own star, the stretches leading into states like that star's, where its value was most wrong, the rarest states of its own play, and what followed the read's tops. The teacher's progress: flat start 40-45, the descent 45 to 78 through the lower slide, the end room 85, 95 with the block broken, 100 at the star. `fit_prog2.py` -> `read_p2.pt`: lower slide 6.4 (3.7 before), end room 8.4 (3.3).
  - *The agent's own star in the value* (`STAR=10 fit_ahead.py` -> `ahead_v4.pt`): 5.5-6.9 on the lower slide of the star life (0.8-1.7), 8.5-9.1 before the star (4.0).
  - *Recall of its own successes over the whole pad* (`recall.py`, `Recall`, `--recall`): a head fitted so that the pads pressed before an unusual rise become more likely; held to zero elsewhere. With the rise read from the value itself it never learned the jump (the value told the star life's states apart beforehand: round four, 0 of 40 rides). With credit against other bodies (`adv.py`: the value fitted three times, each without a third of the processes; each life read by the fit that never saw it) the star life stands out by 7-13 SD from its jump on and 37-53 SD before the star; the recall then lifts its jump (P(A) 0.10 -> 0.48, 0.31 -> 0.77) and, on held-out processes, the pads before a rise by 0.98 nats (27 of 27). At play no ride reached the end room (0 of 55); by the track the recall arms got round the first turn on 6 of 90 lip rides against 0 of 47 for field_v4 alone (p 0.08, R633).
  - *Trying something else where it expects to lose* (`--widen`, `--widen-hold`): the field's own forecast of the value's change is more than 1.5 SD below zero on 97 percent of the steep straight and 0.9 percent of all play; flattening the policy there, tick by tick or with the draw held 1 s or 3 s, took no ride of 67 to the end room and costs rides; by the track the widening arms got round the first turn on 3 of 50 lip rides against 0 of 47 (p 0.13, R633).
  - *Real time* (R632, `rt/`): the same weights on the real-time fleet at 10 Hz, 72 bodies, 25 minutes: latency 30 ms median, 32 ms at the 95th percentile, 0.007 percent late decisions; the landing 12.5, the room 3.67, the slide 0.77 visits a body-hour, as in lock-step.
  - *The count* (by the track, R633): 559 rides today, 433 to the lip of the steep straight, 26 round the first turn, 2 to the end room (both in the first two tests), 1 star, not kept.
- **A fleet fault fixed.** A game that timed out on a restart killed its process (T2 today at minute 46, B0 on 11-15): `boot` retried only bridge errors. It now retries a timeout, and scheduled restarts are staggered by shard (`couch/adapter/fleet.py`).

**Disk on 11-16 at 11:15**: 165 GB written in `runs/lab/H2-prog/20261116` (three tests of nine processes at 34 GB each, three half tests, the real-time run, two state banks); 1.3 TB free. Each test peaked at 72-76 GB of the 96 GB pool with 24 bodies a process.

**The direction (D075, 11-14 night; the owner's words: "what are we even trying to do with R602? feels like still a
drift / we want to beat sm64 and get all stars").** The work on the pound's timing (R603-R606) and the planned repeat of
R602 tuned sub-steps of the one star the agent already has, inside the practice routine. They stop. The next work is the
network's own learner, judged by what the network alone does: `--plan off`, the policy's own samples, no search, no
practice routine, no draws.

- **What every star needs and the architecture lacks, in the order it blocks** (my reading of the record, given to the
  owner on 11-14):
  1. *The network does not get better from its own play.* The policy's deep head is held to the 11-11 start network,
     the trunk is cut off from the policy's loss, and the one layer outcomes can move has 4 percent of the deep head's
     range (R587); in the runs of 11-12 to 11-14 even that was frozen. What learned at play (the value head, the world
     model, a side net for one stick choice) reaches play only through search or the practice routine.
  2. *Search cannot stand in for it*: 64 random 3-s pad sequences through a world model that is weak on buttons (R606;
     re-measured against real frames on 11-16, a two-way test tells Z pressed from not at 0.54-0.55, A at 0.62, B at 0.58-0.59,
     a held stick at 0.78-0.92: `runs/lab/H3-review/20261116/out/z_effect8.json`; R606's '1-6 percent' is a squared ratio of
     the imagined Z effect to the whole change of the state, not a share of what a pad does).
  3. *Nothing takes it somewhere new*: 6,931 course body-hours, never within 1,500 units of the summit; 76 percent of
     visits end in a death, 94 percent of those at the Chomp (R561). The teacher graded the commute to the post.
  4. *It has no outcome of its own between stars*: stars, coins, deaths, health. The state holds the events between
     (a pound under way 0.93, the pounds counted 0.93-0.99, the Chomp free 1.00) and nothing uses them.
  The practice routine stands in for all four: it picks where to try, what to try and when to restart.
  **Status 11-15** (the owner's list of that day has seven: 1 outcomes do not change the policy, 2 the purpose lives in
  Python, 3 no signal of its own toward what it has not done, 4 it does not know what its buttons do, 5 eyes, 6 hands,
  7 other players): 1 is answered for the network alone through its fast layer (R613, R614; the deep head, the trunk and
  the learning process are untouched); 2 was tried as a copied intent and failed its gate (R611); 3 has a first drive that
  moves the body and finds nothing new for the lineage (R617, R618) and is still what binds; 4 was read as a closed-form
  button model and missed its gate by a hair, a weak model (R616); 5 to 7 untouched.
- **Where the network alone stands (R607).** No star in 411 body-hours. In six frozen runs of the 11-11 start network
  (141 body-hours alone, 105 with search): lives entering the course 13.55 per body-hour alone against 20.47, lives
  within 300 units of the post 6.86 against 13.78, lives standing on its top 0.311 against 0.651, pound landings 0.071
  against 0.239, no life with three. The commute is in the policy; what happens on the post is not.
- **What has been tried for this and why it fell short** (grep before proposing): the policy's linear layer fitted to
  the star lives' pads carries to a left-out star life (+0.12 nats with 4 lives, +0.30 with 16, not flattened: R573,
  R581) and does not land on the act (P(Z in the air above the post) 0.232 to 0.240; no pound in play, R572): what
  star lives share on rows they share with other play is the still stick and the camera, not the press. Weighted
  cloning by a weak advantage cloned pads that fell as fast as pads that crossed (10-04). Fitting the policy to
  search's implied choices changed nothing on the route and cemented standing (R595). Credit from the agent's own
  counters reaches the bodies it was given and not others (R562).

**The teacher used sparingly, distilled into a read (R621-R622, 11-15 night; `runs/lab/H1-save/20261115/teach` and `run`; plan,
gates and predictions written first: `teach/plan.json`, `run/prediction.json`).** The owner's direction that evening: use the
teacher, but smartly, so that the same code serves later games, simulators and robots; LLMs are strong priors and cost money.

- **The interface, the same for any game.** (1) Goal, one call: the teacher names the goal with the fewest and easiest remaining
  steps for this player, from moments of its own play drawn evenly over clusters of its own state, and writes observable
  milestones (asked by where the agent spends time, it named the BoB summit; asked this way, the slide). (2) Labels, in rounds,
  on recorded play only: 96 frames a call (two to four stretches of one life in time order plus 4 fixed anchors), milestone
  and progress per frame, about 136 tokens a labelled frame. (3) What gets asked is chosen by the agent's own state and its own
  taught read, never by telemetry: round 1 by coverage of its state cells, then the read's highest moments, then one stretch per
  cluster of the read's top 2 percent from the member least like anything labelled, then stretches running on after the read's
  top. (4) A closed-form ridge read of the trunk state (milestone index with equal weight per level, progress demeaned within
  each stretch); `--credit-read` pays its 3-s change to `Credit` in place of the old sense's. The teacher is never called at play.
- **What the rounds found** (R621, 1,128,206 tokens in 87 calls): the agent's own novelty, its state cells and its eyes' features
  do not mark the slide's room as rare, though its state separates the room linearly (0.994 held out); each round moved the
  labels one milestone (door at round 2, room at round 3, the slide life at round 4); read v6 orders lobby 5.5 < stairs 6.8 <
  upper floor 7.3 < door 7.2-7.8 < room 8.4 < slide 10.6, rises across the window warp, and reads courses low. Gates failed as
  written: the slide's door above Whomp's door 0.63, the 'balcony' mask 0.44. The learner's step on it predicts held-out
  processes 9 of 9.
- **At play** (R622: R learner on the read, O learner on the old sense, F frozen twin; 185, 236 and 184 body-hours; R2 and F1 cut at
  minute 55 by the pool's OOM kill): room lives 3, 6 and 2; door lives 18, 9 and 13; slide entries 1, 1, 0; no star. R left the
  courses (BoB 7.3 against 17.2 per body-hour), stood more (still 0.57 against 0.45) and looked around (C-up 0.29 against 0.20).
  R's slide visit stood 583 s on the slide's flat start and fell off 23 s into the descent.
- **What binds.** Views: first-person frames read 0.8 SD above other views of the same place, and camera buttons are 42 percent
  of the step (still-stick invariance pairs did not change it). The descent: one labelled slide life gives the read no slope
  down the slide. The room: 3-6 lives in about 200 body-hours.
- Memory: nine processes with learners and recording overran the 96 GiB pool once (peak 93.8 GB). Use six processes, or 24 bodies.

**The lineage's game save (R619, 11-15 evening; `runs/lab/H1-save/20261115`; predictions and odds written first, `test/prediction.json`).**

- **What was missing.** Every run since 11-11 booted each body into a fresh `sims/sim<i>` with no save, so file A was new: 0 stars,
  the castle's 1-star doors shut, Bob-omb Battlefield the only course. A body that took the star kept it in its own folder until
  its run ended (R614 lrn_b body 3 and lrn_c body 30 then walked into Whomp's Fortress 7 times). The final bar asks for "a game save
  that persists"; D057 lets a run start from saves that hold the lineage's stars, and first-star claims stay on blank saves.
- **What is built.** `--lineage <file>` (`scripts/one.py`; `merge_saves` in `couch/adapter/fleet.py`): before the games boot the
  lineage save is merged into each body's save, and at each `--save-every` and at the end every body's save is merged back. The
  merge is a union of file A (star and cannon bits OR, flags OR without the lost-cap bits, coin scores max, checksum recomputed,
  both copies). The game reads its save once at boot, so a star one body takes reaches the others at the next run. The lineage
  save is `runs/core/saves/lineage/sm64_save_file.bin` (1 star, BoB star 6), seeded from the save R614 lrn_b body 3 earned alone;
  `seed_sm64_save_file.bin` beside it is that seed, read-only. Its test merges bytes the game itself wrote and fails under three
  injected faults. Merge into a copy, never into `runs/core/saves/o8` in place. Nothing in the network reads the save; the HUD
  star count is the agent's own sense of it.
- **At play** (R619: 55 minutes, net_learn_2h.pt frozen alone, one process of each arm on each card; lineage 152.8 body-hours,
  blank 109.1): Whomp's Fortress **352 entries (2.30 per body-hour; 2.59, 2.53, 1.72 by card), 9.1 percent of play, 6.3 percent
  of lives, against 0**; the slide 0 entries (two bodies of L0 walked into its room for 45 s and jumped 203 and 236 units from the
  window's warp); every body of both arms reaches the balcony; **no new star**; BoB entries 28.8 against 30.9 per body-hour, lives
  within 300 units of the post 20.6 against 23.1. In the fortress 163 visits end in a fall, 154 are cut by the lost-restart, the
  highest ground stood is 1,316 (median 256, the start platform; none above 1,400), each entry spends a median 25 s frozen in the
  entry dialog, and first-person view is 22.6 percent of the ticks. Every prediction held, my 0.15 for anything new included.
  This is R432 and R561 again: the o8 holders had the access, and their 88 visits fell off the same platform.
- **Why nothing new followed.** The progress sense pays entering any course (grounds 0.44, castle 2.3-3.3, BoB 5.65, the fortress
  5.14) and is flat inside one (r -0.10 with height in the fortress); in the castle it reads the slide's room 2.01 and its door
  2.39, below the lobby floor 2.32 and the painting rooms 3.0-3.3. A learner climbing it pushes bodies away from the slide.
- **What the game does to a body holding only BoB star 6** (the decompilation, for predictions only): it boots onto the grounds
  with the HUD at 1 and no intro; the BoB star select loads act 1 either way; retaking the Chomp star plays its dance and pays
  nothing (the HUD stays 1), so the agent's star outcome now fires only for a star new to the lineage; a 1-star door opens only to
  a body walking into it and plays its unlock once per boot; each fortress entry freezes the world in a 4-page dialog until four
  A or B presses; the slide is entered by jumping into a window recess 154 units above the floor of the room behind the balcony's
  1-star door, it has no enemies, a fall from it drops Mario into the main hall with no life lost, and its first star is in a
  yellow box on a block in the end room that breaks when Mario jumps into it. King Whomp is at (0, 3584, 0), +3,328 above the
  fortress start and 5,740 away.
- **The first entry into a level new to the lineage, and the lost-restart is not what blocks it** (R620, 55 minutes, all on the
  lineage save, rule on 130.9 body-hours against off 139.1, `lost/prediction.json` written first). Body 21 of on2 (the rule on)
  walked through the balcony's 1-star door, across the room, jumped into the window and rode the slide from y 6,144 to about -880
  in 33 s, two thirds of the drop to the end room, then fell off its side (the void returns Mario to the main hall, no life
  lost); its progress sense read 5.72 there. With the rule off (`--lost-s 1e9`) bodies stay 5.6 times as long in the slide's
  room and none jumps into the window; the fortress becomes a quarter of play (83 percent of its visits end in a fall, highest
  ground 1,399) and BoB entries fall 37 percent. Over all lineage play, 422.8 body-hours: 20 visits to the slide's room (0.047
  per body-hour, in 7 lives), 1 window entry, no new star. Sheets: `test/sheet_L0_body24_slide_room.png` (a visit to the room,
  cut by the lost-restart), `smoke_wf_body1.png` (an entry into the fortress, its star select and its dialog).
- **The frozen read of net_learn_2h.pt** (the blank arm; owed since R614): lives within 300 units of the post 23.1 per body-hour
  (the learners' second hour 23.6), on the top 1.34 (1.0), pound landings 0.43 (0.41), no star in 109.1 body-hours: the learner's
  gain holds frozen. B0 died at minute 23 when a game failed to restart and its shard timed out (19.1 body-hours).

**A drive of its own (R616-R618, 11-15 afternoon; `runs/lab/G1-policy/20261115/drive`; every bar, prediction and odds
written before its read; the brief's rule: judge by ground and game events new to the lineage, the network alone).**

- **The drive.** U(x) = log of x'(S/n + 0.3 I)^-1 x: x the standardised trunk state, S the state sums `Credit` already
  keeps and inverts. It says how little the lineage's own play has seen of states like this one. A decision's outcome is
  U 3 s later less U now (0 when the window holds a sensed death or a star), and the step is `Credit`'s closed form.
  No new network, no gradient descent, no teacher, nothing that names a level, a star or a game. (The lead was the
  disagreement of a button model fitted on independent halves; in expectation that is this form weighted by how
  undecided the policy is, and it ranks with U at 0.77.)
- **Offline it passed** (R617; 379 body-hours of the stepped policy's own play, five folds): U ranks decisions on the
  rarest 1 percent of ground above the commonest half at 0.80-0.86; the camera carries 14-16 percent of its step (a
  camera button with a still stick is paid a tenth of a moving stick); the pads it raises end 3 s and 10 s later in
  rarer cells, also where they part from the walk to the post, with height ignored and on the ground; its top quarter
  dies less within 10 s than its bottom quarter (0.86). A leak found and left in: windows that end in a death
  animation are paid (5 percent of all positive pay).
- **At play, one frozen step** (R618; twin, drive alone, drive mixed half and half with today's outcome; RMS 0.5; one
  process of each arm on each card): lives standing on rare or new ground **467 against 200** (22.4 percent of lives
  against 7.1; by card 159, 148, 160 against 76, 66, 58; p 8e-24), lives on ground with no reference tick 56 against 12.
  **Where that is**: water 311 lives against 106 (bodies swim under the moat until they drown), the castle grounds dry
  137 against 61 (wall corners), the course 87 against 37 (grass slopes, highest 1,474), inside the castle 24 against
  16. **Nothing new for the lineage**: above 1,200 on the mountain 11 course lives against 5, above 1,600 none in any
  arm, no new level, no new action, no star (the twin took one). **Its price**: course entries 15.1 per body-hour
  against 24.6, lives within 300 units of the post 41.6 percent against 46.0, the stick still on 0.395 of ticks against
  0.307, less net travel. Not the camera: C-up 0.096 against 0.081.
- **The mix** keeps the commute (51.5 percent of lives within 300 units of the post against 46.0) and misses the bar:
  rare or new ground 1.27 times the twin per body-hour (bar 1.3; p 0.29), 1.40 per life (p 0.0002), above the twin on
  each card.
- **What a frozen step cannot show** (offline on the drive arm's own recording): adding its first 47 body-hours to the
  sums removes 29 percent of U's lead over common ground for the water, 25 for the grounds' corners and 6 for the
  course's rare ground, whose lead is 2.4 times larger. Pooled play would use up the near ground first. Not played.
- **A button model in closed form missed its gate by a hair and is weak** (R616): R606's two-way test on in-air Z
  presses 0.6999 against 0.70 (the deep world model 0.58); the stick 0.56-0.57, A 0.59; 6-13 percent of the change's
  size. Its read through a linear head is `Credit`'s step for that head. Not built.
- **Today's learner narrows play** (R614 read with `drive/read_play.py`): rare or new ground in 6.3 percent of lives
  against its twin's 9.8.
- Nothing was added to the loop. Checkpoints: `drive/net_drive.pt`, `net_mix.pt`, `net_own.pt` (a second step of
  today's outcome, not played), `drive_M.pt` (the inverse the drive reads).

**The policy's own learner (R611-R613, 11-15 morning; `runs/lab/G1-policy/20261115/learner` and `intent`; every bar and
odds written before its read).** The question: can what followed the policy's own pads change the policy, both ways, and
does the network alone then go further?

- **The learner.** A decision is a tick at which the policy drew a new pad (a quarter of ticks when it plays alone). Its
  outcome: coins (0.1), a star (50) and a sensed death (-1) in the next 3 s, plus the change of the network's own
  progress sense across them (`--pw`; the head the teacher taught and search climbs). The credit of a decision is that
  outcome less a linear baseline of its state, on the pad drawn less the policy's probabilities: it raises and lowers,
  on every decision. Pooled over all bodies and divided by the states' covariance (ridge 0.3) it is one closed-form
  step of the policy's fast layer. No gradient descent, no teacher, no telemetry, no search.
- **At play, one step, alone** (R613: 55 minutes, three arms of 64 bodies, same session, `--plan off`): lives that come
  within 300 units of the post **13.86 per body-hour against 8.19** for the first copy alone (1.69 times, 1.54-1.86;
  over bodies p under 0.00001; my odds for a gain were 0.5); course entries 24.97 against 14.78; lives standing on the
  top 0.448 against 0.296 (40 against 27; p 0.06 by counts, 0.037 over bodies).
- **The learner at play, two hours, against its frozen twin** (R614: three processes learning as one, 286.6 and 290.4
  body-hours, same session; the pool seeded with the stepped policy's own 89 body-hours of R613). Every prediction held:
  in the second hour **23.62 lives per body-hour come within 300 units of the post against 14.16** (p 1.6e-30 over 96
  bodies an arm), and this time per life: **65.6 percent of lives arrive against 46.8**, in 41 s against 56. The ratio
  grows by half hour (1.67, 1.71, 1.78, 1.89). **On the post too**: 4.5 percent of arrivals stand on the top against 3.0
  (p 0.0001), lives on the top 0.998 a body-hour against 0.417, **pound landings 118 against 36**, lives with three 3
  against 0, and **two stars by the network alone, the twin none** (both checked against telemetry; 180 s and 1,167 s
  after the third pound, by hopping under the star). Coins 29.3 per hour of life against 18.2, deaths 24.4 against 19.5.
  Button and still-stick rates stay the twin's: the change is by place.
- **What that test is and is not.** Most of the lead was there in the first half hour, when the layer was mostly the
  seed: that is the second step, the round the copy never had. The two hours of play added to it steadily (the share of
  lives arriving 61.3 to 65.6 percent, landings 54 to 64 an hour, the layer's RMS 0.3 to 0.63). The rates are the
  learners' while they learn; by the charter a point of a learning curve is a frozen checkpoint, and the frozen read of
  `learner/net_learn_2h.pt` (the checkpoint plus the layer they ended with) is not made.
- **Per life, after the first step alone, which the per-hour counts hide:** 46 percent of its lives arrive at the post area against 43, in 57.7 s
  from the life's start at the median against 84.1 s, and it spends 113 s per body-hour within 300 units of the post
  against 42. **After arriving nothing differs**: 24 s more of life against 26, a death in 83 percent against 83, the
  top in 3.3 percent against 3.4, pound landings 6 against 8, no life with three, no star. It dies 1.7 times as often
  per hour of life because it is at the Chomp more. It learned what the progress sense pays, which is getting there.
- **Twice the step is too much** (step10, RMS 1.0): the same course entries, 10.34 near-post lives a body-hour, 34.5
  percent of lives arriving, top lives 0.202, 2 landings, coins 12.5 per hour of life against 15.1.
- **A second step is there** (offline on the test's own recordings, `round2.py`): on the stepped policy's play the first
  step predicts almost nothing more (0.005-0.009; on new play of the first copy 0.051-0.052), and a new step from one
  of its processes predicts the other at 0.029-0.030 (z 9.0, 13.6; the first copy's own at that size 0.035), in a new
  direction (cosine with the first 0.06). The copy made in rounds had no second round (R610). Not played: the session's
  cap was one test.
- **Offline first** (R612): on a process it never saw, the step's predicted advantage of the drawn pad correlates with
  the realised one at 0.035-0.050, above zero by 4.9 to 28 standard errors in 8 of 8 folds; crediting another
  decision's outcome gives nothing; the pads it raises end 64-89 units nearer the post in 3 s. One bar of three failed
  as written (it compared raw outcomes between quarters, which compares places). The step is the progress sense:
  deaths and coins add nothing readable. 61 percent of it is the stick, 15 the A button, 20 the camera buttons (a view
  the progress sense rates higher is part of it).
- **In the loop** (`couch/agent/one.py` `Credit`, `scripts/one.py --credit`): statistics are kept as the bodies play,
  pooled across processes through a shared folder, and the fast layer is written every two minutes. From the same
  statistics it reproduces the tested step to 4 parts in a million; its pairing test fails under an injected
  off-by-one; a 3-minute smoke credited 12,800 decisions a minute at unchanged speed. **Measured at play in R614 and
  kept.** It never receives a star and, on the usual path, no death: it keeps 50 ticks of decisions (horizon 30 + late 20,
  `couch/agent/one.py:1801`) and drops a pay dated before them, while a star is reported at least 304 ticks after the tick it is
  dated to and a death at least 63 (`runs/lab/H3-review/20261116/out/redteam/audits_verified.txt`, R634). It runs only with `--frozen 1`. The old rule (`confirm`, `--pi`) is still in the learning process and writes
  the same layer: it is what to delete before the learner runs there, and that surgery is not done.
- **An intent that lasts 3 s, learned as a copy, failed its gate and was not built** (R611): 64 codes chosen by a head
  and read by the policy, fitted by exact marginal likelihood to the system's pads, explain a held-out process 0.092
  and 0.096 nats a decision better than one code (bar 0.10). The trunk state already holds the multi-second structure
  of those pads (a 3-s stick hold is predicted at 0.32-0.36 by the plain copy); the codes that form are leanings.
- Checkpoints: `learner/net_step_e0.5.pt` (the first copy plus the step), `net_step_e1.0.pt`; statistics `credit0.pt`
  (485 body-hours), `credit0_s05.pt` (the stepped policy's 89), `whiten.pt` (the state's scaling, which pooled processes share).

**The copy (R608-R610, 11-14 night and 11-15; `runs/lab/G1-policy/20261115/alone`).** The policy's deep head and fast
layer fitted to every pad the system pressed in 268 body-hours (`net_fit_free.pt`, KL 0.25 from the start network).

- Alone it gained the commute once (course entries 15.20 against 12.72 per body-hour, near-post lives 8.28 against
  6.63, over bodies p under 0.0001) and nothing on the post (landings 14 against 8, p 0.15): the post is not in the
  pads. It stands more (still stick 0.40 of ticks against 0.27).
- A second copy from the play of the system built on the first did not rise again (14.58 against 14.02, p 0.059;
  top lives 39 against 57) and moved a tenth as far (`net_fit_r2.pt`). No third round.
- **The first stars the network alone ever took**, one in each arm of R610: hopping and pounding beside the star until
  it touched it, 340 s and 718 s after the third pound. 2 in 365 body-hours of the copies alone: a first, not a rate.
- The system with the first copy as its policy took the star after a release less often (3 of 38 against 11 of 36,
  another day): do not make a copy the system's policy without settling this.
- The fit as written first (rows drawn by surprise, KL held at 0.10) failed its gate; the plain copy passed a second
  look (R608). `sys/B_*` is two runs mixed and is read by nothing.

**The last work of 11-14 (R603-R606; offline on the recordings of R596 and R598, no run; scripts and outputs in
`runs/lab/G1-policy/20261114/every`, the corrected reads in `every/aligned`).** The question: should every practice try,
button moves as well as sticks, be chosen by the learned value of held choices? Bars and odds were written before each fit
or roll (`gate_prediction.json`, `press_prediction.json`, `wm_prediction.json`).

- **A fault of mine in R603 and R604, fixed (R605).** `scripts/one.py` writes telemetry after the tick's pad has been
  applied, so `telem[t]` is what the network sees at tick t+1. I had placed chunk starts by `telem[t]`. Both verdicts
  stand, the numbers below are the corrected ones, and two claims fell: 'A in the first chunk lands 16 percent' and
  'practice's schedules hide what one pad does'. Any read that pairs a tick's telemetry with that tick's state or pad is
  one tick off; `every/aligned/tops.py` has the pairing. It matters for reads at the scale of a tick, not for
  distances over 3 s.
- **The value of the next 3 s of pads does not rank the post-top tries that landed a pound: 0.51** (interval 0.45-0.57;
  the bar was 0.65; R603). A net on (trunk state, the pads of the next 3 s) fitted on every remembered 3-s window (1.24
  million) to the pay during it plus the change across it of the 0.99-expectile value, the target of R600. A try: a
  chunk start at which the body, as the state sees it, stands on the post top before a release (1,346 in four wander
  processes, 337 with a pound landing in the next 3 s), each read by a fit on the other three processes.
- **Nor does a value of one chunk's pad, read at the Z press: 0.52** (0.45-0.58; R604). A net on (trunk state, that
  chunk's pad) fitted on every remembered chunk of seven processes (2.88 million) to the outcome over the next 3 s at the
  0.9997 horizon, scored as 'Z now against not' at the 603 new Z presses near the top (130 followed by a landing). Over
  every chunk start over the top with no pound under way it tells in the air from on the ground at 0.46.
- **Nothing is built and no run was made.** The three-arm test was not asked for.
- **The chooser it would replace holds nothing.** The head `q` has an all-zero last layer in `net_refit.pt`, so practice
  draws its move from the teacher-distilled prior and the floors alone. At the post top that draw picks A then Z for 32
  percent of tries.
- **Which move matters some; when Z comes matters more.** 767 of the 1,346 windows hold A with or then Z and 37 percent
  of them land; the others 10 percent: a perfect pick of the move buys 1.5 times the landings. Of 603 new Z presses
  within 1.5 s of standing on the top, the 80 made with the body in the air over the top land 85 percent, the 277 made
  on the ground 22 percent (40 when A goes down in the same chunk), the 246 off the top none.
- **The state and the recorded play hold what the press needs.** A linear read of the state tells one or more pounds
  from none at 0.93-0.99 and in the air from standing over the top at 0.94. Over the top a landing follows 61 percent
  of the chunks in the air with Z down and 12 percent of those with Z up; on the ground 17 and 18. A ridge read of
  [state, Z, Z x state] fitted with the true label on the 1,480 chunk starts over the top ranks 'Z now' in the air above
  on the ground at 0.80. The one-chunk learner spread over all 3.15 million chunks reads 0.51-0.56 with the same true
  label: about 1,100 chunks carry the contrast, and it does not find them.
- **The agent's own value is blind there at 33 s and sees the pound at 5.5 minutes.** At 0.997 a tick the optimistic
  value reads 0.09-0.11 on the post top (a star is 50) and its change separates landed from not at 0.55. At 0.9997 it
  reads 0.43, 1.31 and 3.01 after no, one and two pounds and its change separates them at 0.62; the fitted value of the
  3-s pads 0.52 (eight ways of fitting: 0.47-0.53). With seven processes' memory instead of three: 0.67 and 0.56.
- **The longer horizon loses the walk.** The wander try's direction, the same code and the same 39 held runs after a
  release: 0.33 at 0.997 (sticks it ranks in its top quarter end 510 units nearer the star, bottom quarter 21) and
  -0.05 at 0.9997 (7 and 78). One optimistic value at one horizon cannot serve the pound and the walk: leave
  `--wander 2` at 0.997.
- **The world model leans the right way about Z over the post top, weakly, and not elsewhere (R606).** From the real
  state at a chunk in the air, the imagined state 1.5 s on with the pads really pressed is nearer the real one than the
  imagined state with Z up in 0.71 of 265 pressed chunks over the top (0.67-0.75; bar 0.70) and in 0.58 of 24,920
  anywhere in the course (a world model that ignores Z gives 0.5; in play a Z pressed in the air starts a pound 87
  percent of the time). Its imagined effect of Z is 1-6 percent of the real change of the state. Through a linear read
  of 'a pound is under way' (0.93 on real states), the imagined rise with Z down ranks chunks in the air above chunks on
  the ground at 0.81 over the top and 0.62 in the course, and is 0.22 where the real rate is 0.87. The 5.5-minute value
  on the imagined state 3 s after a press does not rank the presses a landing follows (0.49-0.52; on the real state
  0.66), but the difference between two imagined futures from the same state, Z down against Z up, does at 0.58-0.65.
- **With the fix of R601 the world model improves at play.** Error against 'nothing changes' at 1.5 s and 3 s on in-air
  Z presses: 0.57 and 0.46 before any play, 0.52-0.54 and 0.40-0.43 for the models two processes of the fixed loop ended
  with (R602). In the recordings of R596 and R598 it did not (0.59-0.61 and 0.49-0.52), and wander/wander0 ended its
  hour on a round fitted on star-holding lives alone: 1.03 and 1.02, worse than no model.
- **Nothing the agent has ranks a landed try well**: search's own score of the pads really pressed 0.62; the
  teacher-taught progress sense on the real states 3 s later 0.70 (imagined 0.56); the true label read linearly from
  state and 3 s of pads on 1,000 windows 0.60.

**The last test of 11-14 (R600-R602).**

- **The wander try's direction learned from the agent's own held runs** (`--wander 2`): each round a value of held sticks is
  fitted to the pay during each remembered held run plus the change across it of a value tilted to the agent's best lives
  (the 0.99 expectile, kept beside the 0.9 value search reads), and the try takes its direction from it, mixed half and half
  with the uniform draw. Offline on processes it never saw, the sticks it ranks high after a release end 436-577 units
  nearer the star and the ones it ranks low 14 and -35 (0.43 and 0.45 on 39 runs, R600).
- **Its first hour of play, against the uniform draw** (R602, 64.3 and 73.1 body-hours, same session): **stars 6 against 2**
  (p 0.11), releases 11 against 6, the star 50-170 s after the release (median 82) against 75 and 95 s; course entries 33.0
  against 33.7 per body-hour, post tops 8.33 against 7.13, coins 44.2 against 44.2 per hour of life. A first read in its
  favour, not a result.
- **A fault since R590, fixed (R601)**: the memory's rounds were fitted one layer at a time, so after a process's first
  star some rounds replaced the shared world model and value with a fit on star-holding lives alone. With the fix both
  wander arms keep the route (course entries 33.0-33.7 against 34.2-34.8 in today's arms without a wander try, coins 44.2
  against 39-41): the price reported for the wander try in R596 and R598 was mostly this fault.
- **Stars today**: 16 in 271 body-hours with a wander try (R596, R598, R602), 3 in 135 without. It is still the same star.

**The last work of 11-14 (R596-R599; the owner's direction D074: skills learned into the network, not random draws).**

- **A wander try (`--wander 1`: a practice try that holds one full stick direction drawn at random for 3 s) makes the taking
  fast, and it is the routine's draw, not a learned choice.** Two paired hours against control, 133.5 and 134.8 body-hours
  (R596, R598): stars 8 against 3 (5 against 1, then 3 against 2; as counts p 0.11), 8 of 16 releases against 3 of 20 became
  stars (p 0.028), and every wander star came 25-349 s after its release (median 87) against 489-922 s. Its price: course
  entries 31.0 against 34.5 per body-hour, post tops 5.5 against 7.2, coins 34.9 against 39.1 per hour of life.
- **The network did not learn the walk from those hours** (R597): refit on their memories, value and world model make an
  imagined run from the post worth +0.32 to +0.37 over standing (+0.06 before), but the stick really used ranks 9th of 16
  whether a run went toward the star or away.
- **The offline gate for a learned 'go and take what pays' skill failed in its simple forms, and shows where the knowledge
  is** (R599):
  - the network is given less than its eyes hold: a yellow thing of 3-15 pixels (a far coin, the far star) is found 83
    percent of the time from the eyes' full patch and 43 percent from the 64 principal components the network gets;
  - a detector learned from the agent's own pickups (457-930 coins) reads that a pickup is coming and does not find the
    thing, on either input: it learns the places coins are in;
  - **the state holds which way the star is**: from (trunk state, held stick) a small net predicts where a 3-s run ends
    relative to the star on a process it never saw at 0.919 (0.84 without the stick; near the post 0.57 against 0.21);
  - **the state knows it has freed the Chomp**: by the post, AUC 1.000 at any time since the release;
  - in the agent's own terms the choice was not learnable with the 0.9 value (0.22 percent of 13,281 held runs carry any
    own-outcome signal: the value reads 0.01-0.03 at the post), **and is with a value tilted to its best lives** (R600: the
    0.99 expectile reads 0.3-1.4 by the post after a release against 0.1 before; the sticks a net ranks high from the agent's
    own held runs end 436-577 units nearer the star on processes it never saw, the ones it ranks low 14 and -35; 39 runs).
- **With the value learning at play, 11 of 20 released bodies in the two control arms came within 600 units of the star**
  (4 of 26 last night without it; different sessions, not a controlled comparison), and **the lost-restart ended 8 of those
  11**, two while the value read 11 and 25.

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

- **First now (11-16 night, R635): no outcome tried keeps field_v4's door while turning the field right at the lip, and the agent's own
  check before play cannot certify a refit at the wall.** The 10-s credit on the 3-s stick turns the field right at the lip on 186 of 212
  held-out lip rides and ranks landing moments that reach the room worse than field_v4 in every process (0.686 against 0.731); the 10-s
  value change keeps the door and leaves the field undecided at the lip (mean tilt -0.01), and it failed only on checks the reviews
  faulted (R636), so its fail says nothing against the 10-s window. The agent's own 10-s credit,
  the one check allowed to become the check before play, is three quarters castle and prefers field_v4 to field_v2, which got round the
  first turn 13 of 84 against 0 of 47; at the fortress it pays the fall (the lit death animation reads high). Both refits failed Step 1
  (`runs/lab/H4-refit/20261116/conclusion.md`); Steps 2-4 were not played.
- **(11-16 evening, after the review R633-R634) the field's own refits unlearned the slide's first turn, and nothing reads a
  refit against the last one before it plays.** Per lip ride, round the first turn: field_v2 13 of 84, field_v3 3 of 152, field_v4 alone
  0 of 47 (in one session v2 4 of 25 against v3 3 of 127, p 0.014). The outcome the field regresses on, the 3-s change of the look-ahead
  value held through dark frames, pays steering left on the steep straight (-0.20) and from the lip to the turn (-0.14): a faller's
  screen goes dark 1-2 s after the lip, freezing its value, and it leaves the level 4-5 s after, past the window. The agent's own 10-s
  credit tells who gets round at 0.95. Past the first turn the third stops all but one rider, and the teacher never graded the turns
  (none of its 437 frames from the lip to past the third turn). The earlier line here ('every try fails alike', 2 passes in 559) was
  read with `rides.py`, which is blind past the top of the straight.
- **(11-16 morning) the second star is a first, not a rate, and a star is lost when the body does not save.** One star in 708
  body-hours of field arms; the body that took the star spent 200 s on the slide's flat start and 748 s in the end room first. Three
  rounds of its own play mended the field at the door and the window (R626, R627) and, unseen until the review, unlearned the first
  turn (R633). The game writes a star to its save only when the player picks 'Save & Continue'; the
  lineage's save is merged from those files, so an unsaved star is gone at the next boot (the hourly restart, or the run's end).
- **The read does not know the slide's start or its end room** (14 labelled slide frames; R622's and today's ten slide visits are
  unlabelled), and the teacher's labels are spent where the agent already goes (353 of 7,824 frames past the lobby).
- **Credit's 3-s step and search are both too weak to act on a taught read** (R624): the step ranks what led to the room at
  0.49-0.53; search's candidates are the policy's habits. The field is the first learner here whose held-out read is large (0.62).
- **First now: no outcome signal past what the teacher graded** (number 3 of the list of 11-15). The learner moves the
  policy wherever 3 s of its own senses speak (R612-R614): that is the commute and, from the second step on, the post.
  After a release and for every other star the progress sense says nothing or points back, and stars are too rare to credit.
  Checked on 11-15 (R615): no body went toward the summit in R614, the teacher's summit ratings of 11-11 are flat (26-32 at
  every distance), and a pretrained image-and-text model's similarity to the star's sentence rises toward the Chomp, not the summit.
- **The drive it now has is 3 s deep and cannot tell a dead end** (R618). Paid its own uncertainty, the network alone
  leaves the worn ground three times as often per life and goes to the nearest unworn ground: the moat's water, wall
  corners, grass slopes. The far unworn ground (the mountain: U's lead there is 2.4 times the water's) is a minute past
  the Chomp, beyond a 3-s outcome. Pooled play would use up the near ground (29 percent of the water's lead per 47
  body-hours, offline); whether the frontier then moves outward is not measured.
- **The pound on the post top is decided by when Z is pressed, and nothing learned times it** (R603-R606). A Z pressed
  in the air over the top lands 85 percent, on the ground 22. The state tells which it is (0.94) and the recorded play
  shows the contrast (61 against 12 percent), but practice fixes Z's timing up to 3 s ahead; two values of held choices
  fitted on today's recorded play miss it (0.51, 0.52), the head `q` that should rank moves is all zeros, and the world
  model that search would need imagines a few percent of what Z does.
- **Movement at the frontier, and no learned way to make it.** The practice routine explores with button schedules and a
  still stick; it stamped standing into the policy, the goal head and the world model's coverage. Given held runs by a
  random draw, released bodies take the star (R596), so the walk was the missing play; but nothing the network learned
  chooses that walk (R597), and a draw is not a skill (D074).
- **The value's reach.** It is right within about 1,000 units of the star and 0 beyond; it grows outward only when a life that
  takes the star gets there faster than the last ones.
- **The lost-restart** reads the teacher's sense and ends released bodies in 91-355 s.
- **The teacher's sense is still the only engine to the post** (R586: without it in search post tops fall 55 percent) and the
  only thing search prefers after a release, where it prefers standing (+0.03 of a +0.03 score gap, R587).
- **The policy now learns from its own play, and the system is still ahead on the post** (R614): alone with the learner
  1.0 lives on the top and 0.41 pound landings a body-hour and 2 stars in 287, against the system's 2.2-2.5, 2.0-2.4 and
  about 0.04 stars a body-hour. Whether more of its own play closes that is not known; the curve was still rising at two hours.

## How to run

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (244 pass, 1 skipped on 11-16; one adapter test, closing a game, failed once in a full run and passes alone). After any change to the loss, a
  three-minute learning smoke first; after any change to the loop, a three-minute smoke on the exact command.
- **Launch through `capped`** (the machine rule from 11-14: every heavy job shares one 96 GiB pool, `runs.slice`, so a
  run that outgrows it is killed alone and ssh stays up): `nohup capped --name <label> ~/venvs/gpu/bin/python
  scripts/one.py ... > <log> 2>&1 &`, as one plain command (after `cd x && ... &` the `$!` is a wrapper shell, not
  `capped`). The log's first line names the unit; its last lines give the result and the memory peak. Checked on 11-14
  with two frozen smokes of 8 bodies (`runs/lab/F1-hands/20261114/capped_smoke_a`, `_b`): 4.7 GB peak each.
- **Memory and disk first.** `free -g`, `systemctl --user show runs.slice -p MemoryCurrent` and `df -h /` before every
  launch; the run's own `--mem-floor` guard reads the whole box, not the pool. A frozen arm of 32 bodies takes 6 GB of
  memory and writes 4-7 GB; with the memory and learning at play (`--way 1 --wm-steps --val-steps`) a process peaked at
  9-15 GB of memory on 11-14 afternoon (set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). 1.9 TB free on 11-14 at
  19:15, after the cleanup.
- **Start fleets one after the other** (wait for "Loading weights"). The PID to wait on is the run's own:
  `systemctl --user show -p MainPID --value <unit>`. Stop a run with `touch <run>/STOP`. Killing `capped` or
  `systemctl --user stop <unit>` is the hard stop: every process gets the signal at once, the games die under the
  loop, and the run exits with an error after writing a `meta.json` of what it had (smoke_b: gone in 1 s; not tried
  on a learning run). So a `meta.json` alone does not show a full arm: check its `body_hours`. Never kill by pattern
  (on 11-14 a `pkill -f` matched its own shell).
- Lock-step, 32 bodies: a 4090 plays about 58 body-hours per hour, a process on half of the PRO 5000 about 33.
- **The network alone** (R609): `scripts/one.py --run <dir> --ckpt <ckpt> --frozen 1 --envs 32 --minutes 55 --archive 1
  --dump -1 --plan off --judge-every 0 --device cuda:<g> --gpus <g> --seed <s>`; a 4090 plays 82 body-hours an hour
  and half of the PRO 5000 49, 6.4 GB of memory and 6-10 GB of disk a process. Read with
  `runs/lab/G1-policy/20261115/alone/read_run.py start=<run>,<run> copy=<run>,<run>` once every `meta.json` exists.
- **The policy's learner, offline** (R612): `learner/cache_alone.py <name>=<run> ...` (every fresh decision of a run that
  recorded with `--dump -1`), then `ADV_NAMES=<names> learner/adv.py gate` (folds), `ADV_RHO=0.3 ADV_TAG=_e0.5
  learner/adv.py step 0.5` (the checkpoint) and `learner/adv.py stats` (the statistics file the loop starts from).
  Read a test with `alone/read_run.py`, `alone/run_bodies.py`, `learner/per_life.py` and `learner/curve.py`: counts per
  body-hour rise when lives get shorter, so read per life too.
- Three arms alone at once (R613): six processes of 32 bodies, two on each card, play 44-46 body-hours each in 55 minutes
  (about 90 an arm), 8 GB of memory and 7 GB of disk a process.
- **The drive, offline and its reads** (R616-R618; `runs/lab/G1-policy/20261115/drive`): `cache.py <name>=<run> ...`
  (decisions with the state now, 1.5 s and 3 s on), `drive.py drive` (the three bars by fold), `drive.py model` (the
  button model), `look.py` (the second look), `look.py step 0.5 0.5` (the checkpoints and what each step changes by
  place), `launch.sh <folder> <minutes>` (nine processes, one of each arm on each card: about 31 body-hours each in 55
  minutes, 66 GB of the pool, 5 GB of disk a process). Read with `read_play.py ref=<runs> <control>=<runs> <arm>=<runs>`
  (new and rare ground and new actions per life and per body-hour), then `where.py` (water, dry, by level) and a sheet
  (`alone/sheet.py`): the count alone called water and wall corners new ground.
- **The refitted read, the look-ahead value and the field** (R623-R625; `runs/lab/H2-prog/20261116`): `fit_prog.py <teach dir> <read.pt>` (the
  teacher's progress, a small nonlinear head); `fit_ahead.py <read.pt> <ahead.pt> <run> ...` (the look-ahead value from recorded runs that
  dumped with `--dump -1`); `ticks.py <read or ahead.pt> <out dir> <name>=<run> ...` (its value on every tick); `FOLDS=1 field_mlp.py
  ahead=<ticks dir> <prefix>` (the field fitted on all but one process and read on it: the gate) and `FOLDS=0 SEEDS=6 FIELD_RUNS=<name>=<run>,...
  field_mlp.py ahead=<ticks dir> <prefix>` (the field for play); `gate_step.py`, `wm_gate.py`, `plan_terms.py` (Credit's step, the world model and
  search on a read). At play: `--read <ahead.pt>` (the lost-restart and the dump read it) and `--field <field.pt> --field-beta 2`; `launch.sh
  <folder> <minutes>` starts the nine processes of R625 (24 bodies each: 72 GB of the pool at its peak, 34 GB of disk); read with
  `read_play.py T=<runs> A1=<runs> ...` (visits 10 s apart, per body-hour and by process; count visits, not lives: the field arms hardly die).
- **Labels on new ground, the own star, recall, real time** (R628-R632; `runs/lab/H2-prog/20261116`): `teach2/bank3.py <dir> <run> ...` (one state a second of
  the given runs), `teach2/ask2.py pick <dir> <read.pt> 12 2 2 <value.pt> 3` (the stretches, by the agent's own star, its value's surprise, rarity and
  novelty) and `ask2.py ask <dir> 100000 2` (the calls, hard cap); `fit_prog2.py <read.pt> <teach dir> <teach dir>` (pooled label sets); `STAR=10
  fit_ahead.py` (the own star in the value); `adv.py <read.pt> <out dir> <fold values> <name>=<run>:<fold> ...` (each life against what others got) and
  `ADV=<dir> recall.py <ckpt> <field.pt> <beta> <ticks dir> <prefix> <name>=<run> ...` (`FOLDS=1` for its gate). At play: `--recall <file> --recall-gamma 1`,
  `--widen 3 --widen-hold 0.9`. Real time: `launch_rt.sh <folder> <minutes> <flags>` (`--rt 1`, three processes of 24 bodies; the log's `rt` block has
  the latency). The yardstick on the slide is the reviewers' track line, not `rides.py` (blind from the top of the straight to the
  lower track): `runs/lab/H3-review/20261116/out/redteam2/track.py` (the centre line of round2/B20 body 16's sliding ticks) and
  `stages.py` (progress along it while sliding, width 1,000, shortcuts excluded); a copy that takes run folders is in
  `runs/lab/H4-refit/20261116`. `launch4.sh` to `launch6.sh` are rounds four to six.
- **A refit read against the last field before play** (R635; `runs/lab/H4-refit/20261116`): `fit_ahead.py` and `credit_all.sh` (fold values
  and the 10-s credit, each process by the fold that never saw it), `fit_a.sh` / `fit_b.sh` (field_mlp.py's copy: `OUTCOME=adv ADV=<dir>`
  takes the credit as the outcome), `bars.py <field.pt> held100|adv30|held30 <out.json>` (the five bars of the brief's Step 1, on the old
  fields with `VALIDATE=1`), `track_score.py <out.json> <arm>=<runs>` (the slide by the track for any runs; reproduces 433 lip rides and 26
  round the first turn), `launch_s2.sh <folder> <minutes> <field.pt>` (Step 2's nine processes; not played).
- **The teacher-taught read** (R621-R622): `teach/ask.py goal|round|stills|centered <dir> <budget> ...` (the teacher, on recorded play
  only, hard token cap), `teach/fit.py <dir> <out.pt>` (closed-form ridge, folds by run), `teach/gate.py <dir> <read.pt>` (telemetry
  scores only), `teach/cache_read.py` and `teach/adv_read.py gate|step|stats` (the learner's step on the read, held-out checks, the
  pool seed). At play add `--credit-read <read.pt>` to the learner's command; the dump's `peak` column records the read.
- **The lineage's save** (R619): add `--lineage runs/core/saves/lineage/sm64_save_file.bin` to any command; the log's first line
  gives each body's star count after the merge, and each save adds a `lineage_stars` line. Star rates on it are not comparable with
  runs on blank saves (only a new star pays). Reads: `runs/lab/H1-save/20261115/test/read_levels.py L=<runs> B=<runs>` (levels per
  body-hour and per life), `castle_reach.py` (the balcony, the slide's door and room), `wf_visits.py` (falls, restarts and ground
  height in the fortress).
- **The policy's learner at play** (R614): add `--credit 4e-4 --credit-from learner/whiten.pt
  --credit-pool <a folder the arm's processes share>` to the command of the network alone; the layer is the checkpoint's
  plus the rate times the pooled credit. 1.45e-4 gives RMS 0.5 from 4.26 million decisions; 4e-4 about RMS 0.5 per 155
  body-hours of new play. A seed file copied into the pool (`learner/credit0_s05.pt`) starts it from earlier play of the
  same checkpoint. `--frozen 1` only: the learning process publishes its own fast layer.
- **The frozen read of record from 11-14 on**: `scripts/one.py --run <dir> --ckpt runs/lab/F1-hands/20261114/net_refit.pt
  --frozen 1 --envs 32 --minutes 55 --archive 1 --dump -1 --plan-share 1.0 --judge-every 0 --kappa 0.25 --device cuda:0
  --gpus 0 --seed <s>`. Read with `runs/lab/F1-hands/20261114/wm/read_wm.py` (copy, set the arms) once every
  `meta.json` exists.
- The memory: add `--way 1 --way-from runs/lab/E1-memory/20261113/way.npz`; the world model learning from it during
  play: add `--wm-steps 2000`; the value learning from it: add `--val-steps 2000` (each round swaps what it fitted into
  search and saves it to `<run>/world_model.pt`; a round of both takes about a minute beside play). With learning at play a
  4090 plays 36-43 body-hours per hour with 32 bodies and half of the PRO 5000 12-14: two processes per arm give about 50
  body-hours and 4-6 releases in 55 minutes.
- To record the frame tokens (every third tick) add `--dump 3`: about 10 GB for a 4090 process of 55 minutes, 5 GB for a half
  of the PRO 5000. Full frames (`--archive-size 0`) cost 26 GB for 43 body-hours; the 11-08 recording
  `runs/lab/O60-trace/20261108-105013/merged` has them, with the agent's own pickups in
  `runs/lab/G1-policy/20261114/skill/pickups_O60-trace.json`.
- The wander try: add `--wander 1` (default 0); `--wander 2` takes its direction from a value of held sticks learned at
  play (R600, R602). Carry the memory of earlier wander runs with `--way-from a/way.npz,b/way.npz` (their star lives with a
  direct approach are what the fits learn the walk from). A lean run (`--archive 0 --dump 0`) writes 0.5 GB a process. With a learning round every 300 s (`--way-every 300`) a 4090 plays about
  49 body-hours per hour and half of the PRO 5000 about 23: 67 body-hours and 8-14 releases an arm in 55 minutes.
- Before a new learner runs at play: run its rounds offline for more rounds than the run will make, on a memory a run ended
  with (`runs/lab/G1-policy/20261114/stability.py`), and watch its largest read against the largest return really seen.
- A learning run: as on 11-11 (`--mem 1 --ev-pay 0 --judge-every 0 --hold 1`, replay from
  `runs/lab/C7-hold/20261111-181147/learn`).
- Surgery: `scripts/one_surgery.py <run> --device cuda:2 --out <file>.json`; tonight's targeted reads are in
  `runs/lab/F1-hands/20261114` (terms.py: search's score by term; still_parts.py: which part of the policy;
  dyn_refit*.py: the world model against "nothing changes"; heads_check.py: heads on imagined against real states).

## Next, in order

0000. **After R635 (the owner decides).** The question the brief named after its Step 1, not run: a dark tick valued as the next lit tick
   of its life (on the slide that 3-s outcome pays steering right on all four stretches and tells rides that got round at the lip at 0.96;
   at the fortress it reads 0.48, because the death animation is lit, so it would not count that fall:
   `runs/lab/H3-review/20261116/out/redteam3/outcomes.txt`, `wf_outcomes.txt`). Any refit is read against the last one by place before
   play (`runs/lab/H4-refit/20261116/bars.py`); the agent's own credit is not yet a check that can see the wall.
000. **The turn (after R632; the owner decides).** Three things could say what to try there, in the order I would take them:
   (a) *the teacher as a prior for what to try at the one place the agent keeps failing*: shown the frames of the straight and the
   turn from the agent's own rides (falls and the two passes), it says what a player does there in the game's own controls (hold
   the stick which way, brake, jump); that is tried as held pads at that place only, and the recall on credit against other bodies
   keeps what passes. A few calls, under 20 k tokens; the first star's pound came this way (the teacher's proposals, then the
   agent's own outcome). It is advice on what to press, not pointing at a target, and the trained agent plays without it.
   (b) *the recall and the field fitted during play* (a refit takes three minutes; today they were fitted between runs), so that
   the first pass of an hour changes the next ride of the same hour.
   (c) *a world model that can imagine leaving the track* (R606: weak on buttons against real frames, A 0.62, B 0.59, Z 0.54 on a
   two-way test; its '1-6 percent' was a squared ratio, not a share of what a pad does); not for this week.
   Leave `--recall` and `--widen` off: their verdicts were read with the blind yardstick (by the track they got round the first turn on
   6 of 90 and 3 of 50 lip rides, against 0 of 47 for field_v4 alone), so re-read them by the track before deleting.
00. **After the star of 11-16 (the owner decides the first point).**
   (a) *Keeping a star.* The body left the save menu without saving. Three ways, none taken: the game port saves when a star is
   collected (an adapter setting, like its scheduled restart; my recommendation: the agent still has to take every star itself, and
   the final bar asks for a save that persists); or the lineage save is written from the star the agent's own HUD sense logged;
   or nothing changes and the agent has to learn the menu. Until then run with `--restart-every 600` so a star at least lasts
   the run. Do not edit the lineage save by hand (H4 is the owner's).
   (b0) *The slide's turn and the end room* are what stand between today's play and a star most hours: two passes in 286 rides, all
   fallers alike, and past the turn the read falls (the lower slide is unlabelled). The labelling round of (c) is aimed there:
   the two rides that passed, the 2,100 s of end-room frames, the steep straight and the flat start. With the read rising round
   the turn, 'how far a ride got before it left the track' becomes an outcome the value and the field can use; whether the
   policy's own stick varies enough on the straight for the field to find the turn is the open question (measure the spread
   of the stick there first; if it is narrow, the learner that widens it is the work, not a draw).
   (b) *The field as a learner at play.* It is fitted between runs today (R626: one round of its own play tripled the landing and
   took seven times the visits into the room). Each round so far: play 55 minutes, give every recorded
   state its look-ahead value again (`fit_ahead.py`, 15 minutes), refit the field (`field_mlp.py`, 10 minutes). The first round's
   data holds five times the landing and room moments the field was fitted on. Judge a round by a same-session control with
   the previous field: room visits per landing visit, slide entries per room visit, how far down each ride gets, stars.
   (c) *Labels where the frontier is.* One teacher round on the slide visits and end-room minutes of R622 and R625 (ten visits;
   the read does not know the slide's start or the end room), chosen by the read's top as before, and labelled by progress:
   about 100 k tokens. Ask first.
   (d) *The same field for the other stars.* Nothing in it is about the slide: with the teacher's goal call re-asked on the
   lineage's play (which now reaches the slide) the same three scripts give the next star's field.

0. **The slide's star, after R622 (the owner decides).** The two things that bound the read at play, in order: views and the
   descent. My recommendation, one round: (a) make the read blind to the view by pairs from the agent's own pads - states across
   a camera-only press (a C button with the stick still and no A, B or Z) get equal reads - and gate the camera's share of the
   step below 20 percent before any play; (b) one labelling round on R622's own recordings, chosen as before by the read's top
   and distance from labels, which now holds two slide visits (R1 body 3, 606 s; O1 body 10, 200 s), so the read gets a slope
   down the slide. About 100-150 k teacher tokens, an hour of build and gates, then the same two-hour test with six processes.
   My odds: the slide's star 0.10; room lives in the read arm at least twice the twin's 0.3. If the camera share cannot be
   brought under 20 percent, no run.

1. **Where the drive stands (11-15 evening; with the save, its nearest unworn ground is no longer only beside the start).** Not asked for and not started; the owner decides. The one
   thing R618 left unmeasured is whether pooled play moves the drive outward: `Credit` with U's change in its outcome
   (from its own S, pooled as it already pools), against the learner without it and a frozen twin, one process of each
   on each card, two hours, read with `drive/read_play.py` and `where.py` by half hour. It needs the owner's yes (longer
   than an hour) and a small change in `Credit`; close the death-animation leak in the same change. My odds, worked
   from R618 and `used_up.json`: bodies of the drive arm standing above 1,600 in the course measurably more than both
   controls 0.15; a level or game event new to the lineage 0.05; a second star under 0.03. What would raise them is a
   credit longer than 3 s, so that ground a minute away can pay at the start; that is not designed.
2. **A second star in BoB: something must take bodies past the Chomp and rate what they find there** (the owner, 11-15: "didnt
   you know the goal was to beat sm64?"; the eight-hour run I had proposed here was drift on the star it has, under 1
   percent for a second star, and is withdrawn). What is known: the learner climbs any sense with a slope, alone, in
   hours; no sense the agent has, taught or free, rises past the Chomp (R615); held pads put 3 percent of course lives
   above 1,600 on 11-10 (R530). The route with a precedent is the first star's: frames from new ground, the teacher
   rating only those on a hard token cap, the progress sense under the second star's sentence, and now the learner to
   make each gain stay in the policy. It needs two free steps first: (a) a one-hour read of whether held pads take
   today's policy onto the mountain path at all (`--stick` nearer 0.97; a draw, to be replaced by the learner), recorded
   with full frames (`--archive-size 0`); (b) the learner inside the learning process (delete `confirm` and `--pi`, hold
   the deep head against the deep head alone, let `Credit` own the fast layer there), since the sense is taught in a
   learning run. Then the paid run, asked for with its price. My odds, said to the owner: a second star in the next
   session under 5 percent; bodies on ground no body of this lineage has stood on within the first paid run 0.35.
   Housekeeping only, when the cards are idle: the frozen read of `learner/net_learn_2h.pt` (one hour).
3. **Set aside by D075** (do not pick up without the owner): the repeat of R602 at size; the pound's timing (the world
   model's fit with every imagined chunk in the loss, the read through `plan` at the press); whether the value brings
   released bodies to the star; the lost-restart reading the agent's own value.
4. Kept for when the learner needs them: a world model that carries what a pad does (R606: 0.58 on a two-way test in
   the course, bar 0.70); what the eyes hold and the network does not get (R599); a way into places never visited
   (R561). Record with every run the pads (`--dump -1`).

## The recipe as built (11-11, unchanged; details in R561-R581)

One network (`couch/agent/one.py`), one loop (`scripts/one.py`), read under a goal sentence: it predicts what its
presses do (two latent models); values in the game's own terms (`out`, `win`); search over 64 imagined 3-s futures
(a sharper pick, `--kappa 0.25`, is worth more of everything search values: R574, R576, R579); the policy learns a
choice only when the real outcome confirms it (`confirm`, through its linear layer); goals are sentences; the teacher
once per new thing on a hard token budget; what was learned before is held (`--hold`). Since 11-13: the memory; since
11-14: the world model refit on the agent's own play, and the world model and the value head learning from the memory during
play. Since 11-15: the policy's own learner for lives played by the policy alone (`--credit`, R612-R614): every pad the policy
draws is credited with what followed in 3 s in its own terms, and the pooled credit is written into its fast layer as it plays.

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
- 'Some patch on the screen before a reward' labels the scene, not the object (11-14: a detector learned from the agent's own
  pickups learned where coins are, on the tokens and on the eyes' full patches).
- Before learning which move to pick: measure what a perfect pick would buy, whether the true label can be read from
  what the chooser is given, and what the part to be replaced holds (11-14: more than half the post-top tries already
  held the right move, the true label read 0.60 from state and 3 s of pads, and the head `q` was all zeros).
- Telemetry is written after the tick's pad: `telem[t]` is the world the network sees at t+1. Place a moment by
  `telem[t-1]`, read its outcome from `telem[t]` on, and count one known fact before trusting a new extraction (11-14:
  placed by `telem[t]`, 'in the air at the press' counted the pound the press itself had started, and a rule was
  written from it and withdrawn; the count that exposed it: 2 percent of in-air Z presses starting a pound, 87 once
  aligned).
- A learner spread over all of memory can miss what a read confined to the place finds: fit the true label both ways
  before blaming the signal or the play (11-14: 0.80 on 1,480 chunks over the post top, 0.51-0.56 over 3.15 million).
- A value's change says nothing about an act whose reward lies beyond the value's horizon (11-14: at 33 s the value
  reads 0.1 on the post top and its change misses a pound; at 5.5 minutes it rises with each pound).
- The state can hold a thing no learner uses: probe it with the densest true label first (11-14: which way the star is,
  0.919 on a held-out process; that the Chomp is free, 1.000), then count how often the agent's own signal speaks about it
  (0.22 percent of held runs).
- A learner learns exactly what its outcome pays, again (11-15): paid the change of the progress sense, the policy
  gets to the post faster and does nothing new there.
- A count per body-hour rises when lives get shorter. Read per life as well: the share that arrives, the time it
  takes, what happens after (11-15: 1.69 times the arrivals per hour was 46 against 43 percent of lives, in 58 s
  against 84).
- A read that compares raw outcomes between groups of decisions compares the places they are in. Compare the outcome
  less its baseline at the state (11-15: a bar failed on this and the corrected read passed in every fold).
- Check a step's size at play: the one that was right at RMS 0.5 was worse at 1.0 past the first link (11-15).
- Before giving the network a new latent, measure what the trunk state already holds of it (11-15: an intent over 3 s
  added 0.09 nats a decision to a copy whose state already predicted a 3-s hold at 0.32).
- A second step has to come from the stepped policy's own play (11-15): there the first direction is used up and a
  new one is found, and that one moved the post, which twice the first step had made worse.
- A learner's rates while it learns are not its weights' rates. Write the end weights as a checkpoint and read them
  frozen before calling a learning curve (11-15: R614's two hours are the learners' own play).
- After a success, the next ask is the step toward a star the agent does not have (11-15: I offered eight more hours
  on the star it takes; the owner: "will the 8 hr run achieve second star?").
- Read a would-be signal where the goal's direction parts from the way the agent already walks (11-15: similarity to
  the summit's sentence rose with closeness to the summit at 0.07 and fell wherever a body left the Chomp for it).
- A novelty the camera cannot farm is still short-sighted (11-15): paid the learner's own uncertainty over 3 s, bodies
  went to the nearest unworn ground, the moat's water and wall corners beside the start, not past the Chomp.
- Count where a rise in new ground is before calling it exploration: in water or dry, by level, and on a sheet (11-15:
  3.1 times the lives on rare ground was more than half water, and the sheet showed a body drowning).
- Two processes of one frozen checkpoint in one session differ by card (11-15: 1.27 times on a rare-ground count, p
  0.004 over bodies). Give every arm one process on each card and compare card by card.
- A linear read of how little the lineage has seen of a state (the leverage of the learner's own sums) tells rare
  ground from common at 0.80-0.86 and ignores camera turns; a new combination of a known place and a known view is
  not new to it (11-15).
- A learner paid only what it already senses narrows where it goes (11-15: rare ground in 6.3 percent of lives against
  its frozen twin's 9.8).
- Check what each of the teacher's labels is a property of, the moment or the life so far, against where the body was, before fitting
  a read of the moment to it (11-16: 'last milestone passed' stayed at its top in the lobby after a fall, and the read taught on it
  paid the lobby).
- Before trusting a linear read of a rare place, fit the true label both ways (11-16: the room at precision 0.35 linear, 0.77 with
  a small head, from the same 447 states).
- Regress an outcome over a window on what the pad did over the whole window, in the pad's own geometry, before crediting single
  decisions (11-16: the stick as a two-number vector over 3 s reads 0.62 held out where the per-decision step reads 0.04).
- A value of where a state is about to be carries a read across views that a read of the moment does not (11-16: the look-ahead
  value doubled the field's held-out read on the castle's ground floor, 0.21 to 0.41).
- A field is only as right as the play it was fitted on is thick: read it by place before play, and expect it wrong where
  recorded moments are few (11-16: right from the lobby to the landing, wrong at the door, and the stronger tilt lost the room).
- Count visits, not lives, when an arm stops dying (11-16: 139 lives in 90 body-hours against 2,758).
- Read what a yardstick measures against before accepting 'every try fails alike' (11-16: `rides.py` measured every slide ride against a
  ride that had left the track; by the track 26 of 433 lip rides got round the first turn, and 214 of the 432 that fell were on the left wall at the lip).
- A value fitted on a success explains it by the state it happened in; credit a life against a value fitted without it (11-16:
  the star life's jump got no weight until then, and 7-13 SD after).
- One life's pads, keyed on that life's states, do not make another life's pass (11-16: the recall lifts the star life's own
  jump to 0.77 and another body's at the same place not at all).
- A regression of an outcome on what the pad did learns that outcome's sign at an edge, and an outcome that does not count the fall
  pays falling sooner (11-16: the field's 3-s outcome, held through a faller's dark frames, paid steering left on the steep straight, and
  its refits cut rides round the first turn from 13 of 84 to 0 of 47). Read each refit against the last one, on what the last one could
  do, before it plays.
- Check a result in real time before calling it the agent's (11-16: three lock-step tests reported before the owner asked; the
  rates held at 10 Hz, 32 ms).
- A star is in the game's memory until the player saves (11-16: taken, held 342 s, gone at the scheduled restart).
- A frozen step of a drive shows where the drive points today, not where it goes once pooled play has used that up
  (11-15: the near ground loses 25-29 percent of its lead in 47 body-hours, the far ground 6).
