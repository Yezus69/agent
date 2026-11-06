# Clean-up audit, 2026-11-06: every feature added to `scripts/one.py` and `couch/agent/` since 21ce3e6a

The owner, 11-06 06:30-07:00: "clean up your mistakes and mess". Base 21ce3e6a (11-04 00:00), 71 commits.
Clean-up commits: 2d1f088f (deletions), 69fcdfaa (star progression as one rule, after the owner's 07:05 requirement:
"i am looking to beat the game, after one star agent needs to go get another one with same system"). The frozen check:
card O19-clean.

## Result in one paragraph

Deleted: the `--task` star head and four dead paths.
Replaced by one general rule: the holders' special cases built after O15-on (per-body star targets, holders' vote and goals,
per-stage votes). Every body now follows the milestone voted from Terra's reviews of bodies holding as many stars as it,
leaving out the stars it holds; goals, waypoints and spot picks follow each body's own milestone. On O18-dense's real review
history the rule gives exactly the old assignments: no-star bodies to 'first stake pound', the 9 holders to 'Big Bob-omb on
the Summit: enter Bob-omb Battlefield'. Kept: the rest of the two days' code. That is the Terra-steered practice of v8-v11.16,
which carried the first four stars (R402-R405), and v12's credit, which carried the only learning curve (R412 SP). No ablation
exists for its parts, so removing them is a redesign that needs a Terra-paid A/B and the owner's go (last section). Sizes:
`scripts/one.py` 2,897 -> 2,856 lines (176,672 -> 173,192 characters; it was 103,677 at the base); `couch/agent/one.py`
1,324 -> 1,302; flags 167 -> 165. The frozen path's behaviour is unchanged: O19-clean (R427 SP) measured it.

After the audit the owner asked for the legacy prune ("do it here", 504f94da, tag pre-prune-2026-11-06). It removed the squirrel
stack, its tools and one.py's offline teacher/fit/eval subcommands: 6,912 lines. The repo's Python went from 20,522 to 13,628 lines
and `scripts/one.py` to 2,636.

## The table

| # | Feature | Commits | What it does | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Terra's spot picks | 650c708d 576d261b b9209525 172cbd90 a0057ebc | Terra picks the best of the agent's own remembered moments for the current milestone. The pick is pinned as a goal; bodies travel there and practise. | R376-R380: first pounds on the post | keep |
| 2 | Milestone vote | e2ec9232, v9.2 6cd01158, v9.3 6b1ac69a | The fleet's milestone is the furthest step of the star most reviews rate, saved across runs. | R381-R383 | keep |
| 3 | Practice moves on after a rise | c271b116 | `--moved` | O9-trace (R376) | keep |
| 4 | Checks of tries | 6fe20f1c (v9), 5e7ee40d (v9.4) | Terra checks a try close up against the milestone ladder. It pays, labels and rates what it verifies; deaths cost again (D032). | R381 PP, R385 (first verified pound end to end) | keep |
| 5 | Cheap deaths near Terra's frontier | 0c86eeb1 (v9.5) | `--front-death-cost`, the `hot` rows, `frontier_deaths` on resume | R386: bodies came back to the stake | keep |
| 6 | Jam | c79c49bb (v9.6) | A travelling body whose view barely changes for 20 s gives up its goal. In the frozen path. | R388: slope-trap share 48% -> 3% | keep |
| 7 | Reprice fixes | deb40a44 | | R387 BR fixed | keep |
| 8 | Critic-scored far travel | e57a7f74, 14bd7842 (v9.7-v9.8) | In the frozen path. | R389: 81.6% of grounds lives reach the course | keep |
| 9 | Reach check for Terra goals | e3094151 (v9.10) | `--reach-frac`: a Terra goal is taken only when it is somewhat reachable. | R392 VN (no pound gain) | keep: general rule, one condition; removing it changes training travel unmeasured |
| 10 | Frontier tries, lost restarts, checks at the frontier | 794bc674 2fdaf5a3 7e16455e (v10, v10.1) | `--try-q/-p`, `--lost-q/-s`, `--check-q`. In the frozen path. | R394 PP | keep |
| 11 | Imitation of the pads before verified steps | 8d2952a3 6694d118 | `--sil`, `--sil-other` | R394: verified successes learned, +0.733 vs -0.023 random | keep |
| 12 | Current star's steps first | 6694d118 b91adce0 7b60b547 (v10.2-v10.3) | The ev=2 label, vault windows, front-share batches; a try is scored by the current star's pay. | R396 fixed, R397 (first three-pound life) | keep |
| 13 | A confirmed step moves the body on | 521749ad (v10.4) | `aheads`, `step_done`, Terra's live looks | R402, R404, R405: three of the first four stars went through it | keep |
| 14 | Own move at the decisive spot, still moves, imagined death 1.0 | f1d08575 b66dd0e8 (v11, v11.6) | `OWN`, `--plan-death-cost` | R399: pounds doubled (6.8 vs 3 per 30 min) | keep |
| 15 | Steps on the way and place-based picks | 245f27d5 409955c8 8f177ab0 bcc942cf 40dc01b7 d24d373a 529e6bae (v11.2-v11.12) | Waypoints; spot picks from frames at the place Terra named. | R400-R402 | keep |
| 16 | Win-stay | b6ae78d8 656d7357 (v11.4) | `--win-ev` | R400: fired 120 times | keep |
| 17 | Event-sense bursts checked first | b1d414c5 f60b74d1 (v11.7, v11.15) | | R402-R403 | keep |
| 18 | Wander for a body ahead | 375189b7 (v11.14) | `--wander` | R402, R404: the star bodies took wander tries | keep |
| 19 | Won spots | 0702a5e1 (v11.16) | | R405 SP: the fourth star was led by a won spot | keep |
| 20 | Survival-weighted final approach | 82fa2adf | | R401: lost pounds | already reverted (dfcbbd83) |
| 21 | Real-time frozen fleet | 3161a091 04a1c74c | `--frozen 1 --rt 1`, latency in the log, frozen_read.py | R410, R412, R424: every H7 read | keep |
| 22 | v12 credit | e28479f1 | Verified steps rank the progress sense (`--step-w`). | R409, R410, R412 SP | keep |
| 23 | Screening checks by the agent's own evidence | 81b4c108 c05ca595 | `--screen`, `--audit` | R411: screening missed 1 step in 571 audited tries (0.18%); saves Codex | keep |
| 24 | v13 trunk shaping | ebefa41f | | R413 VN | already removed (b105aefd) |
| 25 | `--task` star head | e3378eec ad430a69 | A head learns the thinker's star per body; a training signal only. | R415, R417: loss about 0.002, agreement 1.0; no measured gain | **deleted** (old checkpoints load; `task.*` ignored) |
| 26 | `--mem` recurrent memory | 987bb649 a39b276b | A gated memory per body, read every tick. | R415 (runs at speed). FINDINGS.txt: a near-constant offset, not the slide's cause; no evidence it helps | keep the code: the start network, the best frozen player (R424), needs it. Each card decides the flag. |
| 27 | Star progression (D056) | 0071c809 061094b9 bceb8275 4008eb16 6d152aad | Milestones keyed by star name, held names per body, held-star tries never checked, plans name the stars held. | R417 SP (instrument) | keep |
| 28 | Progress-sense imagination term | a4c6af6c | A deletion | R416 BR fixed | keep |
| 29 | Per-body star targets | b80ae283 | A holder votes its own milestone among stars it does not hold, picks goals by it and gets spot picks for it. | R419-R422: no holder took a second star; R424: the chain made a worse frozen player | **replaced** by the one rule (69fcdfaa); the separate holders' goal block, own_miles and own_hit are gone |
| 30 | Unique milestone ids | 175824d4 | | Fix: duplicate id 25 | keep |
| 31 | Holders' vote and goals | 7c738057 | A milestone wins with a quarter of the star's rating weight; holders' picks ignore other stars' spots. | none | **generalised**: the vote clause and the spot weights now apply to every body |
| 32 | Per-holder goal logging | 85f4c99e | | Log only | **deleted** |
| 33 | Held names follow the steady screen | 4682e4a7 | | R421 fixed | keep |
| 34 | A star counts after 30 s of steady reads | e36a7a7c | | R421 fixed (false stars) | keep |
| 35 | Per-stage votes | bac05236 | Each body votes from reviews of bodies holding as many stars. | none (O16-5 cancelled) | **kept as the rule itself**, one vote function with no fleet/holder split |
| 36 | `play()` shadowed `live()` | 8d00ef82 | | R423 fixed, with a test | keep |

Dead code deleted in the same commit. Nothing called it, so behaviour is unchanged:
- The Terra-pays-progress path (`relabel`, `--own-pay`). Own pay has been the only mode since c8d736e9 (11-03).
- dream()'s front-death branch. Nothing has passed it since v11.
- `Frontier.pick(strict=...)`. Unused since v11.11.
- `move_of`. Test-only since v11.1, so it moved into the tests.

Untagged (2-element) `mile_hist.json` entries count for every group, as before.

Not yet seen in play: the rule runs only with the thinker, so O19-clean (0 Codex) cannot exercise it. The next Terra card's
first window must read `thinker.votes` in log.jsonl and the holders' goals of their own milestone.

The open gap the rule does not close (handoff, 07:10): in O18-dense the 8 holders headed for the Summit star but none rose above
y = 1,486 u, the same as bodies without a star. They are steered correctly and do not climb. That is a learning problem.

## What the clean-up does not fix

The previous session's morning findings (runs/lab/O18-dense/20261106-042245/diag/FINDINGS.txt) point at the learning path,
not at code size:
- the progress sense rates by place;
- practice rows are never imitated (the policy imitates the planner's travel picks, 43-47% of them more than 1,000 u from
  the post);
- the planner's imagined edge of moving over standing still shrank along the chain.

R424 and O18-dense also began from an empty replay, because `lab.py stop` lost O15-on's replay. That is a confound for the slide.

## The bigger simplification (needs the owner's go; Terra-paid)

"Core teacher only" would remove these:
- Terra's spot picks and tournaments;
- live looks and place plans;
- bodies ahead, waypoints, won spots and wander.

That is about 600-800 lines of `Thinker` and `play()`. It would keep:
- reviews, whose ratings train the progress sense;
- checks, whose verified steps give pay, labels and imitation;
- own pay, practice at the agent's own frontier, and the planner.

That is the owner's "one unified system" with Terra as a teacher only.

The test: 100 minutes of training from the same start network, core-only against the full system. Both runs start from O18-dense's end replay (or both empty), at the same Terra rate. Then read both ends frozen in real time, as O18-curve does (0 Codex). Cost: two dense training runs, about 25M tokens and 3 meter points each (R425: 73 -> 76), and about 4 h. The meter is at 76% until Tue 07:20.
