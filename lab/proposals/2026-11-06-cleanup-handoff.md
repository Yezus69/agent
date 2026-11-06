# Handoff 2026-11-06 07:00: clean up the last two days

The owner, 11-06 06:30-07:00 (verbatim):
- "what are you doing man you have been working for straight 2 days now with no results"
- "wtf man why are you wasting time and making the code and system brittle"
- "we want one unified system that learn to play any video games and beat it"
- "you might have made the code lot worst"
- "its been running for more than 10 hrs i think its time for next session to clean up your mistakes and mess"

## Where it stands (facts, with sources)

- 1 distinct star of 120, 'Behind Chain Chomp's Gate'. It was taken 9 times in training with Terra in the loop (R402-R405,
  R411, R419-R421, R425) and 4 times by frozen weights with no LLM (R407 x2, R410, R424). There is no second star.
- Tonight's Terra-sparse chain (O16-1..4) made a worse frozen player: 2 pounds on the post against 16 for its start, castle
  reached 8.7 against 22.2 per body-h (R424). The dense-Terra rerun of link 1 did not hold the play in training either
  (R425: 0.37 vs 0.47 pounds per course body-h, p 0.18), though body 8 took a first star in it.
- **Running: O18-curve**, frozen with no LLM, seed 9106, arms dense end / start / sparse O16-1 end.
  - pid 3214592, `runs/lab/O18-curve/20261106-060451`, ends about 07:50.
  - Read `frozen_read.txt` (dense vs start) and `post_read_{dense,start,sparse}.json`, then record it as R426 with
    `scripts/lab.py result O18-curve`.
  - The falsifier is in the card: dense not above start, one-sided Poisson p < 0.05, or late pads at or above 5%.
  - Make a contact sheet of any release or star with `runs/lab/O18-dense/20261106-042245/diag/star_life.py` (arguments:
    arm dir, body, life start tick, life end tick, out.png).
  - Do not stop it: it costs 0 Codex and settles whether Terra's rate caused the slide.
- Codex meter: 76% (weekly reset Tue 11-10 07:20). The owner: "use terra sparingly", "only use terra when it is actually needed".

## My mistakes

1. `lab.py stop` on O15-on (R418) lost its replay ring and net.pt, so O16-1 began from an empty replay.
2. I ran four 100-minute sparse links (about 7 h) while training-time pounds fell every link (0.47, 0.23, 0.16, 0.10 per
   course body-h). Only then did I read them frozen (R424).
3. I added star-progression machinery with no frozen test: per-body star targets (b80ae283), holders' votes and goals
   (7c738057), per-stage votes (bac05236). The good start network (O15-on ckpt_u471902) was trained before them, and the
   whole slide ran on them. Whether they caused it is untested.
4. A shadowed variable crashed every frozen arm (R423, fixed 8d00ef82 with a test).
5. Code growth: 71 commits in 2 days to `scripts/one.py` and `couch/agent/` (+1,972 / -635 lines). `scripts/one.py` is
   2,897 lines and `couch/agent/one.py` 1,324.

## The code since 11-04 00:00 (base 21ce3e6a), grouped; `git log --since=2026-11-04 -- scripts/one.py couch/agent/`

**A. v8 to v11.16** (11-04 06:23 to 11-05 02:50, about 45 commits):
- Terra-steered practice, milestones and waypoints, win-stay, travel scoring, lost restarts.
- The first stars (R402-R405) came at the end of this line.
- Many are fixes for one scene after a broken trace (R382-R391: painting vote, slope trap, pit, commute scoring). These are
  the brittle part.

**B. 11-05 before O15-on:**

| Change | Commits | Evidence and suggestion |
|---|---|---|
| Real-time frozen fleet | 3161a091, 04a1c74c | Needed for H7 reads |
| v12 credit | e28479f1 | R409 |
| Thinker screen and audit | c05ca595 | |
| v13 | added, then removed in b105aefd | |
| `--task` star head | e3378eec, ad430a69 | No measured gain |
| `--mem` memory | 987bb649, a39b276b | See finding 1 below |
| Star names and progression | 0071c809, 061094b9, bceb8275, 4008eb16, 6d152aad | |
| Deleted progress-sense imagination term | a4c6af6c | R416 fix, keep |

**C. After O15-on's launch:**

| Change | Commits | Suggestion |
|---|---|---|
| Per-body star targets | b80ae283 | Remove candidate |
| Holders' vote and goals | 7c738057 | Remove candidate |
| Per-stage votes | bac05236 | Remove candidate |
| Fixes | 175824d4, 4682e4a7, e36a7a7c, 8d00ef82 | Keep |

My judgement, to verify, not obey:
- **Delete:**
  - the holders' machinery in C;
  - `--task`;
  - the one-scene fixes from v9-v11 that no later result needs.
- **Check before deleting the advice head:** it got 0 training rows in every recent run, yet frozen practice reads its
  suggestions (`scripts/one.py:2413-2417`).
- **Decide on the memory by its evidence (finding 1).**
- Keep all bug fixes, the frozen fleet and every piece of evidence.

## Findings this morning (0 Codex)

Full text in `runs/lab/O18-dense/20261106-042245/diag/FINDINGS.txt`; scripts beside it.

1. **The memory is not the slide's cause.**
   - Its read-out grew 2.4 to 9.6 along the chain: an unnormalised offset 0.55 to 3.9 times the trunk output.
   - It is nearly constant: swapping memories between windows moves decisions 0.003-0.06 KL, against 1.8-3.0 for swapping
     frames.
   - A memory started at zero matches the trained one in about 1 s; the planner blows up only in minute 1.
2. **The progress sense rates by place, not by pounding.** Own pay is negative for lives that stay on the grounds.
3. **Practice rows are never imitated.** The policy imitates the planner's travel picks: about 570k rows, 43-47% of them
   more than 1,000 u from the post.
4. **The frozen chain end pounds everywhere.** It lands 374 course pounds per body-h against the start's 205, but 2 on the
   post against 16. It is slower and more stationary on the grounds and enters doors less. Practice within 300 u of the
   post fell 28% to 8% along the chain.
5. **The planner stopped preferring movement.** Its imagined edge of the policy's moves over standing still shrank along
   the chain: 0.18 to 0.05 far in the course, 0.16 to 0.05 on the grounds. This is a candidate mechanism, correlational only.

## Rules that bind the clean-up

- The charter, AGENTS.md (the owner's file only).
  - Code may go. `runs/`, checkpoints, stores, saves, `lab/*.jsonl` and `lab/baselines.json` may not (protocol 7).
  - Commit with the box's identity; the owner pushes. Say "works" or "verified" only with an R###.
- After any change to `play()` or the network, run a frozen arm's first minute before trusting a read (R423).
- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests -q`.
  `test_adapter_sm64.py::test_close_quits_and_releases_lease` is flaky in the full suite and passes alone.
- End a live `one.py` run early by touching `<run>/learn/STOP`, never with `lab.py stop`, which loses the replay.
- The guard blocks inline python in a command that also runs `scripts/lab.py`. A card must be committed before
  `lab.py check` or `launch`.

## Done looks like

- An audit table of every feature since 21ce3e6a: what it does, its evidence (R###), and keep or delete.
- Unproven per-feature machinery deleted, the code measurably smaller, tests green.
- A short frozen instrument card (0 Codex) showing the frozen path still plays like before.
- O18-curve recorded as R426.
- `docs/STATE.md` at 80 lines or fewer, memory updated.
- No training run with Terra without the owner's go.

## Added 07:10: the owner's requirement for this clean-up (verbatim, 11-06 07:05)

"i am looking to beat the game, after one star agent needs to go get another one with same system"

- Star progression is required: after a star, the same system goes for a star the body does not hold. Do not delete that
  function. Simplify it into one general mechanism, with no per-star or per-holder special cases.
- `b80ae283` (per-body star targets) is what steers a holder to a star it lacks. `7c738057` and `bac05236` are plumbing
  around it. Remove them only with a general replacement, and say which.
- The gap: in O18-dense the 8 holders headed for "Big Bob-omb on the Summit" but none rose above y = 1,486 u in the
  course, the same as non-holders. They never climb.
