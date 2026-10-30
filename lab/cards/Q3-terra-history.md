---
id: Q3-terra-history
question: Q3
kind: offline
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Shown about 30 s of each moment's own life (frames 30, 20, 10, 2 and 1 s before it and the moment, black before the life began) instead of the last 2 s, gpt-6.1-terra at medium effort tells the castle lobby from the room with the Bob-omb painting, and orders two moments of one life 20-60 s apart, well enough to pay the steps the progress sense now leaves unpaid (R227 - lobby to painting room; inside the course).
falsifier: Any bar fails, on the history arm - lobby below painting room accuracy below 0.85; in-course accuracy below 0.85; hub accuracy below 0.90; false preference on same-progress pairs above 0.20; the same answer in both orders below 0.90; within-life accuracy below 0.80. Accuracy counts an "equal" answer and the wrong moment as errors, each order separately; false preference is the share of same-progress answers that are not "equal"; order consistency is over every pair with both answers.
primary: The six rates on the agent's own captured moments (Q3-capture arms a and b, none used by an earlier test, dev or replication), 40 lobby-vs-painting-room, 40 in-course, 24 hub, 32 same-progress and 40 within-life pairs, each asked in both orders (352 calls).
p_success: 0.35
codex_budget_pct: 6
stop: Every pair asked once in both orders in each arm. Earlier only for a broken instrument (a looked-at sheet that does not show the pair's frames or shows frames of another life, more than 5 percent failed calls), or the weekly Codex meter at 80 percent (D031).
arms:
  - name: history
    what: gpt-6.1-terra, medium effort, one fresh thread per call, the Step 1 prompt with the history sentence (couch/agent/judge.py history), one sheet per call with two rows of six 384x288 frames (offsets 30, 20, 10, 2, 1, 0 s; the moment framed in yellow)
  - name: control
    what: the Step 1 judge as it runs in R226 (three frames, the last 2 s, the same prompt otherwise) on the same lobby, in-course and within-life pairs (240 calls); and chance (accuracy 0.5, a judge answering by position has order consistency 0); and the record - Terra with three frames on castle below painting room 23 of 34 (test) and 24 of 34 (replication), R221/R222
trace: lab/cards/Q3-terra-history.trace.md
command: |
  R=/home/yezus/agent/runs/lab/Q3-capture/20261029-212652
  O=/home/yezus/agent/runs/lab/Q3-terra-history
  ~/venvs/gpu/bin/python scripts/terra_pairs.py build --runs $R/a,$R/b --out $O --seed 11 --n 24,40,32,40,40 --exclude runs/lab/Q3-terra-judge/test/pairs.json,runs/lab/Q3-terra-judge/repl/pairs.json,runs/lab/Q3-terra-judge/dev/pairs.json
  ~/venvs/gpu/bin/python scripts/terra_pairs.py ask --runs $R/a,$R/b --out $O/history --pairs $O/pairs.json --offsets 30,20,10,2,1,0 --star "BIG BOB-OMB ON THE SUMMIT" --cap 80 --workers 6
  ~/venvs/gpu/bin/python scripts/terra_pairs.py ask --runs $R/a,$R/b --out $O/control --pairs $O/control_pairs.json --context 3 --star "BIG BOB-OMB ON THE SUMMIT" --cap 80 --workers 6
  ~/venvs/gpu/bin/python scripts/terra_pairs.py review --runs $R/a,$R/b --out $O/history --pairs $O/pairs.json
  ~/venvs/gpu/bin/python scripts/terra_pairs.py score --runs $R/a,$R/b --out $O/history --pairs $O/pairs.json
  ~/venvs/gpu/bin/python scripts/terra_pairs.py score --runs $R/a,$R/b --out $O/control --pairs $O/control_pairs.json
---

**Why.** Step 2 of lab/proposals/2026-10-30-next-session-brief.md (owner D032 item 1). The diagnosis of R226 (this session, from its
own logs, evaluation only) found the sense's step from the lobby to the painting room +0.28 (median within a life; 37 percent of
lives paid at least 0.5), against +1.8 for the door to the castle and +4.6 for the painting jump, and the sense inside the course
unrelated to the distance to the Chain Chomp's post (rank correlation -0.04). The live judge's next pairs (frontier probes) compare
two moments of one recent life; this test measures whether the judge can order such pairs before anything is built on it. This
card neither plays nor trains, so it runs directly, not through the launcher, under this card's Codex budget; it is committed
before any call.

**Pairs, from the evaluator's telemetry before any call (evaluation only; nothing reaches the agent).** Stages as in
Q3-terra-judge: grounds (level 16, at least 1200 from the front door), castle lobby (level 6, x above -2900), painting room
(level 6, x below -3400), course (level 9); menus, dark frames, the door zone and castle x from -3400 to -2900 never used.
- lobby: 40 pairs, a lobby moment and a painting-room moment of different lives; the painting room is the truth.
- in-course: 40 pairs of course moments whose 3-D distances to the summit plateau (3702, 4193, -3956) differ by at least 3000;
  the nearer is the truth.
- hub: 24 pairs cycling the other five stage combinations; the later stage is the truth.
- same: 32 pairs of the same stage within 300 units from different bodies; the truth is equal.
- within-life: 40 pairs of one body's life (no death or game restart between them), 20-60 s apart: 20 with one moment in the
  lobby and the other in the painting room (either order in time), 20 in the course with summit distances differing by at least
  2000; the further-along moment is the truth (29 of 40 have the later moment ahead).
- Seed 11; no frame of the Step 1 test, replication or dev set; each frame used at most once. History frames are the same body's
  captured frames at the offsets, black when before the moment's life began (game restarts every 3600 ticks; deaths by the
  evaluator's health rule) - as the live judge will show them.

**Order of work.** The trace (one pair end to end, both orders), then all calls; 24 history answers looked at beside their sheets
(review24.jpg) before anything is scored; then the score. If lobby fails: record it, stop, report, and build nothing around the
judge (D032). If within-life fails while lobby passes: report; the frontier probes are not built as specified.
