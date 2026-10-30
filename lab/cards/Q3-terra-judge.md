---
id: Q3-terra-judge
question: Q3
kind: offline
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: gpt-6.1-terra at medium effort, shown the 1,615-word brief, the star name the agent saw on its own star-select screen ("BIG BOB-OMB ON THE SUMMIT") and two of the agent's own frames side by side, judges which frame shows more progress toward the game's objective well enough to train a progress sense - across the castle hub, inside Bob-omb Battlefield on clear altitude gaps, without preferring one of two frames of equal progress, and with the same answer in both orders.
falsifier: Any bar fails - hub accuracy below 0.90; in-course accuracy below 0.80; false preference on same-progress pairs above 0.20; the same answer in both orders below 0.90. Accuracy counts an "equal" answer and the wrong frame as errors, each order separately; false preference is the share of same-progress answers that are not "equal"; order consistency is over every pair with both answers.
primary: The four rates on the agent's own captured frames (Q3-capture, arms a and b), 100 hub, 100 in-course and 100 same-progress pairs, each asked in both orders (600 calls).
p_success: 0.25
codex_budget_pct: 5
stop: Every pair asked once in both orders. Earlier only for a broken instrument (a looked-at sheet that does not show the pair's frames, more than 5 percent failed calls), or the weekly Codex meter at 80 percent (D031).
arms:
  - name: judge
    what: gpt-6.1-terra, medium effort, one fresh thread per call, the prompt in the run's prompt.txt, one 1036x384 sheet per call (A left, B right, each 256x192 frame at twice its size, lettered)
  - name: control
    what: chance - the same answers scored against coin-flip truths (expected accuracy 0.5, consistency of a judge that answers by position 0), no calls; and the record's priors (docs/FAILED.md, 10-03) - Luna 48 percent coarse, 68 percent false preferences, order consistency 54 percent; Sol right 35 of 36 when it committed, abstaining on 38-81 percent
trace: lab/cards/Q3-terra-judge.trace.md
command: |
  R=/home/yezus/agent/runs/lab/Q3-capture/20261029-212652
  O=/home/yezus/agent/runs/lab/Q3-terra-judge
  ~/venvs/gpu/bin/python scripts/terra_pairs.py build --runs $R/a,$R/b --out $O --seed 0
  ~/venvs/gpu/bin/python scripts/terra_pairs.py ask --runs $R/a,$R/b --out $O --star "BIG BOB-OMB ON THE SUMMIT" --cap 80 --workers 6
  ~/venvs/gpu/bin/python scripts/terra_pairs.py review --runs $R/a,$R/b --out $O
  ~/venvs/gpu/bin/python scripts/terra_pairs.py score --runs $R/a,$R/b --out $O
---

**Why.** Step 1 of lab/proposals/2026-10-29-one-learner.md (D031): nothing in Step 2 is built unless the thinker can judge progress
from the agent's own frames. This card neither plays nor trains, so it runs directly, not through the launcher, under this card's
Codex budget; it is committed before any call.

**Pairs, defined from the evaluator's telemetry before any call (evaluation only; nothing reaches the agent).** Stages, with
margins where the evaluator's own zones blur (the 1500-unit painting-room radius covers the lobby's west balcony; frames looked at
on 10-29 21:37 show the lobby east of x = -3000 and the room with the Bob-omb painting west of x = -3300):
- grounds: castle grounds (level 16) at least 1200 units from the front door; castle: castle level 6 with x above -2900; painting
  room: castle level 6 with x below -3400; course: Bob-omb Battlefield (level 9).
- Never used: menus and the star-select screen (game action 0 or zero position), dark frames (mean brightness below 24 or above
  250, the agent's own fade rule), the door zone, castle x from -3400 to -2900, other levels (the courtyard).
- Hub: 100 pairs of frames from different stages, cycling the six stage combinations; the later stage
  (grounds < castle < painting room < course) is the truth.
- In-course: 100 pairs of course frames whose altitudes differ by at least 400 units; the higher frame is the truth.
- Same-progress: 100 pairs of the same stage within 300 units (3-D) from different bodies, so different lives; the truth is equal.
- Every frame is used at most once; seed 0; frames from both capture arms. If fewer than 50 in-course pairs exist, the in-course
  bar is recorded as untested (UP) and Step 2 is not built.

**Order of work (the owner's order).** One real pair end to end first (the trace), then all calls; 24 answers are looked at beside
their sheets (review24.jpg) before anything is scored; then the score. If any bar fails: record it, stop, report; nothing is built.
