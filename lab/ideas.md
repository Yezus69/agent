# Idea queue

Ideas that arrive while a question is protected, whether from the owner, an agent or a paper. Add one entry per idea: the date,
who raised it, two or three sentences, and the `scripts/lab.py prior` hits that look related. When an idea arrives, answer in at most five lines: the
idea in one sentence, the top `scripts/lab.py prior` hits, whether it bears on Q1 (if it improves a card not yet launched, it is
an amendment, not a queue entry), and the date it will be discussed. The queue is read at every verdict (each new R### row) and
when the window closes.

- **2026-10-26, owner request (after D018): a learner that changes how the agent moves from its own outcomes.** Proposal in
  `lab/proposals/2026-10-26-foothold-critic.md` (evidence and the three designs in `runs/lab/proposals/2026-10-26-motor/`): a
  contrastive "foothold" critic trained on forced 2-s pad chunks, labelled by where the own foot head next stands, scoring the
  planner's chunks. Odds by its authors: offline pre-check passes 0.4, primary rises 0.15, visible BoB progress at most 0.05.
  Prior hits: GCSL (8 tries), x1K scorer K, cf2 landing head, R006, the 10-17 forced-row rule. Closed 10-26 by the owner after
  its offline pre-check failed (R052 VN); no live run.

- **2026-10-26, owner: GPT-6.1 Terra as Q3's thinker** ("the sweet spot between luna and sol"). Listed by Codex as
  `gpt-6.1-terra` the same day. Not mid-C0-a: C0-a is the frozen arm's read on Sol (D021). After C0-a, a head-to-head on
  C0-a's own recorded prompts (same frames; answer age, failures, agreement with Sol, sense of place on a looked-at sheet),
  about 1 point; the owner picks the thinker before C1. Prior: Luna as player had no sense of place (FAILED.md); no Terra rows.
