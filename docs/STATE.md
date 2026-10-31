# State (core, 2026-10-31 12:05): START HERE - this file, then result rows R267-R274

- **Owner 10-31 ~12:00: no hour-long run until the complete system is built and every part is proven to do its job, the hurt
  sense included - read the weights and do model surgery as this session did.** Q4-up (lab/cards/Q4-up.md, checked) stays unrun.
- **Hurt sense (in progress, session "Sense hits from the HUD health meter", local_10f561cf):** the owner's direction - a head inside
  the network on the world model's full-frame state, taught by Terra, not a HUD crop reader (its crop work was reverted). R274: Terra
  marks every second the game's health falls on full 1-fps frames (22/22, no false marks). Larger labelling pass:
  runs/lab/Q4-hurt/labels1 (scripts/hurt.py, training bodies 0-23). Holes to close when pain becomes a negative reward: the 3-s
  credit reads every negative reward as a death (cut = f | r < 0; carry the replay's dead flag instead) and relabel() erases every
  non-death payment of a reviewed life (remove only positive ones). Proof before folding in: held-out detection vs telemetry,
  surgery incl. anticipation on imagined states, and a credit_offline-style decision test against shuffled pain.
- **Built and proven this session: the upgraded learner (offline R272, traced live R273).**
  The agent's actor barely learned which decisions work: trained 2,000 updates on its own replay, held-out decisions moved by a
  log-probability of -0.05 with no alignment to progress (R268's no-credit arm) - self-imitation of whole-life returns selects lives,
  not acts, which is why play looks like button mashing. The fix is a credit on each fresh decision: the progress sense's change over
  the next 3 s beyond a baseline head, batch-centred, at weight 0.05, on after the baseline's 1,000-update warm-up
  (--pawr 0.05 --pawr-k 30 --pawr-warm 1000). Offline it moved held-out route decisions toward real 3-s height gainers (+0.081 vs
  +0.003 without and +0.025 shuffled; presses and castle choices unchanged; R272). Live for 15 minutes (R273): presses fell (0.339 to
  0.299 per tick), the stick became decisive (entropy 2.35 to 1.82), the hack meter stayed negative, the surgery mirror verified.
- **What failed on the way (each recorded):** at 1 s the sense pays camera view changes (C-right +0.10 within a second, gone by 3 s)
  and at weight 0.2 the credit churned the network until every rare press rose 3-13 times (R268, R269 - my first explanation, an
  off-centre mean, was wrong); positive-only imitation is stable but moves nothing (R271); R270 was my own name-clash bug.
- **Terra's words do not carry the frontier (R267, owner's idea tested):** through EmbeddingGemma 2, linearly or by nearest phrases,
  climb frames score 0.85-0.99 on a castle-0/hillside-1 scale where Terra's numbers give 1.42-1.46 - each climb phrase is unique and
  its neighbours name lower places. Drift across reviews is small (offset SD 3 vs 10 inside a life). Words are not used.
- **Sense:** C2's labels (Huber on Terra's within-review rating differences, --ps-tau 5 --ps-huber 2, R243) plus a new reserve rule:
  keep the 32 reviews whose ratings rise most inside the life (drift-free) - it holds all seven lives Terra rated 50+, where the novelty
  score held 1 of 7. Boot pool runs/lab/Q4-up-boot/pool_rise2 (scripts/boot_pool.py). Live: held-out agreement 0.94, zones in
  Terra's order (slope 2.94, climb 2.69, foot 2.47, base 2.35, low course 1.68, castle -2.67).
- **Simpler (f9335c5d):** the personal-best memory (R266 null), the practice drills (R256 null) and the goal library (--goals had
  defaulted to on) are gone, about 340 lines; 30 plumbing tests pass, one of them fails if R270's bug is put back.
- **Watch in Q4-up:** deaths. The 15-minute learn read died 18 times in 48 lives (control 8, frozen copy 5-12) while entering the
  course faster (52.6 s vs 58-63 s); the sheet shows lives working the trench, white slope and barred gate, with the Chain Chomp or
  iron balls in several deaths. Hits are still not sensed (the HUD health head is untrained) - the next known hole.
- Codex meter 54 percent (cap 80, D031). Disk 944 GB free.

## Before (10-30 / 10-31 morning)

- R262 (pay rule: Terra's within-life records, death -1.0): off the hillside, trail start 12/192 = frozen. R266 (personal-best
  memory): no climb; the climb carried almost no reward and the critic expected it. R259: C1 paid the dead-end hillside most.
- R237 SP: Terra reviewing whole lives - frozen course entries 130/192 vs 78/192; its final state is q4_parent.
- How to use Terra (owner, 10-30; R233): a WHOLE LIFE in time order (96 frames, 4 x 3 sheets), its own milestones, reviewer
  instructions, high effort; compare ratings only inside one review. Strict JSON schemas only (free-form objects fail silently).
- R245/R246: no representation recognises a climb it never trained on - each stretch is paid once reviewed.
- Owner 10-31: the body plays in real time, the language model never makes actions; no long run without small-scale proof.
- No learned policy has taken a star. Evidence deleted only on owner orders.

## What the system is

- One learner (couch/agent/squirrel.py; driver scripts/squirrel.py): world model + actor-critic; actor = imagination +
  self-imitation (0.05) + the 3-s sense credit (0.05); reward = records of the 20-s median of the progress sense (session high kept
  across deaths), reviewed restart-born lives relabelled on Terra's own ratings, a sensed death -1.0; restarts every 6 game-minutes.
- Sense: a head on the world model's state, Huber on Terra's within-review rating differences, reserve by within-life rise.
- Judge: gpt-6.1-terra reviews ~100 ended lives per arm per 15 min (96 frames in time order, high effort).
- Offline credit test: scripts/credit_offline.py + credit_read.py (held-out bodies, telemetry only scores).
- Evaluation-only tools: scripts/frontier.py, q4.py, ladder.py, keeps.py, surgery.py; runs/lab/Q4-diag/pack.

## Known holes (next)

1. Hits are not sensed yet - danger arrives ~12 s late as a death; iron balls kill the agent on the white slope (R274's sheet).
   Being built as a Terra-taught head in the network (see Now); the HUD reader's health slot stays unused by the owner's direction.
2. The critic cannot see the session's record (records pay is non-Markov to it); lives after a death are not relabelled.
3. Imagination is wrong-signed at the frontier and its reward head silent (R247); the 3-s real-data credit now carries the acts.
4. The map navigator modules (phi, prog, qout) are idle by design and still in the checkpoint.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: C1 runs/lab/Q4-C1/20261030-120852; Q4-pay runs/lab/Q4-pay/20261031-035531; Q4-mem runs/lab/Q4-mem/20261031-071347;
  Q4-up-trace runs/lab/Q4-up-trace/20261031-104827; offline credit cards runs/lab/Q4-credit-off*/; words runs/lab/Q4-words.
