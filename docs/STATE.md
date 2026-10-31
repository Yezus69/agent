# State (core, 2026-10-31 08:55): START HERE - this file, then result rows R259-R266

- **Now: the agent is paid most for parking on the dead end (R259).** In C1 every hillside life netted +8.2 (783 lives, none died),
  trail-start lives +6.0 (58; 17 percent died and the death rule took their pay), the one real climb -1.0 (it earned 8.4, died on
  the trail, the rule took back 9.4). Terra rated that climb the best life in the course (58.8 vs hillside 38.4) and, inside a
  life, its ratings rise up the trail (35.5 at the barred gate -> 47.5 on the mountain path); levels drift across reviews, so only
  within-life rises carry it, and course-part reviews do not separate a brief trail-start touch from the hillside (R260).
  **Two one-hour runs on the owner's go.** R262 (Q4-pay, the pay rule): off the hillside (course time there 0.126 vs control 0.189)
  but trail start 12/192 = frozen. R266 (Q4-mem, + a personal-best memory replaying the parent's one climb in a tenth of every
  batch): trail start 13 vs frozen copy 9 vs control 11, no climb in 576 lives, course entries up (185 vs 179), deaths down. Both
  recorded UP only for 0.2-0.6 body-h short of the card; the frozen samples were complete and the primaries are nulls.
  **Why the memory did nothing (offline, R266 notes):** the climb's windows carry almost no reward in the agent's own replay
  (return 0.26, the same as a random life's), the critic learned to expect it within the hour (advantage 0.12 -> 0.005), and the
  policy's probability of the climb's actions did not move (0.329 -> 0.332) while the control's random remembered life was
  imitated (0.425 -> 0.546). The pay is dominated by the commute (0 -> ~37 on Terra's scale, every life); the climb adds ~15 in
  sparse steps, inside a 33-s discount horizon. Next lever: make what the agent learns from rank the climb far above routine play.
  **Infrastructure (R263, R264):** a frozen read launching its games beside running arms stalled whole fleets for ~30 min (shard
  not answering); cards now read after training (squirrel_watch.py --last N). Cause unproven (port blocks or an EGL burst).
  Owner 10-31: the body plays in real time, the language model never makes actions; no long run without small-scale proof;
  no pointer revival (R085 is the record of Terra steering a body); R257 was a thin probe.
- **Earlier on 10-31 (nulls first):** R256 generic practice at the frontier adds no supply (path 0.52 vs 0.43 percent; run-up 3/131
  the only lead). R257 place-name "next" labels were a thin probe, not a test of steering. R258 the one checkpoint that climbed
  (u145915) held 0/192 on new seeds; its climbs were its own running (the white slope is runnable at full speed). R253 credit from
  closed-loop pads is causal only at 1 s. R254 most path entries were Bob-omb pushes. R255 the world model recognises Terra's place
  words. C2 (sense frontier labels) stays queued; the death forfeit is gone from the pay rule since R262.
- **Code (core):** scripts/squirrel.py --pay records --relabel (R262's rule), --mem-share/--mem-best/--mem-min (personal-best memory,
  R266), --save-replay 0 (instruments); scripts/squirrel_watch.py --last N (reads after training); couch/agent/practice.py and
  --drill (off); couch/agent/judge.py review_prompt(ahead=True) (off). Baseline q4_pay_learn added (R262's learn final).
- Codex meter 53 percent (cap 80, D031). Disk 948 GB free after D039 deleted 57 replays of runs nobody resumes (list in runs/lab/CLEANUP_2026-10-31_replays.txt).

## Before (10-30)

- R240 UP (Q4-C1): 3 h from q4_parent - 0/192 climbs in every arm; course 180 vs 156/192 (p 0.00015); the shuffled control lost
  the walk. Mid-run u145915 climbed to 2,701 and 2,544, not kept. R250 named the white slope the frontier (now revised, R254).
- R237 SP: Terra reviewing whole lives - frozen course entries 130/192 vs 78/192; its final state is q4_parent.
- How to use Terra (owner, 10-30; R233): a WHOLE LIFE in time order (96 frames, 4 x 3 sheets), its own milestones, reviewer
  instructions, high effort; compare ratings only inside one review. Strict JSON schemas only (free-form objects fail silently).
- R232 SP: 20-s median pay with death cost 1.0. R226 PP: the sense-paid learner learned the painting jump.
- D035 deleted 4 of the 13 clean stores. No learned policy has taken a star. Evidence deleted only on owner orders.

## What the system is

- One learner (R177's world model + actor-critic, couch/agent/squirrel.py; driver scripts/squirrel.py), one reward: the change of
  the 20-s median of a progress sense trained on Terra's whole-life reviews; a sensed death costs; restarts every 6 game-minutes.
  Self-imitation is 91-94 percent of the actor's update; imagination 6-8 percent and wrong-signed at the frontier.
- Practice engine (off by default): --drill 1 --drill-elig runs/lab/Q4-practice-prep/elig.npz.
- Evaluation-only tools: scripts/frontier.py, drill_report.py, q4.py, ladder.py, keeps.py, surgery.py; runs/lab/Q4-diag/pack.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (C1 final, R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: C1 runs/lab/Q4-C1/20261030-120852; Q4-pay runs/lab/Q4-pay/20261031-035531; Q4-mem runs/lab/Q4-mem/20261031-071347.
- Practice prep and provenance: runs/lab/Q4-practice-prep (detector, Terra's frontier and coaching answers, check reports A1-A4).
