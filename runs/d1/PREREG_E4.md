# E4: System 2 directs System 1 to a star's objects, with no per-star code (draft 2026-09-27 23:20 CDT; FINAL 2026-09-28 01:20 CDT with the planner as System 1's executor, since H1 failed and MPC1 passed)

Question: with a commandable S1 (H1, hindsight-trained) and S2 (GPT-6 Luna) naming visible targets on live frames, does the
agent act on the Chain Chomp star's objects (the post, then the star) more than S1 alone and more than S2 driving a
goal-blind S1? Nothing written per star: the task text (runs/d1/task_chomp.txt) is the brief-level description of the
star; Luna chooses targets and verbs; S1 executes; the Director (couch/agent/director.py) carries Luna's point from its
3-s-old frame to the present by optical flow.
Measured before: Luna points at the post in 41/44 answered own frames within 20 px given this task text.

Arms (frozen, lock-step, seed 13200, 48 x 6,000-tick episodes, 24 envs, runs/d1/e4.sh):
- ON: H1 policy + Director (Luna every 40 ticks per env in the course while no S2 goal is active), no self goals.
- ON_BASE: r5a (goal weights zero) + the same Director.
- OFF: H1 policy with no goals (its own habits).
Scored by telemetry (evaluation only, runs/s2/score_post.py): episodes reaching within 300 units of the post, pounds
landing on the post, releases, stars; plus S2 goal arrivals (drill.jsonl src=s2) and Luna calls.
Primary: episodes with a pound on the post, ON > OFF and ON > ON_BASE (Fisher exact, one-sided p < 0.05).
Expected (my odds): primary 25% (S1 was trained on generic goals; pounding a 70-unit post needs precision); any star 5%.
Kill: Luna call failures > 20% or the Codex weekly meter > 20%.

## Final arms (replace the draft's; pre-registered 01:20 CDT before launch)
System 1 = r5a (its habits drive when there is no goal: power-on to the course, the pit, the elevator, the plateau) +
the planner over the learned forward model (runs/b1/fm2/forward.pt, MPC1: 26.8% goal arrival vs 8.1%).
System 2 = the Director with the strict prompt (couch/agent/director.py; measured on own frames: points at the real post in
44/60 near frames within 20 px, false points on 5/60 far frames).
- ON: Director + planner (--director runs/d1/task_chomp.txt --mpc), no self-set goals.
- OFF: r5a alone (no goals).
- ON_DECOY: Director + planner, but the planner steers to a decoy point from the self-goal sampler while Luna's goal is
  scored (--shuffle-goals): isolates the content of System 2's point.
Frozen, lock-step, seed 13200, 48 x 6,000-tick episodes, 24 envs. Score: runs/s2/score_post.py (telemetry only).
Primary: episodes with at least one ground pound landing on the post, ON > OFF and ON > ON_DECOY, Fisher exact one-sided
p < 0.05. Secondary: releases, stars, within 300 units of the post, Luna calls and their latency, S2 goal arrivals.
Expected (my odds): primary 35%; a release 15%; a star 5%.

Amendment (02:10 CDT): ON and ON_DECOY crashed after ~10 min (runs/d1/e4/*_crash1): the S2 client created Luna threads
synchronously inside the play loop and a stalled `thread/start` raised after 60 s, killing the run (and violating the
never-wait rule). couch/agent/s2.py now runs every call in a worker thread (submit returns at once; timeouts 20/40 s;
threads unsubscribed after use; the app-server restarts after 5 failures); load test: 40 parallel image questions,
submission 0.4 s, all answered in 14 s. Both arms relaunched unchanged otherwise; OFF (complete) stands.

## Result v1 (02:40 CDT): PRIMARY FAILED (runs/d1/e4/result.jsonl; runs/s2/score_post.py, telemetry only)
48 episodes per arm (72 traces incl. censored ends): ON course 53, plateau 47, within 300 of the post 16, pounds on the post
0, releases 0, stars 0; ON_DECOY 53/47/13/0/0/0; OFF 53/46/13/0/0/0. No ground-pound landing within 300 units of the post
in any arm. Luna: 562 calls by minute 12, 0 failures; 31 S2 goals reached the drill (all 'pound' on the post, start ~900
units away): 16 lost, 15 timed out, telemetry arrival 0/25; Mario ended ~1,100 units from the post.
Why: the planner restricted a pound goal to pound programs from the start, so Mario hop-pounded toward a target ~900 units
away, stopping every 0.6 s, and never approached. A verb belongs at arrival. Fix (general, couch/agent/planner.py): for a
jump/pound goal the planner walks (go programs) until a program of the goal's verb is predicted to land within 12 px, then
commits to it.

## v2 (launched 02:45 CDT): ON2 and ON_DECOY2 with the fixed planner, otherwise identical; OFF (v1) is the shared control.
Same primary and odds.

## Result v2 (03:25 CDT): PRIMARY FAILED (runs/d1/e4/result2.jsonl)
ON2 course 53, plateau 47, within 300 of the post 14, pounds on the post 0, pound landings within 300 units 0, releases 0,
stars 0, deaths 28; ON_DECOY2 53/44/10/0/0; OFF 53/46/13/0/0. First half audit of Luna's post goals under the fixed planner:
start ~520 units away, closest approach median ~443 (the flat-ground audit is noisy for a raised target), timeouts and
lost goals, pounds made away from the post.
Reading: System 2's half works (Luna names the real post from own frames, precisely, and declines when it is not
visible; 1,100+ calls per arm, no failures after the client fix). System 1's half does not yet: the planner reaches rough
screen goals (MPC1) but cannot approach and land an act on a small raised target beside a lunging enemy. The measured
limits: the forward model's 2-s horizon and ~16 px error at 1 s, goals issued ~500-900 units away, the Chain Chomp's
knockbacks (deaths 28 vs 27 OFF), and the approach being only as good as the r5a-era data near the post (almost none).
