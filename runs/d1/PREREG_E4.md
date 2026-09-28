# E4: System 2 directs System 1 to a star's objects, with no per-star code (draft 2026-09-27 23:20 CDT; runs only if H1 passes its offline test)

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
