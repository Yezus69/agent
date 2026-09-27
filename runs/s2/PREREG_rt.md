# Real-time run rt1 (written 2026-09-26 20:16, before launch)

Question: does the evaluated configuration (FULL arm of evaluation v2: frozen r5a + object skill post_v3c/mario_v2/chomp/star_v1 + System-2 pointer) take the star when the game runs in REAL TIME (RtFleet, 30 Hz game, 10 Hz controller, the controller never waits for the thinker)?

Run: runs/s2/rt1, GPU PCI 2 alone (nothing else on the GPUs), 16 envs, seed 10003, 96 episodes x 6,000 controller ticks (10 min each), film all 16 envs.
Scoring: runs/s2/rt_score.py runs/s2/rt1 6000 (stars per full-length episode), runs/s2/score_post.py for pounds/releases, deadlines and frame-to-pad latency from runtime.json; look at every star (look_stars.py).
Expected: stars on 6-15% of episodes (lock-step FULL 12.5%); odds 60% that >= 3 stars. Real-time cost expected on the leap timing (one extra tick of latency).
Pass: >= 3 stars in 96 episodes (vs 0 in 96 for the policy alone in lock-step; the POLICY/SHUFFLED rate is 0/288), late decisions < 5%.
Kill: crash; late decisions > 10% after 10 minutes; no course entry after 20 minutes.
