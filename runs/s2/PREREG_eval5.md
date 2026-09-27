# Frozen evaluation v5 of the star, in REAL TIME (pre-registered 2026-09-27 11:25, before any arm runs)

Code: commit 3111630. Configuration = evaluation v3 (--runup 2 --gone 30 --dj, rewind on dropped decisions, frozen r5a policy, post_v3c / mario_v2 /
chomp / star_v1, online pointer) + --search + --size 33000, with the leap lead FIXED at 4.5 (no --adapt, no bandit).
Why 4.5: the agent calibrated its own leap lead in real time (runs/s2/cal1, seed 10021, 192 episodes, Thompson sampling over 3.5/4/4.5/5 with the
reward = its own pixel on-post evidence in the first pound cycle): posterior success 3.5: 0.34 (47 leaps), 4: 0.355 (76), 4.5: 0.406 (219),
5: 0.279 (43); that run took 26 stars in 192 (not a frozen evaluation). v4's adaptive lead (~3.7) had raised knock-offs per leap from 0.74 to 0.83.

All arms REAL TIME (RtFleet 30 Hz game, 10 Hz controller, the game never waits; GPU PCI 2 alone), 16 envs, 96 episodes each, one after another:
FULL-v5 seeds 10005, 10006, 10007 (288; the seeds of v3 and v4), SHUFFLED-v5 seed 10005 (96). Films: envs 0-3.
Expected: FULL-v5 30-50 of 288 (10-17%); SHUFFLED 0.
PASS: FULL-v5 stars > SHUFFLED-v5 stars, one-sided Fisher p < 0.01.
Reported, no pass rule: FULL-v5 vs FULL-v4 (18/288, same three seeds), FULL-v5 on seeds 10005+10006 vs FULL-v3 (22/192), late decisions, latency.
Odds of PASS: 95%; odds FULL-v5 > FULL-v4 at p < 0.05: 50%.
Run: LEAD=4.5 EXTRA="--search --size 33000" bash runs/s2/eval5_chain.sh (log runs/s2/eval5_chain.log; runs/s2/eval5_score.py -> runs/s2/eval5/result.json, appended to docs/STATE.md).
Kill: a crash or a full disk; a crashed arm is re-run from scratch with the same seed and noted here.
