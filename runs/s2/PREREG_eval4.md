# Frozen evaluation v4 of the star, in REAL TIME (pre-registered 2026-09-27 05:20, before any arm runs)

Code: commit ae86cd9. Configuration = evaluation v3 (runs/s2/PREREG_eval3.md: frozen r5a policy, post_v3c / mario_v2 / chomp / star_v1, --runup 2 --gone 30 --dj,
macro clocks rewound on dropped decisions) plus three changes measured only on development seeds 10011-10014:
--search (the 3rd+ double jump near the star goes sideways/back-diagonal in turn), --size 33000 (star distance from the star detector's box height;
1/h vs true distance corr 0.96), and --lead 3 --adapt instead of --lead 4 (the lead adds the measured frame-to-pad latency beyond lock-step,
(ms - 16) / 100 ticks, ~0.74 at 90 ms; the lock-step proxy with a full tick of delay still overshot with lead 4).
Development (lock-step, seeds 10013/10014, 192 episodes each): --search alone 44 releases / 22 stars; --search --size 41 / 24.

All arms REAL TIME (RtFleet 30 Hz game, 10 Hz controller, the game never waits; GPU PCI 2 alone), 16 envs, 96 episodes of 6,000 controller
intervals each, run one after another: FULL-v4 seeds 10005, 10006, 10007 (288 episodes), SHUFFLED-v4 seed 10007 (--skill-mirror, 96).
Films: envs 0-3 (disk). Stars from the game's own star counter; every filmed star episode is LOOKED at.

Expected: FULL-v4 25-50 stars of 288 (9-17%); SHUFFLED 0.
PASS: FULL-v4 stars > SHUFFLED-v4 stars, one-sided Fisher p < 0.01.
Reported, no pass rule: FULL-v4 on seeds 10005+10006 vs FULL-v3 on the same seeds (22/192), late decisions, latency.
Odds of PASS: 90%.
Run: LEAD=3 EXTRA="--search --size 33000 --adapt" bash runs/s2/eval4_chain.sh (log runs/s2/eval4_chain.log; runs/s2/eval4_score.py -> runs/s2/eval4/result.json, appended to docs/STATE.md).
Kill: a crash or a full disk; a crashed arm is re-run from scratch with the same seed and noted here.
