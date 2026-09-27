# Frozen evaluation v3 of the star, in REAL TIME (pre-registered before any arm runs)

Code: commit 8d9a50e (skill rewind + run-up v2 + flags; no code change after it before the run). Policy runs/s1/r5a/policy.pt (frozen). Skill files as v2: post runs/s2/spot/post_v3c.pt, Mario runs/s2/spot/mario_v2.pt,
Chomp context runs/s1/probes/chomp.pt, star detector runs/s2/spot/star_v1.pt. New since v2 (all measured on development runs k27b-k27d, p28, p29
on seeds 10011/10012, never on the seeds below): --runup 2 (a close and slow leap becomes a run-up: circle out at 100 deg to ~600 units, turn in,
leap at speed), --gone 30 (star mode once the Chomp is unseen 3 s after on-post pounding), --dj (double jump near the star: A edge, neutral stick
through the landing, cooldown), macro clocks rewound when a decision is dropped (real-time late decision), --lead 4 (the leap trigger compensates
the one tick of real-time latency: in the lock-step real-time proxy --delay 1 --hold 0.13, lead 3 overshot the post, median along-track error
+68 units, lead 4 +25, no-latency lead 3 +29). Telemetry only for scoring. Every star episode's frames are LOOKED at.

All arms REAL TIME (RtFleet: 30 Hz game, 10 Hz controller, the game never waits; the controller never waits for the thinker; GPU PCI 2 alone,
nothing else on the GPUs), 16 envs, 96 episodes of 6,000 controller intervals (10 min) each, run one after another:
FULL-v3 seed 10005, S2OFF-v3 seed 10005 (no online System-2 pointer; the offline-learned detectors kept), FULL-v3 seed 10006,
SHUFFLED-v3 seed 10005 (--skill-mirror: each env steers at the object spotted in another env). FULL = 192 episodes.
Reference: rt1 (v2 in real time, seed 10003): 4 stars in 96.

Why real time only: 24-episode development batches of the same configuration and seed ranged 0-7 stars; the lock-step v3 vs v2 difference
(development pooled 31/192 = 16% vs 24/192) is too small to test in a night, and the owner's requirement is real-time play.

Development numbers that motivated this config (lock-step, telemetry-scored): p28a (no latency, lead 3) 48 episodes: 7 stars / 9 releases; real-time proxy (--delay 1 --hold 0.13) p28b (lead 4, no rewind) 24: 0 / 1; p29a (lead 3, rewind) 24: 2 / 3; p29b+p29c (lead 4, rewind) 48: 3 / 8. 24-episode batches are noisy (0-7 stars).
Expected: FULL-v3 real time 8-25 stars of 192 (the proxy says latency still costs about half); S2OFF-v3 2-12 of 96; SHUFFLED 0; late decisions 2-6%.
PASS: FULL-v3 stars > SHUFFLED-v3 stars (one-sided Fisher p < 0.01).
Reported, no pass rule: FULL-v3 vs rt1 (v2 in real time, 4/96), FULL-v3 seed 10005 vs S2OFF-v3 seed 10005 (the online thinker's contribution), late-decision fraction and frame-to-pad
latency of every arm. Odds of PASS: 80%.
Run: LEAD=4 bash runs/s2/eval3_chain.sh (log runs/s2/eval3_chain.log; runs/s2/eval3_score.py -> runs/s2/eval3/result.json, appended to docs/STATE.md).
Kill: a crash or a full disk (the chain logs free space after each arm); a crashed arm is re-run from scratch with the same seed and noted here.
