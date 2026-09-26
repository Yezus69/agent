# Frozen evaluation of the star (pre-registered 2026-09-26 13:25, before any arm runs)

Claim under test: the one agent (the RL policy learned from pixels, frozen, plus the object skill with System 2
pointing) takes the Chain Chomp Power Star from power-on, and the stars come from the skill's targeting, not chance.

Config frozen before the arms run: policy and detectors chosen from the development runs k7-k9 (runs/s2), written
into this file's amendment line below BEFORE the first arm starts. No code change between arms.

Arms (lock-step fleet, 24 envs, 6,000-tick episodes from power-on, new seeds 9901.., 72 episodes each, telemetry only
for scoring with runs/s2/score_post.py; stars = episodes whose star counter exceeds 0):
- FULL: policy + --skill post,mario,chomp + --point (System 2 on).
- S2OFF: policy + --skill post,mario,chomp (no --point; the thinker off: no star pointer).
- SHUFFLED: policy + --skill ... + --point + --skill-mirror (each env steers at the post spotted in another env).
- POLICY: policy alone (no skill).

Expected: FULL stars 3-10 of 72, releases 8-20; S2OFF stars 0-1 with releases like FULL; SHUFFLED pounds and releases
near 0, stars 0; POLICY stars 0, pounds 0 (every earlier round: 0 pounds in about 400 course episodes).
PASS: FULL stars > POLICY and > SHUFFLED with a one-sided Fisher exact p < 0.05 (e.g. 4/72 vs 0/72 gives p = 0.06, 5/72 vs
0/72 p = 0.03); pounds FULL > SHUFFLED with p < 0.05. Every star episode is LOOKED at on its film or decision frames.
Odds of PASS: 60%.

Amendment (config, written 15:45 on 2026-09-26 before any arm ran): code at commit 2f4ce35 Skill star phase: hop chain starts when the height-plane distance is under 500 (well conditioned close in), reverse hop pass after overshooting against the wall, distance in track events; policy runs/s1/r5a/policy.pt;
--skill runs/s2/spot/post_v3c.pt,runs/s2/spot/mario_v2.pt,runs/s1/probes/chomp.pt (Mount defaults of that commit); 96 episodes per arm
(raised from 72 before any arm ran: the development runs k21/k21b gave 2 stars in 5 usable releases, so 72 episodes would give ~4 stars and
p ~ 0.06 even if the effect is real); 6,000-tick episodes with --no-stagger; the SAME seed 10001 in every arm (common random numbers);
24 envs, 6 shards; FULL and SHUFFLED run together (GPU 2 and 1), then S2OFF and POLICY. Chain: runs/s2/eval_chain.sh, results appended to docs/STATE.md.
Development numbers so far (not part of the test): k5-k21 frozen r5a/r6a + skill: releases 15-29% of course episodes, 4 stars (k6, k11, k21b x2).
