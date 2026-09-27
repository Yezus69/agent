# Frozen evaluation v2 of the star (pre-registered 2026-09-26 18:25, before any arm runs)

Code: commit 8c51928 Skill: the star phase runs with the local star detector alone (no online System 2 needed); thinker-off arms keep the offline-learned detectors. Policy runs/s1/r5a/policy.pt. Skill files: post runs/s2/spot/post_v3c.pt, Mario runs/s2/spot/mario_v2.pt,
Chomp context runs/s1/probes/chomp.pt, star detector runs/s2/spot/star_v1.pt (trained on GPT-6 Luna strict labels of the
skill's own star-mode frames; 0 detections on ~12k frames of an unseen evaluation run's normal play).
Protocol as v1 (runs/s2/PREREG_eval.md): 6,000-tick episodes from power-on, --no-stagger, 24 envs, 96 episodes per arm run,
telemetry only for scoring (runs/s2/eval2_score.py, one-sided Fisher exact).

Arms: FULL (policy + skill + star detector + online System-2 pointer --point) twice, seeds 10001 (GPU 2) and 10002 (GPU 1) =
192 episodes; SHUFFLED (FULL with --skill-mirror, seed 10001, 96); S2OFF (policy + skill + star detector, NO online pointer,
seed 10001, 96: the thinker off at run time, its offline-learned detectors kept); POLICY: the v1 arm runs/s2/eval/policy
(seed 10001, 96 episodes, same policy and protocol; the skill code is not involved) is reused.

Development numbers that motivated this config (not part of the test): k26/k26b round 1 (48 episodes): 13 releases, 8 stars.
Expected: FULL stars 15-35 of 192 (8-18%), releases 50-80; S2OFF stars 5-25; SHUFFLED 0 stars, <= 3 pounds; POLICY 0.
PASS: FULL stars > POLICY and > SHUFFLED with one-sided Fisher p < 0.01. Reported, no pass rule: FULL vs S2OFF (the online
thinker's contribution beyond its offline labels). Every star episode's frames are LOOKED at (runs/s2/look_stars.py).
Odds of PASS: 85%.

Amendment 18:22: the first launch of runs/s2/eval2_chain.sh was aborted after ~2 minutes (no episode completed) because its SKILL line
omitted the star detector file; the partial directory was deleted and the chain relaunched with the star detector, as stated above.

Amendment 19:35: both control arms (SHUFFLED, S2OFF) crashed at 19:26 on a full disk (No space left on device) after 37 and 24
episodes; their partial results were discarded (the chain had appended them to docs/STATE.md; marked there as void) and both arms
are re-run from scratch with the identical configuration and seed. The FULL arms (192 episodes) completed before the disk filled.
