# runs/t1 star run 2 pre-registration (written 2026-09-27 20:25 CDT, before the run)

Why: at 18 min the pre-registered run made 0.4 executor attempts per minute per arm (a: 8 checks, 0 true; b: 4 checks, 1 "post pounded lower"), because nearly every pass near the post yields an attempt but the network reaches the post in only ~20% of course episodes; a 90-min run at this rate cannot give the learner enough certified segments. System 2 (Luna) read the landing sheets and the outcomes (runs/t1/critique.json) and revised its plan: tighter alignment and a narrower run-up window, one pound then an immediate escape jump, wait for the Chomp to retreat before pounding, three cycles (runs/t1/plan_chomp2.json; "approach from the side away from the Chomp" is not expressible yet).

Run 2 (arm c): the kill rule stops arm a at 30 min (20:31) if it still has 0 confirmed landings; arm c starts on GPU 2 right after, seed 12020, 32 envs, 4,500-tick episodes, 90 min, plan_chomp2.json, plus APPROACH SHAPING in the executor's reward: +2 x the increase of the visit-best detector score of the step's object and context object (the mechanism that took r5a to the Chomp in the s1 rounds; general, defined by S2's objects). Arm b keeps running as pre-registered to 21:31 and is evaluated frozen with S2 off.

Expected (mine): attempts per minute >= 1.0 per 24 envs (2.5x); Luna-confirmed landings >= 5 in 90 min; frozen S2-OFF pound on the post in >= 5% of course episodes: 25%; a frozen star: 5%.
Kill: 30 min into arm c with < 5 attempts or 0 confirmations -> stop, look, revise the plan with S2 again.
Evaluation: as PREREG_star.md (S2-OFF 64 episodes seed 9300 vs r5a, S2-ON as the ceiling), telemetry-scored, films looked at.
