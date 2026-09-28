# MPC1: does a planner over the learned forward model bring Mario to chosen screen goals? (pre-registered 2026-09-28 00:55 CDT)

Forward model runs/b1/fm2/forward.pt (couch/agent/forward.py; trained on the b1 babble films, 380k samples; held out c2
envs 20-23): median error of the avatar-to-point offset at 1 s 15.7 px vs 24.1 px for the action-shuffled model; the
played pad chunk ranks first among 52 candidates 18.7% (chance 1.9%, shuffled model 5.7%).
Planner (couch/agent/planner.py): every tick, for each env with a goal, 51 programs (16 full-tilt directions + neutral,
each as walk, jump (A on ticks 0-2), pound (A then Z on tick 6)) scored by the predicted minimum depth-weighted distance
to the goal over 20 ticks; jump/pound programs are committed for 8 ticks; the verb restricts the program kind (go allows
any). r5a drives when there is no goal (castle, pauses).
Arms (frozen, seed 13300, 24 envs, 24 x 4,500-tick episodes, drills on with the current rules, no learning, no scripted Z):
- MPC: planner toward the goal.
- MPC_DECOY: the planner steers toward a decoy goal from the same sampler; success scored on the real goal.
- BASE: r5a alone.
Primary: telemetry arrival (Mario within 100 units of the goal's ground point during the goal; goals starting >= 100
units away). Pass: MPC - BASE >= +0.10 and MPC - MPC_DECOY >= +0.10, episode-bootstrap CIs excluding 0.
Secondary: self-measured hit rate per verb; ground pounds (telemetry action) on pound goals; course entries per arm.
My odds: 55%. Time limit: ~15 min per arm.
