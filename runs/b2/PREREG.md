# D2: distil the planner into the one network (pre-registered 2026-09-28 03:10 CDT; runs unattended by runs/b2/chain.sh)
Data: r5a drives; in the course self-set goals are executed by the planner over the forward model (runs/b1/fm2, the
approach-then-act planner); 2 x 24 envs x 40 min, every tick filmed with its goal (runs/b2/p1, p2).
Distillation (scripts/hindsight.py distill): the grown r5a network imitates the planner's pads on goal ticks given the
planner's own goal (goal map + vector), KL 1.0 to r5a on goal-free ticks; held out p2 envs 20-23.
Offline test: held-out action NLL real goal vs decoy goal (another window's goal, same presence and verb) and the argmax
stick toward the goal. Expected: toward(real) - toward(decoy) >= 0.15 (the planner's actions depend on its goal, unlike
babble); my odds 60%. If it passes, the next session evaluates the network ALONE (no planner) on the MPC1 protocol
against BASE and decoy (telemetry arrival), then fine-tunes it with PPO on the drills.
Bounded: 40 min collection, ~40 min extraction, 2,000 distillation steps; no live learning; nothing else touched.

Follow-up (queued 03:30 CDT, runs/b2/after.sh): if toward(real) - toward(decoy) >= 0.15, the distilled network is evaluated ALONE (no planner) on the MPC1 protocol (seed 13300, 24 x 4,500 ticks): NET vs NET_DECOY, and vs the MPC1 BASE arm (r5a, same seed). Pass: NET - BASE >= +0.08 and NET - NET_DECOY >= +0.08 telemetry arrival, CIs excluding 0. Odds 35%.

## Result (04:40 CDT): offline gate as written FAILED, but it was mis-specified
runs/b2/d2/distill.log (2,000 steps; 145k train windows, 9.9k held out): held-out NLL with the real goal 1.079 vs decoy
1.635 (gap 0.56 nats; H1 managed 0.06); argmax stick toward the goal 0.46 vs 0.38. The gate (toward gap >= 0.15) cannot be
met even by a perfect copy of the planner: the planner's OWN actions point toward the goal only 46% of the time (it picks
directions by predicted outcome under the camera, not by screen alignment). Overfitting: train NLL 0.49, held-out best
0.99 at step 500. The network-alone online test is therefore run as EXPLORATORY (not pre-registered as passable).

D3 (04:50 CDT): D2 destroyed the castle chain live (castle 3/24, course 1/24, deaths 30 vs r5a 24/23/13): the KL anchor covered only goal-free ticks inside goal windows. D3 = the same distillation with half the windows goal-free from anywhere (KL to r5a) and the best held-out checkpoint (step 1,250): held-out NLL real 0.891 vs decoy 1.285, toward 0.465 vs 0.39 (planner's own 0.455). Exploratory online test runs/b2/ev/d3, d3_decoy (MPC1 protocol, seed 13300) vs runs/b1/ev/base.

## D3 network-alone result (04:55 CDT; exploratory because the offline gate was mis-specified; runs/b2/d3_result.jsonl)
MPC1 protocol (seed 13300, 24 x 4,500 ticks, drills, telemetry arrival), the one network at 10 Hz, NO planner or forward
model at run time: D3 real goals 21.2% arrival (419 scored goals), lost 45%, a real ground pound in 81% of pound goals;
D3 with decoy goals 13.0%, lost 63%; r5a BASE 8.1%, lost 81%. D3 - BASE +0.131 [0.095, 0.173]; D3 - decoy +0.083
[0.034, 0.132]: both meet the follow-up's +0.08 bars. Planner reference (MPC1) 26.8%.
Cost: castle 20/24, course 13/24 (r5a 24/23): the anchor keeps more of the castle chain than D2 (3/1) but not all.
LOOKED (runs/b2/look_d3_e01.png): hops and pounds toward the red goals in the pit and at the elevator.
Reading: the planner's goal-directed play distils into the one network (it follows goals at 79% of the planner's rate
and follows the pound verb), which imitation of babble could not do (H1). Next: stronger anchoring of the parent's
castle/route skills (more goal-free windows, or goal-free windows from the parent's own films), then PPO on the drills.

# D4: distillation that cannot forget the parent (pre-registered 2026-09-28 09:01 CDT, before any online run)
Design (couch/agent/policy.py `gate`): ONE network file (Policy.load) holding two towers: base = r5a exactly (requires_grad
False, not in any optimizer), branch = the grown r5a (goal heat map + 16-d goal vector) trained exactly as D3. Output =
the branch's logits and value where the goal-present flag vec[...,0] > 0, otherwise the base's (torch.where); state =
[h_base, h_branch] (1,024 floats; play.py sizes h by net.hdim). The base never sees a goal, so with no goal the pad
distribution IS r5a's, also on the ticks after a goal ends; PPO cannot move the base (no gradient, frozen).
Distillation (scripts/hindsight.py distill, D3's data, held-out p2_e2*, 2,000 steps, best held-out step): only the branch
trains (D3's loss on the branch's own logits: planner NLL on goal ticks, KL 1.0 to r5a on goal-free ticks).
Measured before this pre-registration (runs/b2/d4/distill.log):
- property: max |output - r5a output| (stick logits, button logits, value) = 0.0 exactly on 20,480 held-out goal-free
  ticks (512 windows) and 0.0 on 1,723 goal-free ticks inside held-out goal windows. PASSED.
- training is deterministic and reproduces D3 step for step: best step 1,250, held-out NLL real 0.891 vs decoy 1.285,
  toward 0.465 vs 0.39 (planner's own 0.455). The branch equals runs/b2/d3/policy.pt weight for weight (max diff 0.0)
  and the base equals r5a (0.0): D4 = r5a when no goal, D3 when a goal. The online test isolates the gate.
Online test (network alone, NO planner or forward model at run time; the D3/MPC1 protocol): scripts/play.py seed 13300,
24 envs x 4,500 ticks, 8 shards, --task runs/t1/hud/reader.pt --drill runs/s2/spot/mario_v2.pt (self-set goals in the
course), film 4 envs stride 1; arms D4 (runs/b2/ev/d4) then D4_DECOY (runs/b2/ev/d4_decoy, --shuffle-goals), sequential
on GPU 2. Score: scripts/drills.py --audit (telemetry arrival within 100 units) vs runs/b1/ev/base (r5a) and vs D4_DECOY;
course entries and castle from eval_episodes.jsonl vs r5a 24/23 and D3 20/13.
Expected: course entries >= 21/24 (odds 85%: goal-free play is r5a's logits exactly, so the castle chain should match
BASE; goals exist only after the HUD course gate, so nothing but float nondeterminism can differ before entry);
arrival >= 0.18 (odds 60%: identical branch; its hidden state now evolves under r5a's actions between goals, and more
course episodes give more goals in unfamiliar places); D4 - D4_DECOY >= +0.05 with CI excluding 0 (odds 60%).
PASS = course >= 21/24 AND arrival >= 0.18 AND D4 - D4_DECOY CI excludes 0.
Kill: the property is re-checked on the saved file before launch (max_abs must be < 1e-5, else no run); each arm is
stopped by PID at 30 min (total limit 60 min) and scored on what finished; a failed shard is reported, not rerun.

## D4 result (09:27 CDT; runs/b2/d4_result.jsonl, runs/b2/ev/d4, d4_decoy): PASSED all three pre-registered bars
- Castle chain kept exactly: castle 24/24, course 23/24 (r5a BASE 24/23, D3 20/13); every env entered the castle AND the
  course on the same tick as BASE (24/24 identical in both arms): with no goal the network is r5a, also online.
- Network alone follows screen goals: arrival 18.6% of 678 scored goals (go 17.1%, jump 23.5%, pound 14.9%), lost 43%;
  D4_DECOY 11.5% of 800, lost 63%; BASE 8.1% of 998. D4 - BASE +0.105 [0.077, 0.133]; D4 - DECOY +0.071 [0.040, 0.105].
  A real ground pound on 80% of pound goals (45% on other goals). D3 was 21.2% of 419 (CIs overlap): with 23 instead of
  13 course episodes the goals now also fall where D3 never got (plateau, Chomp), so the rate is not comparable 1:1.
- Self-measured strict hits stay ~0.1% in every arm (the 12-px drill criterion); arrival is the telemetry audit.
- LOOKED (runs/b2/d4/look_d4_e03.png, env 3 from 108 s): ~140 s in the elevator pit with red goals on the pit floor and
  walls; Mario hops, runs and pounds toward them (goal distance often falls to 20-60 px), is stunned once after a fall,
  rides the elevator up at ~250 s and then chases goals on the grass beside the Chain Chomp's gate (jumps and a pound near
  the Chomp). The goal branch drives whenever a goal is present, and the drills keep a goal present most of the time, so
  it does not take r5a's route out of the pit on its own: route progress still comes only from goal-free (r5a) ticks.
Reading: forgetting is now impossible by construction (0.0 difference offline, tick-identical castle chain online) at no
measurable cost to goal following. PPO on this file cannot change goal-free play either (the base has no gradient):
goal-free skills can only improve by a new parent. Next: PPO/DAgger on the goal branch only, and a director that gives
goals along the route (S2 names the target), not random points.
