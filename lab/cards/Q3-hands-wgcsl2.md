---
id: Q3-hands-wgcsl2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Trained on R177's own recorded play by weighted hindsight (for every remembered tick, the state reached 1-48 ticks later in the same life is a goal; the executed press is imitated in proportion to how much it brought the lineage's own reach distance to that goal down, discounted by the gap), the lineage's goal-conditioned actor comes to use the goal, where R177's actor, trained on goals only in imagination, does not (imagined distance to a goal 32 ticks ahead grew from 37 to 73 with the goal and 80 without).
falsifier: On the 8 held-out bodies of R177's replay, counting only fresh decisions (ticks whose press was not held over from the previous tick, replay field h), after 4000 updates that also imitate fresh decisions only, any one of three rules declared now fails. Information - the mean log-probability of the executed press given the true hindsight goal 8 ticks ahead exceeds that given a goal from another body's row by less than 0.25 nats. Direction - the stick the actor ranks first agrees with the executed stick more often with the true goal than with the other goal by less than 5 points at 8 ticks. Following - in imagination with presses held at the lineage's 0.75, from held-out real states toward the real state 8 ticks ahead, the mean reach distance after 8 steps with the goal is not below 0.8 times the distance with the goal mask off. The same numbers for R177's untrained actor and a shuffled-goal control are reported beside, and 32-step following is reported, not tested.
primary: The three rule numbers in hands_wgcsl.jsonl (phase eval), held-out bodies, for the trained and the untrained actor.
base_rate_source: R202
base_rate: 0
effect: R202 - counted over all ticks (3 of 4 held), the same training reached 0.238 nats at 8 ticks against -0.283 untrained and 0.004 for shuffled goals.
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 0.5
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: R177's actor trained 4000 updates by weighted hindsight on 24 of R177's 32 replay bodies, world model and reach head frozen
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's actor as it is, scored on the same held-out rows
  - name: control
    what: the same training with each goal drawn from another body's row instead of the same life's future
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn
  ~/venvs/gpu/bin/python scripts/hands_wgcsl.py --run .. --ckpt $P/learner.pt --updates 4000 --device cuda:0
---

**Why.** Every route to a star needs hands that go where they are sent: back to a practice site (B3), to a target the thinker
names from the brief (paintings lead to courses; the star's name is a hint), or to a state the agent has reached once and wants
again (getting behind a boss, standing on a post). R177's controller ignores its goal input. Hindsight relabelling is the dense
signal for this skill (every tick of own play is a solved example of reaching what came next), and the record's failure (0.064
nats, the goal ignored) used unweighted imitation of undirected play; weighting by the lineage's own reach distance keeps only the
presses that actually closed the distance. This is checked on real play before any live run.
