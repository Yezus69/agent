---
id: Q3-hands-wgcsl
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Trained on R177's own recorded play by weighted hindsight (for every remembered tick, the state reached 1-48 ticks later in the same life is a goal; the executed press is imitated in proportion to how much it brought the lineage's own reach distance to that goal down, discounted by the gap), the lineage's goal-conditioned actor comes to use the goal, where R177's actor, trained on goals only in imagination, does not (imagined distance to a goal 32 ticks ahead grew from 37 to 73 with the goal and 80 without).
falsifier: On the 8 held-out bodies of R177's replay, after 4000 updates, any one of three rules declared now fails. Information - the mean log-probability of the executed press given the true hindsight goal 8 ticks ahead exceeds that given a goal from another body's row by less than 0.25 nats. Direction - the stick the actor ranks first agrees with the executed stick more often with the true goal than with the other goal by less than 5 points at 8 ticks. Following - in imagination from held-out real states toward the real state 32 ticks later, the mean reach distance after 32 steps with the goal is not below 0.7 times the distance with the goal mask off. The same three numbers for R177's untrained actor are reported beside.
primary: The three rule numbers in hands_wgcsl.jsonl (phase eval), held-out bodies, for the trained and the untrained actor.
base_rate_source: R177
base_rate: 0
effect: R177's last surgery - goal following dist_start 36.9, dist_end_goal 72.8, dist_end_no_goal 80.4; FAILED.md - hindsight goal imitation on undirected play carried 0.064 nats.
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
