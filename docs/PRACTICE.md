# Where the dense signal comes from (2026-10-29)

The owner's question: from its own play, with no teacher, judge or human data, where does a dense learning signal come from that
leads to the first star, then all stars, then other games? Today's answer, with the evidence for each part. Results are R200-R209
in lab/results.jsonl; the research is workflow wf_ff092dae-8c4 (four agents, primary sources, 2024-2026).

## The answer in four parts

1. **Skill: every moment of own play is a solved example.** Whatever the agent did, it reached something. Hindsight relabelling
   turns each fresh decision into "to get from here to what came next, press this", weighted by how much that press closed the
   agent's own learned distance. No reward, nothing to farm. Measured: 0.64 nats of goal information at 8 ticks on held-out bodies
   (shuffled goals 0.001; the record's unweighted try 0.064) (R203).
2. **Practice: goals at the frontier, checked by the agent itself.** The agent's memory of its own play (90k moments) supplies
   goals: from where a body stands, a moment an earlier life reached 3-30 s later, chosen where the fewest of its lives have ever
   been. It follows that life's route waypoint by waypoint and checks arrival itself by view match (cross-life matches lie within
   300 u 90 percent of the time; 97 percent in the painting room). Each attempt is a few seconds long and ends in a self-sensed
   outcome: that is the dense signal for practice, as for a bee repeating a flower until the pollen comes out.
3. **Direction: the game's own payoffs and the manual, not a drive.** In the castle hub no self-generated progress measure picks
   the branch: learned depth rates the back corridor deeper than the painting room and is mostly a clock (R200, R201); novelty,
   contingency and learning progress were farmed (R182, R193-R198). Rarity of one's own visits does point at the frontier
   (Bob-omb Battlefield 4-5 lives per view cluster, painting room 15, grounds 25, castle 34), but only once the commute is left to
   the learned habit (R206-R209). Beyond the frontier, direction comes from what the game shows every player: its payoffs (the star
   counter, coins) and its manual and screens (the brief; the star's name on the select screen; signs; a boss's words), read by the
   thinker and turned into goals for the same hands. The thinker chooses goals; it never scores the agent.
4. **Keep what is known.** The habit (the network that brought Mario to the castle and the painting room) and the hands (the network
   that learns to reach goals) are separate: training one shared network on goals cost the commute (castle 34 -> 28, R208).

## What the research says (newest first; full notes in the workflow journal)

- Bumblebees solve an unrewarded two-step task only with a demonstrator or a shaping reward: three colonies with 36-72 h of access
  opened no box (Bridges et al., Nature 2024). Credit does not reach back across even one unrewarded act, in the archetypal fast
  learner. Long chains need components that each carry their own outcome.
- Their one documented unscaffolded multi-step solution (rolling a ball under an out-of-reach flower, Science 2026-06) combined two
  pieces learned separately - a goal's value and an object's affordance - by goal-directed planning.
- Motor routines on a flower are learned in tens of visits with an immediate graded outcome each time (Behav. Ecol. 2024).
- Returning to places is learned from self-motion: a learning flight labels views with the way home (Bee-Nav, Nature 2026); flies
  write a goal vector at each salient own-sensed transition and steer by it every tick (Nature 2026-07).
- Restore-free Go-Explore reached its records only by following waypoints of its own earlier trajectory, +1 per waypoint, then
  exploring (Nature 2021); competence progress (MAGELLAN, 2025) resists the traps prediction progress fell into here.

## How the same system goes after the stars

- **Big Bob-omb on the Summit.** The star-select screen names the goal ("on the summit"); the thinker makes it a target. The habit
  and the hands carry Mario up the path; each stretch is practice at the frontier (rare places are where few lives got), deaths
  send bodies back to retry. At the top the brief says Bob-ombs can be picked up with B and thrown, and big enemies take several
  hits: the thinker proposes "get behind him, B, B". The hands learn "get behind a moving enemy" from every attempt by hindsight;
  the throw and the boss's reaction are visible outcomes; three of them make the star appear, and the star counter is the payoff.
- **Behind Chain Chomp's Gate.** The name points at the gate; the thinker sees the chained Chomp and the post, and the brief says a
  ground pound drives things down. "Stand on top of the post" is a goal the hands learn from every raised landing anywhere (all
  hindsight), "pound" is Z in the air; the post sinking is a visible outcome; three pounds free the Chomp, the gate breaks, the
  star is behind it.
- **Bosses elsewhere (Bloodborne), Diablo, shooters.** The same three loops: hindsight hands (dodge, aim, strike), frontier practice
  (go back to where you died; few lives got past it), payoffs the game shows (health bars, kill feed, score). A boss health bar is
  the dense outcome a star never gives; the practice engine supplies retries.

## Status

- Done: Q3-practice6 (frozen world model and habit, separate hands, gate 0.1), R213 VN: commute kept (castle 37-43 of 48), BoB
  7 of 192 over the last four checkpoints (bar 12; shuffled-goal hands 6), rising over the run. The memory almost never holds
  the painting jump (1-3 percent of painting-room moments led into the course), so direction must come from the manual:
  Q3-chooser lets the thinker pick which remembered moment to practise (written, not launched; needs the Codex go-ahead).
- Not built yet: the thinker as goal setter through these hands (the brief and the game's screens), and payoffs from the star and
  coin counters (the HUD reader exists; it is valuation, never the learning signal).
