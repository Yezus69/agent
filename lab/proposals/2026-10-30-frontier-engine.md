# The frontier engine: pay records, let Terra pay in hindsight, keep what got furthest (10-30 night)

The owner asked for a significant improvement that solves the core problem rather than one link. This is the design of record for
that work. Evidence: six read-only reports in /tmp/claude-1000/-home-yezus-agent/1e319db7-8364-4e2a-9594-9d5ad83d159c/scratchpad/understand/
(record, evidence, diagnosis, infra, two literature sweeps; telemetry used for evaluation only). Numbers below cite R ids or those files.

## What the evidence says the problem is

1. **The frontier is the white slope below the path, and it is a slide-back problem.** C1's last hour: Mario tries to run up it
   about 83 times per body-hour; attempts last 0.6 s (median), 65 percent slide back, 4 percent end in a hit. 2.6 percent of route
   visits reach the path start. Route deaths are mostly rolling iron balls (6 of 8 looked-at death frames). The hillside where
   bodies "park" is safe (0 deaths in 527 body-minutes) and Terra rates it 6.6 points above the route inside the same review.
2. **The payment rule makes staying low the rational choice, even with a perfect copy of Terra.** Pay goes up and down, so the
   dip into the route is charged first; a death forfeits the whole life's pay plus 1 (about 8.7); the 20-s median cannot see
   anything held under about 10 s. On C1's 701 reviewed lives the current rule pays climbing lives 3.3 against 8.3 for hillside
   lives.
3. **The learned parts all fail where experience is thinnest.** The frontier is about 0.07 percent of experience; the sense, the
   world model, the critic and imagination are interpolators (R245-R249). Imagination drives 98-100 percent of the actor's update at
   climb states with the wrong sign (R247) because it has no reward (a silent reward head turns the advantage into minus the change
   of the potential, a theorem); self-imitation, the only verified actor learner (R174-R176), has about 0 weight there; with
   `--old 0` the event focus is unused, so replay is uniform and frontier rows are evicted after about 47 game-minutes.
4. **What works elsewhere does not ask a fitted model to generalise to the frontier.** Go-Explore, DTSIL and R2D3 keep frontier
   successes forever, score a state once it has been seen, and learn from real outcomes; ONI labels the newest experience within
   minutes; negative reward terms make agents play safe (Pokemon speedrun, Motif). Our failed ideas are the ones that relied on
   generalisation (record report, five refuted).

## The design: turn frontier into interior, stretch by stretch

Every time a life gets somewhere new, it is paid, kept, judged by Terra soon, and learned from real data, so the next lives reach it
as habit and push one stretch further. Nothing names the game; Terra's own milestones and ratings are the only game knowledge.

1. **Records pay (real time).** Pay max(0, L - M), where L is the sense's 20-s median level (unchanged filter) and M the highest
   level paid so far in this session (game restart to game restart). M survives deaths, so walking back after a death pays
   nothing. A death costs a fixed 1.0; the forfeit of the life's pay is gone. Going down never costs; only new highs pay.
2. **Terra pays in hindsight.** When Terra's review of a life that began at a game restart comes back, the life's progress
   payments are rewritten as records on Terra's own ratings (three-frame smoothed, divided by 5, the sense's scale) and its exact
   returns recomputed. The fitted sense no longer has to recognise the frontier: Terra already rated it. Lives that began after a
   death keep their real-time pay (their review is a different rating scale).
3. **A frontier memory that never forgets.** A life whose Terra peak is in the top tenth of recent reviews has the 40 s up to its
   peak copied out of the replay into a protected store, and a quarter of every learner batch comes from it once it holds 16
   windows. The world model, the critic (exact returns) and self-imitation all train on it, so frontier successes are learned and
   kept (links 4, 6).
4. **Imagination only where the world model is right.** Each imagined start is weighted by the world model's own surprise at that
   state, KL(posterior || prior), which flags climb states at AUC 0.962 (Q4-diag/repr). Above the running 98th percentile of
   surprise the start gets no imagination update (actor and critic); below the 80th it keeps full weight. Real returns and
   self-imitation carry the frontier.
5. **Terra reviews nearly every life** (20 per 2-minute round against about 19 lives ending).
6. **The old replay is repaid under the new rule at startup** (records from each life's own paid level, death 1.0), and C1's
   reviewed lives still in it are relabelled from C1's judge log.

Unchanged: the world model, the actor-critic, self-imitation (0.05), the 0.75 hold, C2's Huber sense with its frontier reserve and
pre-training, the brief, the review prompt.

## Checks before any run (bars fixed here, before looking)

- **T1 (rule):** on C1's 701 reviewed lives, records on Terra's ratings pay lives that climbed more than hillside-topped lives.
  Done: 10.2 against 7.6 (the current rule: 3.3 against 8.3).
- **T2 (relabel plumbing):** on a copy of C1's replay, relabelling a reviewed life leaves its return equal to the discounted sum of
  its new payments (max error 1e-3), changes no other body's rows, and never crosses a death or restart.
- **T3 (frontier weight):** with the memory at a quarter of the batch, frontier rows carry at least 10 percent of the
  self-imitation weight (C1: about 0.4 percent).
- **T4 (imagination sign):** at C2-trace2's 48 climb starts (Q4-diag/link4) the gated imagination contributes at most 10 percent of
  the actor's update there, and the update on castle and course states moves the policy by at most C1's own per-update drift.
- **T5 (trace):** the exact command runs 10 minutes in both arms: payments only up, deaths -1.0, relabels written, memory filling,
  no tool items, D038 surgery clean at the first window.

## The run (one hour, as the owner asked until links 5 and 6 pass)

learn vs control (Terra's ratings permuted within each review, which also drives the control's relabel and memory) from
q4_c1_learn, frozen reads of both every 5 minutes, surgery at the first window and the end. Primary: slope progress in training -
the share of route visits that climb above y 900 (C1's last hour 2.9 percent) - in the last 20 minutes against the first 20 and
against the control. Beside it: path-start entries, real spiral climbs in frozen play (above 1,600 on the mountain, excluding the
crevice-ledge sits that made 8 of 11 counted "climbs"), course and castle reach (no regression).

## Known risks

- A ratchet banks over-estimates of the real-time sense; Terra's hindsight pay replaces them on reviewed lives.
- Deaths may rise without the forfeit; Q4 counts climbs before a first death, and the death cost is the knob.
- Imitating few trajectories compounds errors; the memory's share starts only at 16 windows and the critic's rising value at the
  frontier shrinks self-imitation's weight there by itself.
- The slope ascent may be mostly luck (iron-ball timing); then the memory keeps successes but the rate rises slowly, and the next
  lever is exploration at the frontier.
