# State (core, 2026-11-05 10:05): frozen weights alone take the star rarely (R407: 2 in 158 body-h, no LLM); the night did not make them better because credit never reached the agent's own progress sense or imagination (R408); building v12

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Taken 4 times in training with Terra in the loop
  (R402-R405, bodies 9/12/20/14, 20:54-06:52, about 370 game body-h) and 2 times by frozen weights with no LLM (R407).
- **No rung passed.** Every run so far is an instrument card. Rule H7 (D054, 11-05): every claim of skill is read from frozen
  weights, from power-on, with no LLM and nothing carried over that holds an LLM's labels; LLM calls must fall in training.
- **Legitimate (audit 11-05, 6 runs, 16,900 lives, telemetry for evaluation only):** all 5,520 restarts are power-ons that began
  on the castle grounds; every course death went back to the castle (5 sensed deaths were HUD misfires); all 14,445 course entries
  came through the painting and 14,424 began at the course start, 8,192 u from the post. Stars and deaths are read from the screen.
  Differences from one player at a TV: 32 consoles and saves sharing one network; training ran lock-step at about 1.8x; Terra's
  steps for the star come from what the language model knows of SM64 (a prior, H2).

## R407 - what the frozen weights do alone (O12-frozen, 11-05 07:34-09:20)

Three frozen networks, 32 consoles each, 100 real-time minutes from power-on on new saves, no LLM, no learner, no memory from
training (the agent builds its own spot list in the read). Final = O11-6 (06:52), mid = O11-3 (02:22, after the first star),
start = O10-trace18 (20:52, before the night). About 52 game body-h each. Telemetry for evaluation only.

| per arm (final / mid / start)        | final | mid  | start |
|--------------------------------------|-------|------|-------|
| lives reaching the castle, per body-h | 22.6  | 23.3 | 20.6  |
| within 300 u of the post, per body-h  | 12.3  | 13.2 | 11.5  |
| lives on the post top, per body-h     | 1.33  | 1.40 | 1.32  |
| times on the post top                 | 78    | 99   | 135   |
| pounds on the post                    | 5     | 16   | 17    |
| releases (3 pounds in a life)         | 1     | 0    | 3     |
| stars                                 | 1     | 0    | 1     |

- Both stars are 'Behind Chain Chomp's Gate' (73 and 63 u from its spot), lives that began with the game's own respawn. After the
  release both bodies spent 10 and 37 minutes jumping in the star's pen before touching the floating star: they got into the pen,
  but touching the star was a slow search, not a learned jump.
- The pre-registered primary failed: lives on the post top equal (final vs start ratio 1.01, p 0.51). The start network gets
  onto the top more (135 vs 78, p 0.0001) and pounds more (17 vs 5, p 0.01). The final network reaches the castle more (+10%,
  p 0.013). Confound: the final arm had more late pads (3.3% vs 0.6%), its spot list grew to 2,947.
- Rates: 2 stars in 158 frozen body-h without an LLM; 4 in about 370 training body-h with Terra and learning. Terra in the loop
  did not raise the star rate measurably, and the night's learning did not raise the frozen rate of any step at the post.
- R406 (O12-trace): the frozen real-time path (one.py --frozen 1 --rt 1) runs 96 games at once; late pads 0.4-1.5% a minute.

## The core problem: the agent does not get better from its own successes (diagnosed 11-05, R408)

About 214 pounds, 17 releases and 4 star touches in last night's play did not make the frozen weights pound, release or touch the
star more often. Offline reads of the three networks on the same post-top moments of O11-6's replay show why - credit for a
success landed in Terra-dependent places and in memorised moments, not in the agent's own sense of progress:
- **What was learned:** the advice head names "jump then pound" on the post top in 100% of moments (all three networks); the
  final reward head predicts the pay of the night's exact pound pads (1.26 vs 0.53 standing), in sample only; imitation raised the
  exact pads before Terra-verified steps by 2.5 nats (surgery).
- **Its own reward is blind to the step:** the progress sense reads 8.8 on an unsunk post top and 8.75 on a sunk one, +0.08 after a
  real pound (it learns Terra's frame ratings, which barely change). Goals, own pay and practice outcomes all use it, so nothing
  but Terra's checks (3 points, only while Terra watched) ever paid a pound.
- **Its imagination cannot see the pound:** from a post-top moment, imagined "jump then pound" and "stand" score within 0.003-0.037;
  no head separates a sunk post from an unsunk one (AUC 0.41-0.54).
- **Its state barely holds the change:** a linear probe reads the post's state at AUC 0.74 from the final network's state, 0.70
  from the start's, 0.78 from the raw DINOv3 tokens (R408) - the trunk never had to encode it.
- **The frozen read's practice was blind:** with learning off no reward is written, so practice chose moves by prior alone (R407).
- **Fix being built (v12):** steps Terra verifies train the agent's own progress sense (after a step > before, within the life;
  the last seconds before a step rise), half the world model's imagined roll-outs start just before steps and events, frozen play
  keeps its own pay, and LLM calls per body-hour are logged (H7).

## Last night's chain (O11-1..O11-6, instrument cards, Terra in the loop)

- Pounds 39/27/40/50/40/18, releases 3/1/5/4/2/2, stars 0/0/1/1/1/1 (R400-R405); stars per release 0/4 then 4/13; Codex weekly
  meter 34 -> 64%. What made it work in training: no proven move (v11.1), win-stay repeats, per-body steps confirmed by Terra
  with live looks, lost/scheduled-restart exemptions for bodies ahead, gate-only picks, wander tries, event-burst checks, won
  spots from star touches. v11.8 (survival-weighted approach) cut pounds and was reverted.
- Terra's spatial picks for collecting the star stayed 1,500-2,300 u from it; its ratings were flat after the release (R401).
- Credit: the value discounts 0.997 a tick (0.1 s), so a reward halves every 23 s; a star touched 147 s after the release was
  worth 0.6 of its 50 at the release, and almost nothing at the pounds. Steps were paid by Terra's checks (3 each).

## Built today (core)

- 3161a091 / 04a1c74c: real-time fleet in one.py for frozen reads (--frozen 1 --rt 1), frame-to-pad latency and late pads in
  the log. scripts/frozen_read.py: the stage of every life (castle ... star) and a one-sided Poisson test between arms.
- Late pads come from the planner: one call per mode group (about 11 ms each) and every body's plan falls on the same tick.

## Running

- Nothing. Learned state: runs/lab/O11-6/20261105-060124/learn (net.pt, replay, frontier); start-of-night net in
  runs/lab/O10-trace18/20261104-201145/learn.

## The owner's direction (11-05)

- The agent must learn to play and beat any game from its own experience, efficiently, gaining capability over time until it
  surpasses humans - learning is the heart of the problem. Terra teaches during training; the trained network plays alone
  (H7, D054); every call to Terra costs money, so dependence must fall. Learn what to do now and what to do next - not copy.
- One complete system learning together in the run, only DINOv3 frozen; no staged builds; code not documents; judge by
  gameplay; no brittle per-scene logic; no new bugs or unnecessary code.
