# The practice engine: the thinker names where, the body practises how (10-31 night)

Written for the owner after his 10-30 22:58 request: "significantly improve our current system ... solve the core problem ... a game
playing agent that keeps improving without regression in gameplay, our agent will need to get all stars in sm64 if given more
compute on the same code." Evidence ids are R253-R255 (recorded tonight) and earlier rows. Working files of this session: the seven
reader reports, four designs, two judges and four checks are under the session scratchpad; the decisive numbers are in the result
rows.

## Why the agent stalls (what tonight measured)

1. **It can only select, never generate.** Self-imitation of real whole-life returns is 91-94 percent of the actor's update;
   imagination 6-8 percent and wrong-signed at the frontier (F1-trace surgery; R247, R248). Every gain since R174 came from
   reinforcing behaviour that already happened by chance and was paid. Nothing lowers the chance of the next stage's first success.
2. **At the mountain the habit runs straight up the wrong face.** Forward stick on 92 percent of ticks; 1.66 percent of slope
   attempts reach the path start or y 900 and every arrival slides back within seconds; 44 of C1's 61 path entries were a Bob-omb
   pushing Mario; the habit's own variation carries no technique signal (R254).
3. **Its progress sense points away from the summit.** It peaks at the grassy edge by the Chain Chomp (4.15) far above the path
   start (3.33); Terra's own ratings also rate the dead-end hillside high (R250). In Terra's own statistics the lower white slope
   leads higher within a minute on 1 percent of visits, the hillsides on 0 percent, the lift landing on about half (R254).
4. **Credit beyond one second, computed from ordinary play, is the policy's reaction, not cause** (R253). One-second credit on the
   actor's random draw is causal (it is what --pawr uses); anything longer must be credited by a randomized contrast.
5. **The agent can recognise the places its thinker names** (top-1 0.823; R255) - but not places it has never been (mountain path
   0 of 15).

## The change

**At the frontier, practise like a person: try a deliberate variation, compare it with the habit at the same spot by a coin flip,
keep what works, and learn it into the controller - with the thinker choosing where the frontier is and, next, where to head.**

- **Where (the thinker):** Terra chooses the frontier from its own place names and the agent's own statistics after each place
  (tonight: the lift landing and the lower white slope; it left out the hillsides as "unproductive detours"). A readout of the
  world-model state learns those places (AUC 0.995, R255). No developer vocabulary (H6).
- **How (the body):** at a frontier moment a logged coin starts either a practice segment - a coherent 1.5-4 s variation of the
  habit: a no-button commitment, a run-up, a steered commitment, a jump rhythm - or a control segment (the habit as is). Each is
  scored as a unit by the agent's own sense: the best rise within 5 s minus a death (the form that ranks real arrivals above
  wandering east, R254). CEM tunes each family on the practice-minus-control contrast; families are chosen by Thompson sampling.
- **Into weights (next card):** practice segments that beat the same-state control are imitated into a zero-initialised residual
  head on the frozen habit, with a KL leash to the habit on commute states (Wolczyk 2024; D2 vs D4 in FAILED.md). The habit and its
  world model stay frozen during the card, so the commute cannot regress (sha-checked). When the residual's own segments match the
  practice's, that family retires there and practice moves to the next frontier.
- **Next (the thinker as player):** Terra's reviews add "next" for every frame - where Mario should head next - and a planner head
  learns it at 10 Hz; practice outcomes then score arrival at the thinker's next place (the readout's probability) instead of the
  sense's level, which points the wrong way at this frontier. For King Bob-omb the generator becomes the thinker's own short programs
  (D005, D009), scored and distilled the same way.

Code (core, tonight): couch/agent/practice.py (CEM, families, coin, segments, settle), scripts/squirrel.py (--drill flags, Elig
detector, loop hooks; frozen mode keeps the sense for scoring), scripts/drill_report.py (evaluation only: path entries, height,
deaths per segment by kind, family and block; contact sheets). Off by default.

## Why it can compound (the rate law)

A stage takes about 1/(attempts x success per attempt x chance the success is caught) plus consolidation. Today only attempts grow
with learning. Practice makes success per attempt a quantity the agent searches for on purpose (CEM over coherent variations with
causal credit) and keeps (distillation, retention by a frozen habit plus leash); the thinker moves the frontier and, with "next",
supplies the direction the sense lacks. Each distilled skill is a new habit from which the next frontier is practised.

## Plan and gates

1. **Q4-P1-supply (instrument, tonight):** practice on, habit frozen, no learning; tuned arm against an outcome-blind arm; within
   each arm the coin. Reads: path entries per slope segment, practice vs control; height gain; deaths; contact sheets. A null says
   this slope is not a technique problem and the thinker's direction must come first.
2. **Q4-P2 (learning, needs the owner's override of Q4's one-part rule):** distil winning segments into the residual head; frozen
   reads of the controller alone (no practice, no thinker): path start and real spiral climbs against the frozen copy and an
   outcome-shuffled control; course and castle no-regression lines.
3. **"next" direction channel:** re-review recorded lives with place and next (about 0.3 Codex point); the planner head and
   arrival-scored practice if Terra's next points the right way from the hillside and the slope.
4. **King Bob-omb:** thinker-written programs as the practice generator, same scoring, distillation and retirement.

## What the night added (after the card launched)

- **The one real climb was a push too.** Body 24 (C1, review v001_02_b24) was carried up the white slope's north side by a Bob-omb
  at about 100 units per tick (frames on the climb sheet in the session scratchpad), reached a brown cobbled trail edged with grass
  at y 1,348, then walked it normally to y 2,264 past rolling balls. The trail is walkable; the white slope below it is a steep,
  ball-swept face the agent has only crossed when pushed.
- **The lift is the hillside again.** Terra's "lift", "seesaw bridge" and "tilting bridge" are one checkerboard platform in the
  ravine at x 1,742, z 4,400-4,900; it carries Mario to a fenced path and the upper field (y 770-1,000), from which every traced
  life walks east onto the grassy outer slopes. Those slopes rise to y 1,100-1,270 under the trail, which passes about 700 units
  higher on that side. Terra's per-place statistics rated the lift a gateway because they are built on its own hillside ratings.
- **The thinker, asked from the agent's own frames, names a route the agent has never taken** (one call; runs/lab/
  Q4-practice-prep/coach.json after copy): "The summit is reached by the brown, winding mountain trail, not by climbing straight
  up the pale face ... follow the lower route past the Chain Chomp area, up the grassy rise and across the tilting wooden bridge,
  then enter the mountain trail and follow it around and upward ... The pale slope in the images is a steep shortcut." Whether that
  route exists in the agent's world is not established by any recorded life; the agent's own data shows only the pushed shortcut.
- **Consequence for the design.** The frontier's identity is itself uncertain: the agent's sense, Terra's ratings, Terra's
  per-place statistics and the previous session's R250 each point somewhere different, and only the thinker's prospective words
  name a route. That makes the direction channel (Terra's "next" per reviewed frame, learned into a planner head, and practice
  scored by arrival at the named next place) the first thing to build, before more practice families on any one slope.

## The direction channel: specification for the next build (written before building, gates fixed now)

**Why first.** At this frontier the agent's sense, Terra's ratings and Terra's per-place statistics all point at the hillside or
the shortcut; only Terra's prospective words name a route. Practice scored by the habit's own sense cannot beat that habit (P1);
it must be scored by information the habit never learned from.

**Parts (each replaces nothing working; the frozen habit and world model stay as they are):**
1. **Review schema** (couch/agent/judge.py REVIEW): per frame `place`, `next` (where Mario should head next, a few seconds ahead on
   the way to the star, in the thinker's own words) and `progress`. Same call, about 1.5k more output tokens per review.
2. **Gazetteer** (the thinker's notebook, text): every 10 minutes one text-only call merges new place and next strings into
   canonical ids and marks which ids are the current frontier, from the agent's per-place statistics (as runs/lab/
   Q4-practice-prep/ask_frontier.py and ask_members.py did by hand tonight). No developer vocabulary (H6).
3. **Place readout** (ridge or a small head on the world-model state, as R255): P(place id); **planner head**: P(next id) from the
   state and the place belief, trained on Terra's next labels; both at 10 Hz, never waiting for the thinker (H5).
4. **Arrival-scored practice:** at frontier states the coin starts practice or control as now, but the outcome is the rise of the
   readout's probability of the planner's next place within the window (plus a death cost), not the sense. Families widen to
   rot -4..4 and gain the thinker's two proposals (long jump; approach-then-follow), all generic.
5. **Distillation (learning card Q4-P2):** practice segments whose outcome beats the same-state control are imitated into a
   zero-initialised residual head on the frozen habit, weight clamp(advantage / sd, 0, 2), with KL(habit || policy) on commute
   states; frozen reads of the controller alone (no practice, no thinker) against the frozen copy and an outcome-shuffled control.

**Gates before any learning card (bars fixed now):**
- G1 direction (offline, about 0.3 Codex point): re-review 150 recorded C1 lives with the new schema; from frames on the east
  grassy slopes, `next` must name a place off those slopes in at least 75 percent; place agreement with the old reviews at least
  70 percent; p50 latency at most 30 s. Report what `next` says from the slope foot and the lift landing, without a bar (no recorded
  route establishes the right answer).
- G2 readout of next places: held-out (by review) recall at least 0.8 at precision 0.8 for the next ids that occur at least 50 times.
- G3 live instrument (practice on, habit frozen, 45 min, two arms tuned vs blind as P1): practice segments must raise arrival at
  the planner's next place over the same-state control at one-sided p below 0.05, with deaths at most 1.5 times the control's;
  telemetry-scored trail entries reported beside it.
- Only then Q4-P2 (owner's override), primary real spiral climbs in frozen play, no-regression lines on course and castle.

## Result of the first instrument (R256, VN)

Practice did not get Mario onto the path from the slope (35 vs 27 entries in about 6,400 segments each, p 0.19; stays 2 vs 7).
What it did find is a timing the habit uses less - hops onto the moving ravine lift, which carry Mario to the upper field - and
tuning on the sense was no better than random parameters. The machinery works (coin, families, CEM, logging, detector, scorer);
the outcome it was scored on is the problem. Hence the direction channel above comes first.

## Odds (judgement, with basis)

- P1 shows practice reaching the path region more than the habit at p < 0.05: 0.3 (supply exists; A4 shows entry speed and
  button discipline matter; but most recorded successes were pushes and none lasted). Settled: miss (R256).
- If P1 is positive, P2 puts real spiral climbs in frozen play: 0.2.
- A first star from this line within a week of compute: 0.05; it needs the direction channel and the King generator too.

## The direction channel's first gate failed; the night converges on C2 (02:40)

- **G1 (R257, VN):** re-reviewing 150 C1 lives with a per-frame "next", the thinker sends Mario off the east-hillside plateau in
  20 percent of its frames there (bar 75), mostly to other places of the same plateau; its route graph loops (lift -> upper field ->
  mountain approach field -> "mountain path entrance" -> trench exit slope -> upper field), the path entrance it advises is about
  6,500 units from the field it is advised from, and its places agree 58 percent between two reviews of the same frames (bar 70).
  Asking for next does not move its ratings: the dead-end hillside stays the highest-rated place (33.1 vs white slope 30.0). G2 and
  G3 were not built.
- **Supply in this lineage's own play (R258, VN):** the one checkpoint that climbed (u145915) made 0 real spiral climbs in 192 new
  lives; both of its climbs were its own running and walking (no push), and real climbs occur in 2 of 1,632 frozen C1 lives. Pooled
  over both arms of P1, no practice family or parameter range raised path entries above the habit's (0.52 vs 0.43 percent).
- **Where that leaves the design.** When the thinker sees a climb it rates it highest (trail 49-58 against hillside 37); the agent's
  sense ranks the trail below the hillside (2.7 vs 3.4) because a handful of climb anchors drown among thousands and leave the
  newest-200 pool. That is the 10-30 C2 diagnosis, measured again tonight from a different angle. Q4-C2 (soft labels, a reserve of
  the reviews whose top-rated frames are newest to the world model, nearly every life reviewed) is built, traced and passes its
  launch dry run; it waits for the owner because Q4's text names a different C2. Practice and the thinker's direction come back
  only if C2 shows the value fixed but supply short.
