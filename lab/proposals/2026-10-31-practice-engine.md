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

## Odds (judgement, with basis)

- P1 shows practice reaching the path region more than the habit at p < 0.05: 0.3 (supply exists; A4 shows entry speed and
  button discipline matter; but most recorded successes were pushes and none lasted).
- If P1 is positive, P2 puts real spiral climbs in frozen play: 0.2.
- A first star from this line within a week of compute: 0.05; it needs the direction channel and the King generator too.
