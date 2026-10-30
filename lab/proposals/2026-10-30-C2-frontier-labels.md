# C2: frontier labels for the sense (10-30 evening; the owner asked for a significant improvement)

Status: built and traced (Q4-C2-trace); the learning card Q4-C2 waits for the owner's decision, because Q4's text names a
different C2 (course-part reviews). Evidence under runs/lab/Q4-diag/ (evaluation-only telemetry, never in the loop); frozen copy R241.

## Where the climb is lost (measured on C1's learn arm, R240)

1. **The agent parks in a safe dead end, not at the bottom of the path.** Its "foot" is a grassy hillside on the mountain's
   south-east side (26 body-hours there in C1, 0 deaths). The spiral path starts from the trench on the west, where Mario takes
   0.85 hits a minute and the hazard rose over the run (deaths/route.json, bob_topdown.jpg, peek_zones.jpg).
2. **Terra sees the way.** Inside whole-life reviews it rates the climb 47-58, the path start 42-44, the hillside and white slope
   about 37, the trench 32 (terra/report.json; climb_b24_rev7_all.jpg looked at: monotone with progress). The within-review zone
   order is 0.92-1.00.
3. **The sense copies Terra everywhere except the frontier.** Within-review agreement 0.87; but the final sense rates the path
   (3.3) and the climb (2.8) below the hillside (4.25), and q4_parent's sense had rated body 24's climb 4.6 before C1 forgot it
   (sense/audit.log, terra/sense_eval.json, surgery/learn_final.json flags).
4. **Why it fails there:** 39 of 58,803 stored pairs held a climb or slope anchor; the only two climb reviews were 2 of 701; body
   24's left the newest-200 pool. Half the stored pairs were "equal" by design, so a 25-point climb weighed a 2-point step.
5. **The features can carry it once labels count.** Linear readouts on frozen features, held out by review: the climb stays
   below the foot under every label scheme (one climb review does not teach another - each stretch needs its own labels). In
   sample, 25 percent label weight on the climb reviews lifts the climb above the hillside (+0.58, 93 percent of pairs) and
   leaves the trench untouched (-1.26 vs -1.20) (upweight/fit.json).
6. **Frontier lives exist but go unreviewed:** about 59 training lives reached the start of the path in 3 hours, 4 climbed, 2
   climbs were reviewed; picks by the sense's own peak cannot find what the sense does not rate (deaths/approach.json).
7. **Novelty finds them, the right kind:** distance in the world model's state to other reviewed frames puts every climb frame at
   the 97-100th percentile (AUC 0.98-0.99); the ensemble disagreement is at chance (0.53). Ranking reviews by the novelty of their
   top-rated frames, among reviews whose top rating reaches the pool median, puts both climb reviews in the top 32; ranking by
   Terra's absolute top rating does not (1 climb in 32; Terra's scale drifts across reviews) (repr/novelty_report.json,
   reserve/score.json).
8. **The rest of the machine works:** no dead or saturated units; credit rises about 60 s before course-entry pay; the actor is
   not frozen at the hillside (stick entropy 1.88); 88 percent of the actor's update is self-imitation and the reward head is
   silent in imagination (max 0.02), so real paid returns are what change behaviour (surgery/learn_final.json, critic/).
9. **The reward rule is the second lever, not the first:** replaying C1's logged sense, both the current rule and a session
   high-water mark pay the hillside at least as much as a climb (8.4 vs 4.0; 8.5 vs 7.2) - the sense decides. Under the death
   forfeit the climb is worth trying from the hillside only if it pays 7.4 sense above it, but from the route about +0.1
   (deaths/task3_risk.json, ratchet/ratchet.json).

## The change (one part: how Terra's reviews become the sense's labels)

- **Soft labels** (--ps-tau 5): any two anchors of one review at least 5 s apart, labelled sigmoid(rating difference / 5), so the
  sense's difference fits Terra's; tau 5 matches the present scale.
- **Frontier reserve** (--judged-front 32 --judged-share 0.25): every 5 minutes the learner keeps the 32 reviews whose top-rated
  frames are newest to its world model, beyond the newest-200 cap, and draws a quarter of each sense batch from them. As climbs
  become common they stop being new and the reserve moves on.
- **Anchors where Terra rates highest** (--judge-top 8) and **nearly every life reviewed** (--judge-review 16 per round).
- **Sense pre-training** (--ps-pre 2000) on the boot pool so payments carry the frontier from the first minute.
- Model surgery (scripts/surgery.py, D038) at the first window and the end of every run.

General: nothing names the game; Terra's own milestones and ratings are the only game knowledge; novelty is the agent's own.

## What comes next if C2 moves route-to-climb but lives still park on the hillside

The reward rule (forfeit and discount make risk at the frontier expensive), and memory: the world model's state forgets in about a
second, so a cliff wall on the path and in the trench look alike (repr/climb_neighbours.jpg); the sense, the critic and the actor
would all gain from a longer context.
