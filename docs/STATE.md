# State (core, 2026-11-10 morning): the critic that sees minutes ahead is built and read offline (R534); the pay the pooled learner had never saw the climb (R530); a place sense fit from the agent's own stillness beats the pooled tokens (R533). RUNNING: O106-told (true height as pay, quarantined diagnostic) and O107-seen (the still sense as pay, frozen twin), both end about 07:28

## The owner's direction (his words)

- 11-10, D063: "Build the critic that sees minutes ahead as the next step." and "significantly increase our odds of getting
  stars ... stay focused on fixing the core system". The D062 line continues: one mechanism, no LLM, judge or teacher (H7),
  the same code for every star; stars are the measure.
- Odds given and kept: a learned new star this session a few percent (none so far).

## What was found on 11-10 (R530-R535; all offline reads use true positions for evaluation only)

- **The pay never saw the climb (R530).** In O101-far the eight lives above 1,600 were paid 0, 0, 0, 0, 0.67, 1.04, 1.05,
  1.61 for place records against a median life's 0.2-0.9; a life's total pay ranked with its true highest point at
  0.12-0.35. So R526-R529 could not say whether the learner can climb. The pay rule (records against peers) was half of it.
- **Reach is decided inside a minute and a half (R530).** O102's two highest lives (2,741 and 2,735): stuck 40-50 s on a
  wall, then one directed run from the gate up the ball path in 55-90 s, both ended at about 2,740 by a ball or the edge.
  26 of 879 frozen course lives above 1,600, 8 above 2,000, none above 3,000.
- **How early a place can be reached is not a progress sense (R530; prior R200/R201).** Even from true positions it puts
  the climbing lives only in the top 0.2-20 percent: they arrive after 12 or more minutes of wandering.
- **The critic (R534, oracle read, quarantined).** Far (couch/agent/far.py): three layers of 1,024 on the standardized
  trunk state, the life's record and the sense now; two-hot values at 10, 33, 200 s; lambda-returns. On four held-out arms,
  agreement of the credit-weighted policy gradient across 16 groups of 8 bodies, deep / linear / no critic: 0.128 / 0.090 /
  0.087 at the old trace of 0.8 per decision; 0.213 / 0.191 / 0.131 at 0.5; 0.049 / 0.033 / 0.042 at 0.95; about 0.01 at
  0.99; bodies-shuffled -0.001. A critic lets the trace be short and the short trace is what replicates - this is why the
  minutes-long credit paths never agreed. It does not explain more of the 200-s return than the best linear critic
  (0.16-0.33 against 0.18-0.28). The gap in agreement grew with data.
- **The place sense (R533).** Still (couch/agent/far.py): eight pooled token statistics whitened by what changes while the
  agent's own stick is still, kept where far moments of one life differ; closed form. Held-out: near-far place AUC across
  lives 0.930 (pooled tokens 0.890), camera press against 300 units of travel 0.921 (0.870). As a pay (own records of the
  low tenth of its rarity): a life's pay ranks with true mountain height at 0.33 on average (pooled tokens 0.22); the five
  recorded lives above 1,600 rank top 1, 4, 12, 20, 56 percent (0, 3, 33, 53, 77). Weak sight, better than before. A
  first-person view still reads 0.2-0.75 SD rarer in it: the exploit to watch.

## The mechanism now (scripts/one.py Bouts, Dump, OwnRecord; scripts/far_train.py; 26 plumbing tests)

- Held decisions and pooled steps by agreement as before (11-09). New: --far (credit r + g V(next) - V(now) from the Far
  critic, re-read whenever the trainer republishes; pay alone until a critic exists), --pay-own (each rise of the life's own
  record on the pay sense, first valid reading pays nothing), --novelty-space still --spot, --dump (what the agent had each
  tick; -1 without tokens), --oracle-up (true height as the pay sense: DIAGNOSTIC, quarantined, H1/D004).
- far_train.py follows every pooled body's dump chunks, holds out every eighth body, publishes pool/critic.pt.
- Offline tools: far_fit.py (fit + agreement read), spot_fit.py (place senses), pay_read.py (a sense as a pay vs truth).

## Running, and exactly what to do next

- O106-told (runs/lab/O106-told/20261110-054448; 6 x 24 bodies, oracle pay, pretrained critic, trace 0.5) and O107-seen
  (runs/lab/O107-seen/20261110-054535; 5 x 24 bodies, still-sense pay, blank critic, + hold twin). Trainers were moved off
  cuda:2 at minute 5 (cards O106-trainer, O107-trainer; four processes had fallen to half speed). Planned end 100 live
  minutes; read climb.json and move.json, lives above 1,600 / 2,000 per course body-h over minutes 40-100 against the hold
  twin and O103-dump's five b09 arms (5 of 398 course lives above 1,600 in 55 course body-h).
- If O106-told climbs: the learner can; the sense is what is missing - O107-seen is the first pixel pay read against it.
- If O106-told does not climb although told the truth: the learner blocks (a linear layer on a frozen trunk, steps by
  agreement); next build is a deep actor fit centrally on the recorded states with the far critic's advantages.
- Nothing from O104-far or O106-told may be loaded outside an oracle card (the launcher refuses).

## How to run

- O106-told.md / O107-seen.md are the templates. Twelve processes of 24 bodies fit at 105-118 ms per tick; keep trainers
  off cuda:2 or at --rate 2. A script that trains must go through a card (the guard reads the file for .backward / optim).
- Reads: climb_read.py, move_read.py, pay_read.py, far_fit.py; scratch watch script in the session notes.

## Weights and data

- Start of every arm: runs/lab/O56-three/20261108-013218/merged (net.pt, writer.pt); the trunk state is 384 wide.
- O103-dump (runs/lab/O103-dump/20261110-043217, 99 GB): an hour of frozen held-pad play, nine arms, tokens + states + pads
  + pay + positions. Still sense: runs/lab/O105-spot/20261110-054020/fit/spot.pt, start memories under memory/.

## Still true

- 1 of 120 stars, never learned; no rung passed. Nothing has been within 2,500 of the summit; the boss is untouched.
