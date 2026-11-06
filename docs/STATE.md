# State (core, 2026-11-06 evening): deep diagnosis done; act values learned from outcomes built; no long run under the owner's 50% bar

## Where the system stands (the truth, with sources)

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate'). Frozen weights, no LLM: 8 real-time stars in 946 body-h
  (R407 2, R410, R412 2, R424, R426, R430; the audit recount adds R412's two). Training with Terra: 9 in 1,187 body-h. No rung passed.
- **No second star** in 161.5 holder body-h; holders never above y 1,601 (summit 4,193).
- **H7 (D054):** skill is read from frozen weights from power-on, no LLM; LLM calls per body-hour must fall in training.

## The 11-06 morning audit (R432; runs/lab/audit-2026-11-06/audit_and_verify.json)

- No run since the O11 night improved frozen play; P(pound | post top) 0.118 in all 18 frozen arms. Causes: the policy copied an
  uninformative planner, the dreamer and goal head pushed still, the critic memorised, own pay (a place rater) is 83-96% of
  reward. Reliable frozen metrics: post-top lives per body-h and 300-u lives per life (pounds vary 2.5-3.2x between reads).

## core-learn (branch core-learn -> core; design lab/proposals/2026-11-06-core-learning.md)

- **Credit:** lambda returns at train time (0.98, the r[t+1] convention), continuing through deaths. Advantages are GAE against
  the play-time value stored per row (vp), with a MAD-robust AWR scale.
- **Policy:** planner copy off (--kl 0); the drift's cause, the imagination-consistency term, deleted (R437-R439); dreamer
  deleted; goal imitation weighted by reach advantage; event head on Terra-checked steps only.
- **Precise acts:** an efference copy of the last 8 presses feeds the policy (zero-initialised) in play and in imagination.
- **One behaviour:** Terra teaches only through labels (ratings, checked steps, advice). Its runtime steering is deleted; training
  plays as frozen play does. Travel uses no forced still candidates.
- **Second star:** own pay, the lost rule, frontier tries and check anchors use lives of bodies holding as many stars.
- **Fixes:** lost clock per life; full death price on resume; frozen reads refuse training memory; lab.py stop waits for the
  save (D057). Tests: 368 pass.

## Today's checks (0 Codex)

- Drift to standing still: caused by the policy's imagination-consistency term (R438), deleted; live check R439 SP
  (far-travel P(still) 0.225 -> 0.132). R435's planner-copy reading was wrong (R437). O25-learn/O25-frozen stopped by the
  owner (R440, R441 NR). The owner, 11-06 13:44: no long run until the odds of several different stars pass 50%.

## The deep diagnosis (11-06 afternoon; runs/lab/deep-2026-11-06/findings.json, five measured reads)

- **One rule fits the whole record:** skills improved only where the outcome was frequent and self-sensed at the act's time
  scale (castle entries R174, review-paid navigation R237); every precise act failed by an unsensed, too-rare or
  uncontrasted outcome.
- **Post funnel (635 frozen body-h):** near the post 7,452 lives -> on top 342 (4.6%) -> pound 105 -> release 11 -> star 5.
  Near the post the agent hops in place with the stick neutral (84-93%): practice runs Terra's 'A then Z, stick still' beside
  the post, where it can never count (97% of near-post pounds). Aimed jumps reach the top 8x more often (15.4% vs 1.8%). On
  the top 62% of decisions press nothing; A+Z or A-then-Z succeed 58-68% but are chosen 11%.
- **No outcome for the pound:** own pay is the same for pounding the post and landing on it; the event head is a red-coin
  detector (a red coin sits on the post top); the peak rule pays the 3rd pound least; checks were screened by progress rise
  (--screen 0.8) and a pound raises it +0.18, so only 6/26 held-out pounds were ever checked.
- **The policy's state has the cues** (ridge on held-out bodies: airborne 0.971, on top 0.981, height R2 0.936); the world
  model cannot imagine the act (jump-then-pound = standing within 1 s; 212 on-top rows in 1.8M); event and reward senses
  memorised the trained pounds (0.62 seen vs 0.21 held out).
- **Second star:** holders replay the first star (62-63% of their frontier and tries at the stake; 87% of their deaths Chomp
  bites); 0 steps of any other star in 191 holder body-h; the only new course reached is Whomp's Fortress (54/59 visits fall off
  the spawn lawn within 80 s), its boss needs the agent's most frequent move (ground pound).

## Built from it (2efae246)

- **Act values kept in weights:** a Q head over practice moves trained on each attempt's real return (only the tried move
  learns); practice picks moves by it mixed with the advice prior, the same in training and frozen play. Per-run PUCT deleted.
- Not yet: unscreened checks for attempts at decisive states (flag --screen 0), exposure at the decisive state (the post top
  is visited about once per body-h), holder grading toward new ground, offline consolidation of all stored attempts.
- **Offline consolidation (R442, R443 VN):** stored play holds about 35 on-top decisions per 50 body-h, so offline act values
  change nothing; the critic values the post area -0.5 (far +0.11).
- **Coached run (R444 VN, stopped at 30 min for spend, meter 76 -> 77):** Terra asked only where the agent cannot sense the
  outcome (--ask-gate) found nothing to teach: the agent stood on the post top 21.5 s in 28 body-h (0.75-1.13 s per body-h in
  every run today) and Terra verified no pound. Terra's own frame ratings rate the top only +1-3 over beside.
- **Why the agent never stands on the top:** the frontier merges places 5 s of travel apart, folding the top into 'beside the
  post' (89.6% of on-top frames above the merge threshold), although the agent's embedding separates them (nearest-neighbour
  0.989). --front-fine keeps the frontier's best places 1 s apart; O28-fine tests it frozen, 0 Codex.
- **Odds (calibrated):** several different stars from a long run today under 5%. A reliable first star needs the act loop to
  learn the top act and aimed jumps; a second star needs the same loop in new ground. See the next step in chat.

## Earlier and learned state

- The start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt.
- Bridge arms for frozen reads: O11-6 net.pt and O13-refit v12.
- Tools: frozen_read.py, post_read.py, top_read.py, still_read.py, one_surgery.py (value_corr now against lambda returns).
- Not solved here: search that ranks same-state alternatives (action-contrastive training on same-state variants, options
  scored by paid outcomes); Terra calls falling by construction; the Frontier's dead pin and advice code.

## The owner's direction (11-05, 11-06)

The agent must learn to play and beat any game from its own experience, getting better over time; learning is the heart. Terra
teaches during training; the trained network plays alone (H7); dependence must fall. One complete system learning together; only
DINOv3 frozen; simple beats complex; no brittle per-scene logic; after one star, the same system gets another.
