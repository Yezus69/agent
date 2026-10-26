---
id: Q3-ground
question: Q3
kind: instrument
author: claude-opus-5-5 (grounder builder, a subagent of the Q3 build session)
charter: e33685e62074
hypothesis: The break between the thinker's words and the hands is words -> where, and it can be learned from own experience - a small head on the frozen DINOv3 ViT-B/16 patch tokens the body already computes every tick (the store's PCA-64 int8 tokens), conditioned on the thinker's own target phrase (EmbeddingGemma-2, 256-d) and trained only on the thinker's own points on own frames, re-finds the named thing on frames of bodies it never trained on, better than a phrase-blind head and better than carrying the thinker's earlier pixel.
falsifier: "Any of (a) held-out hit@10% (the head's point within 32 px = 10 percent of the 320-px width of the thinker's point), pooled over 4 body folds and 2 seeds, below 0.6; (b) the head's hit@10% minus the phrase-shuffled head's below 0.2; (c) on later frames where the thinker re-pointed the same target (consecutive point answers of one body, at most 30 s apart, EmbeddingGemma cosine >= 0.97), the head's hit@10% with the earlier phrase minus the better of STALE and FLOW carry below 0.2."
primary: held-out hit@10% of width (32 px) against the thinker's own point, pooled over the 4 body folds (held-out body indices {0,4}, {1,5}, {2,6}, {3,7} across all 8 arms) and 2 seeds; with (b) and (c) above as the pass bar
effect: head hit@10% >= 0.6 and >= phrase-shuffled + 0.2; on later frames >= the better carry + 0.2
base_rate: the carried target sat on the thing the thinker named in 3 of 24 looked-at tiles (R063); hands reached 3.1 percent of Sol's targets (R062)
base_rate_source: R063
exposure_body_hours_per_arm: 0
max_hours: 2
codex_budget_pct: 0
arms:
  - name: learn
    what: the grounder head - per-patch score = key(two Res blocks over the token grid + position) . q(phrase), softmax over the 300 patches, cross-entropy to a 1-cell Gaussian at the thinker's point; input dropout 0.5, AdamW 1e-3 wd 0.05, OneCycle, 15 epochs (at least 300 updates), batch 64, token jitter -2..+2 ticks in training, exact tick at test; the point is the probability-weighted mean of cell centres in the 3x3 window around the peak
  - name: control
    what: (i) the phrase-shuffled head, trained the same way with phrases permuted across training examples; (ii) prior-only, the mean label heatmap of the training folds; (iii) on later frames, STALE (the earlier point unchanged) and FLOW (the hands' own Flow carry of the earlier point replayed tick by tick over the stored tokens and pads, motor.Flow from the bound parent)
p_success: 0.1
stop: runs to completion (about 30-60 minutes); stop for a crash or a constraint breach; the script itself waits while the live run's ftp_p99 is above 50 ms
trace: lab/cards/Q3-ground.trace.md
command: |
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 19 ~/venvs/gpu/bin/python scripts/ground.py --out .. --device cuda:2 > ../ground_stdout.log 2>&1
---

## Kind

Written as `offline`; the launcher refuses non-instrument cards while Q3 is proposed and not ratified (check: "Q3 is not open:
only instrument cards run until the owner says 'ratify Q3'"), so it runs as an instrument for Q3's sync (R063). Its result
passes no rung either way. The trace (`lab/cards/Q3-ground.trace.md`, from Q3-ground-trace's log) is committed before launch, as
an offline card would need.

## Data (own play, own thinker; no telemetry is read)

- **Points.** Sol (gpt-6.1-sol): Q3-C0a-base windows a and b, `kind: point` answers, phrase = `target` ("what is at the point"),
  1,254 points. Terra (gpt-6.1-terra): Q3-body-trace, Q3-body-learn and Q3-body-learn2, learn and twin arms, answers with a
  `hint_x/hint_y` inside the frame and a plan, phrase = the first step's `do`, 2,194 points. 3,448 in all, 2,109 distinct
  phrases, 8 arms x 8 bodies = 64 clusters. Q3-body-learn3/4 (live or just stopped) are not used, so the set is fixed.
- **Coordinate convention.** Both prompts say: "a point on the LAST image ... in pixels of the ORIGINAL frame (half the position
  in the image you see; origin top left, x right, y down)"; the frame is 320 x 240 (`two.py`/`body.py` `hw=(240, 320)`,
  `body.parse` keeps 0 <= x < 320, 0 <= y < 240). Not relative 0-1000 (the 10-17 bias).
- **Which frame.** The LAST image is the NOW frame, `self.frames[i]` at the ask tick `t` = `asked` (`asks.jsonl` ticks
  [t-150, t-100, t-50, t], i.e. 15/10/5/0 s old). The point refers to the 0-s frame. Its tokens are the store's `tok.bin` row
  `t` (row index = tick, checked per example against `tick.bin`). The trace checks it on tiles (`two/tiles/<did>.jpg`, left
  half = the ask frame Sol saw) against the filmed frames at t-3..t+3.
- **Frames for the sheet and the 768-d check.** Bodies 0-3 of every arm but Q3-body-learn are filmed at 10 Hz
  (`episodes/*.npz` film_jpg, JPEG q80, 320 x 240): 1,567 of the points.

## Splits and numbers reported

- Body folds (primary), each fold holds out body indices {k, k+4} in all 8 arms; cross-run Sol -> Terra and Terra -> Sol.
- Metrics: median error in px and as a fraction of width, hit@5% (16 px), hit@10% (32 px), per thinker, per target kind
  (8 k-means clusters of the phrase embeddings, named by their three most common words; reporting only), the head with test
  phrases swapped among test examples, a body-clustered bootstrap CI for head minus shuffled and head minus prior.
- Learning curve: hit@10% at 10/25/50/100 percent of each fold's training labels (nested subsets), head and shuffled.
- Later frames: pairs as in (c); head (earlier phrase, and later phrase), STALE, FLOW (with the share where Flow's visibility
  fell below 0.5 or the point left the frame), the subset with no own-sensed camera cut between, the exact-phrase subset.
  Asks are at least 12 s apart (GAP 120 ticks), so the 2-10 s window the lead asked for has no pairs; the shortest is 12 s.
- Ceiling: Terra against Sol on the same 48 replayed frames (R064's pairs), hit@10% of one against the other.
- 768-d check on the filmed points: store PCA-64 tokens vs PCA-64 and full 768-d DINOv3 re-encoded from the film JPEGs (plus a
  phrase-shuffled 768 head), same folds, no jitter. It says whether the 64-d compression limits the head.
- Sheets: `sheet.jpg`, 24 random held-out filmed points (red = thinker, cyan = head, orange = phrase-shuffled head);
  `pairs_sheet.jpg`, 6 later-frame pairs (earlier frame; later frame with red = the thinker's new point, magenta = STALE,
  orange = FLOW, cyan = head). Looked at before the result is written.

## Sizing

The held-out set is every point once per seed (3,448, 64 clusters). With hit rates near 0.4-0.6 a 0.2 difference is about 8-10
cluster-bootstrap standard errors. The later-frame set has about 200 pairs in about 50 clusters (counted from the phrases only
before any training): a 0.2 difference is about 4 standard errors. The learning curve's smallest point trains on about 260 labels.

## Prior art (`scripts/lab.py prior grounder`, `heatmap`, `distil`) and what is different

- **P092 aim head (10-17, runs/hands/aim/REPORT.md)** distilled the local Qwen grounder (phrase -> point at 1 Hz, 23-54k labels)
  into a phrase-conditioned 10 Hz head: 22-26 px median, phrase-shuffled 2.2x the error, beat a 1-s Flow carry 45 px, dropped
  because gates 1-2 failed. Its curve: 2,852 labels -> 40 px, shuffle ratio 1.10.
- **R043 (Q2-C0c-sol)** distilled Sol's points into a phrase-blind head: held-out hit48 0.60 vs a shuffled-label head 0.12.
- **Hybrid pointer (S4 B2a, 10-20)**: a student re-pointing the stake hit within 25 px 0 of 227 frames.
- Different here: the labels are the thinker's own points under today's D008 brief (no extra model), the input is the token the
  body already has every tick, and the test is the one R062/R063 failed - re-finding the named thing on a later frame instead of
  carrying a stale pixel for 12-30 s.

## Forecast

The lead proposed p = 0.45. This card records 0.1, because of the prior art: P092's curve gives about 40 px median at the ~2,600
training labels per fold here (hit@32 px about 0.4), and R043 shows the frame alone predicts Sol's point (hit48 0.60), so a
phrase-shuffled head will be strong and (b)'s +0.2 is the unlikely part. (c) is likely to pass on its own: a pixel held still
for 12-30 s while the camera moves rarely stays on the thing.

## What it cannot show

- Whether the hands reach the re-found point or whether the thinker's targets get reached more often: no game runs.
- Generalisation to places never visited: held-out bodies play the same castle grounds and lobby as the training bodies.
- Truth: every px number is a distance to one thinker sample; Terra and Sol agree on the same frames within a median 17 px (R064).
