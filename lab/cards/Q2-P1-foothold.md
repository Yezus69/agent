---
id: Q2-P1-foothold
question: Q2
kind: offline
author: claude-opus-5-5 (builder of the foothold pre-check; the owner approved this offline pre-check only, 10-26 - "Run the 2-hour offline pre-check only. No live runs and no change to Q2 until it passes and I decide.")
charter: e33685e62074
hypothesis: On the agent's own forced random chunks in the 142 body-h of Q2-era stores where R041's lives head ran live, a contrastive foothold critic f = phi(s, c)^T psi(g) learns which 2-s pad chunk puts the foot, by its own foot head, on a given screen point 1-3 s later, so that on held-out bodies it ranks the executed chunk above matched generator draws at the same state, beyond a pad-swapped twin, adds to Dyn's cost where Dyn is weakest, agrees with Dyn on flat ground, and loses its edge when the pairing is shifted by one decision.
falsifier: "Kill if any of (a) the executed chunk's mean within-state AUC against its 63 draws at 1-3 s on held-out bodies is below 0.65, or less than 0.10 above the pad-swapped twin's on the same pairs; (b) on held-out pairs whose chunk starts not standing (foot head P(standing) < 0.5), the combined score (Dyn's planner cost minus w times the critic, w the logistic weight fit on validation bodies, which are training bodies) beats Dyn's cost alone by less than 0.05 AUC, or either fitted logistic coefficient (Dyn's, the critic's) is not positive, so that w > 0 as the hypothesis states; (c) the critic's per-pair Spearman rank correlation with minus Dyn's cost over the 64 candidates, on flat goals (start standing, k <= 20), averages below 0.3; (d) the shift arm or the critic scored on shifted pairs lies more than 0.02 from the twin on the same pairs, or the two critic seeds differ by more than half of (a)'s margin."
primary: gate (a) - mean over held-out positive pairs (bodies i % 4 == 3, k 10-30 ticks) of the executed chunk's within-state AUC against its 63 matched generator draws, CI90 by chunk cluster
effect: critic AUC >= 0.65 and >= twin + 0.10 (frozen Dyn alone ranks the same held-out candidates at 0.572 in the pre-launch extraction count, which trained nothing)
base_rate: frozen Dyn 0.572 on the held-out candidates (pre-launch extraction, no training); trace subsets in R050 and R051
base_rate_source: pre-launch extraction-only pass over all 7 stores (frozen Dyn and Flow forward only, nothing trained), 0.5715 CI90 [0.519, 0.622] on 4,157 pairs in 103 clusters, reproduced by the reviewer; R050 and R051 are trace subsets
exposure_body_hours_per_arm: 141.6
max_hours: 2
codex_budget_pct: 0
arms:
  - name: learn
    what: the foothold critic, seeds 0 and 1 (phi on land.pooled GRU features plus the chunk's raw pads, psi on the goal's 3x3 token patch and its offset from the foot; InfoNCE, executed chunk against 63 fresh matched draws; 4000 updates of 256 pairs, best validation state kept, validation every 50)
  - name: frozen
    baseline: q2_parent_sol
    what: Dyn's own planner cost (Planner.dist over Dyn.rollout) on the same 64 candidates per pair
  - name: control
    what: the pad-swapped twin, trained identically with each executed chunk replaced by one fixed matched draw at the same state; and the shift arm, trained identically with each row's labels paired with the same body's next non-overlapping executed chunk
p_success: 0.4
stop: runs to completion (about 20-30 minutes); stop only for a crash, never on a gate value
trace: lab/cards/Q2-P1-foothold.trace.md
command: |
  ~/venvs/gpu/bin/python scripts/foothold.py --out .. --device cuda:0
---

Proposal: `lab/proposals/2026-10-26-foothold-critic.md` section 4. Gate (e) (event heads) is not part of this pre-check. Outputs:
`../foothold.json`, `../foothold.md`, `../sheet.jpg` (up to 12 held-out rows, one per chunk cluster: 6 ranked best, 6 worst, to be looked at) and `../critics.pt`.

## Data (own senses only; no telemetry is read)

- **Stores** (`scripts/foothold.py` STORES, 141.6 body-h): Q2-C0d-sol a and b (real time, f5_sol hands), Q2-C0f-trace learn,
  Q2-C1-trace learn and control, Q2-C1-learn learn and control. The two short real-time frozen reads of C0f-trace and C1-trace
  (`rt`, 2.9 body-h) are left out, which is how the proposal's 142 h adds up.
- **Rows.** A row is a store tick t whose 20 executed pads are one whole random idle chunk: trace.bin `src` 3 one tick earlier
  (the trace row describes the pad sent next tick; checked against the reproduced `Chunks` stream, 0.9995-1.0 agreement per store)
  and the pads equal the generator stream, with no dark tick in the chunk.
- **Positives.** For k 10-40, the points where the foot head says the foot stands again (visible, P(standing) >= 0.5), carried
  back to frame t by Flow through `motor.Labels` with k = 40, cut at any dark tick (fades, so deaths and level changes) and any
  flag (reset, scene cut, own-sensed lives drop). Points Flow loses or that fall off screen are dropped and the share reported.
- **Split.** Held out: bodies i % 4 == 3. Validation (early stopping and the weight w): bodies i % 8 == 2. Training: the rest.

## What changed from the proposal, and why

1. **Matched draws, and rows inside a segment share its rest.** The idle chunks are slices of 400-tick `Chunks.seq` blocks, not
   fresh `gseq` chunks, and a chunk that starts inside an idle run continues generator segments (up to 25 ticks) that the state
   already shows. Fresh draws would let the critic pick the executed chunk without any outcome: in the synthetic test an A-blind
   critic still scored 0.69 when every window was used with fresh draws. So each row's 63 draws come from the same generator
   given what the state can reveal: rows with no random pad in the 26 ticks before draw fresh blocks at the same block offset;
   other rows share the remaining ticks of the segment under way with all draws, and draw fresh segments after it. Rows whose
   segment covers all 20 ticks are dropped (no contrast). A chunk-only discriminator on the extraction scores 0.508 held out.
2. **Critic regularisation.** With fresh negatives and a fixed set of executed chunks, the critic memorises (the trace reached
   loss 0.07 in 100 updates). The critic keeps the proposal's form and size (0.44 M parameters) with dropout (0.2 on phi's input,
   0.5 on the goal patch, which passes a 16-wide bottleneck), early stopping on validation bodies every 50 updates.
3. **w** is fit on validation bodies (training bodies the critic did not train on), so the critic's training fit does not
   inflate it. (b) counts only when both logistic coefficients are positive: with w < 0 the combined cost adds the critic
   inverted, which is not the hypothesis (the first trace fit [6.94, -0.034], w = -0.49 px per logit).
4. **Definitions the proposal left open:** "flat goals" = start standing and k <= 20 (Dyn's own label domain); "one-decision
   shift" = the same body's next non-overlapping executed chunk (a later forced decision), both as a trained arm and as the
   learn critic scored on it.

## Size and reading

- Pre-launch extraction count (no training): 13,062 rows, 23,739 positive pairs (18,998 at 1-3 s) in 2,158 rows and 506 chunk
  clusters; held out 4,157 pairs at 1-3 s in 434 rows, 103 clusters. That is about 15 labelled forced chunks per body-hour,
  against the proposal's 540 per body-hour for the live design.
- A null arm's mean AUC varies by about 0.03 at 100 clusters (one chunk's rank among 63 draws is near uniform per row), so (a)'s
  0.10 margin sits about 2.4 standard errors of a difference away, and (d)'s 0.02 band is narrower than the noise between two
  null arms (about 0.04): the reviewer's simulation of a perfect null (independent ranks per window, optimistic; null-arm SD
  0.018) puts each (d) difference inside 0.02 with p 0.57 and both together at 0.32, so (d) fails a correct critic in about two
  runs of three. The paired CI90s are printed beside it and in the verdict line.
- Held-out pairs are concentrated: the top 10 of 103 clusters hold 37.5 percent (effective n about 42); validation, used for early
  stopping and w, has an effective n of about 17 (top 10 of 41 hold 72 percent). An untrained goal-blind score (minus the chunk's
  button ticks) already ranks the held-out executed chunks at 0.572 (0.488-0.510 on training pairs: cluster sampling, not a
  confound the critic can learn). It is printed beside (a) with the goals-shuffled critic and the per-window means.
- **Readings.** All four pass: the critic carries chunk-level credit worth a live test. (a) passes but the critic's AUC with goals
  shuffled across pairs (printed beside (a)) is within 0.02 of it: the edge is not goal-specific, read as a confound, not
  credit. (a) fails with the twin near 0.5: no foothold credit the critic can find in this data, or too little data (15 rows per
  body-hour); the proposal's next step is a sized forced-share experiment. (d) fails with its paired CI covering 0.02: noise of
  this size, reported as such (the verdict line prints the paired CI90s).
- **Builder's own estimate: 0.05**, below the proposal's 0.4 kept above as instructed. Basis: frozen Dyn already ranks at 0.572
  on these candidates, the trace's critic memorised 100 rows in 100 updates and agreed with Dyn at Spearman 0.04 on flat goals
  (10 clusters, noise), the data are about 35 times thinner than the proposal assumed, and (d) alone fails a correct critic in about two runs of three.
