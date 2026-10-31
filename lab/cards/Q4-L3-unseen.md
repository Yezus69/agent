---
id: Q4-L3-unseen
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Link 3 of lab/proposals/2026-10-30-six-links.md - a sense trained as in C2 (Huber regression on rating difference / 5, a 32-review novelty reserve at a quarter of each batch, the old pairwise chunks by Bradley-Terry) on reviews that hold no frame of a given climbing life rates that life's climb anchors above the hillside where the agent parks and above its own trench, and above its own path foot where Terra itself separates the two.
falsifier: The pass bar, fixed before any sense score is computed. Held-out lives are every reviewed life with a climb anchor (on the mountain, within 5,000 of the summit plateau, y at least 1,600, after the landing; telemetry for evaluation only) - C1 body 24 (c0267, 6 climb anchors), C1 body 9 (c0764, 3), C2-trace2 body 8 (c0964, 15); the fourth reviewed climbing life, trace2 control body 10 (c0981), has no climb anchor (2 climb ticks between anchors), so the proposal's 3 of 4 becomes 3 of 3. For each held-out life, with a fresh sense head trained 6,000 updates on the C2 boot pool plus trace2's learn reviews minus that life's review, FAIL if the median sense of its climb anchors is at or below the median sense of the pool's east-hillside anchors (within 5,000 of the summit, x at least 4,500, y below 1,450, other lives), or at or below the median of the same life's trench anchors (after the landing, farther than 5,000, y below 150, z below 4,000); and for body 24 only - the one life where Terra rates its climb more than 1 point above its own foot (54 vs 44; bodies 9 and 8 are 1.0 below, inside Terra's tie band) - FAIL if at or below its own foot median. PASS only if no life fails. Reported beside it, not deciding - the same folds started from C1's final sense with 2,000 updates (C2's own start), a control with ratings permuted within every review (expected to fail), and an in-sample fit.
primary: none - an instrument; held-out lives passing the bar, of 3
base_rate_source: R243
base_rate: 0
effect: none - an instrument; in R243 the pre-trained C2 sense rated climb anchors it trained on at 4.12 vs 2.68 at the foot (in sample)
exposure_body_hours_per_arm: 0
p_success: 0.2
codex_budget_pct: 0
max_hours: 1
stop: a crash; otherwise the three folds, the control and the in-sample fit
arms:
  - name: heldout
    what: per fold, a fresh 128-unit sense head (C2's shape) trained 6,000 updates on frozen features of q4_c1_learn's world model (4 sampled z per window, as C2's pre-training draws them; batch 64, AdamW 3e-4, weight decay 0.05) over C2's boot pool runs/lab/Q4-C2-boot/learn_sel plus Q4-C2-trace2's 50 learn reviews, minus the held-out life's review; reserve rescored per fold by the novelty of each review's top-rated anchors; then the held-out life's anchors scored
command: |
  C=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/sense_heldout.py --ckpt $C/Q4-C1/20261030-120852/learn/learner.pt --judged $C/Q4-C2-boot/learn_sel --judged $C/Q4-C2-trace2/20261030-184531/learn/judged,own --zones $C/Q3-review2/20261030-095014/rev --zones $C/Q4-C1/20261030-120852/learn --zones $C/Q4-C2-trace2/20261030-184531/learn --held c0267.npz,c0764.npz,c0964.npz --device cuda:0 --out ../heldout.json > ../heldout.log 2>&1
---

**Why this test.** The six-link checklist (lab/proposals/2026-10-30-six-links.md, the owner's direction: no run longer than an hour
until links 3-6 pass) asks whether the C2 sense pays a climb it never saw. In the live run a new stretch of the path will always be
unseen first; if the sense only pays reviewed views, the climb has to be found and reviewed piece by piece before it is paid.

**Prior evidence, looked at before this card (so the forecast is low):** on frozen features, linear readouts trained without one
climb review did not lift it (runs/lab/Q4-diag/upweight/fit.json held-out folds -1.21 and -1.46; Q4-diag sense agent: one climb
review does not lift the other, at most 13 percent of foot anchors below); every climb frame's nearest neighbours in the world
model's state are trench and field frames. New here: the C2 recipe itself (MLP head, Huber, reserve), and a third climbing life
(trace2's body 8, the same crevice ledge as body 9). Forecast PASS 0.2 - body 24's spiral climb is unlike the two ledge climbs.

**If it fails** (the proposal's options, each tested alone): Terra's place words as a place sense; a representation fix checked at
the frontier (token codec, encoder).
