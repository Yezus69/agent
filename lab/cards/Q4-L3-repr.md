---
id: Q4-L3-repr
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Link 3's failure (R245) lies in the representation the sense reads, not in the views themselves - on the same anchor frames, raw DINOv3 features (its CLS token or its mean patch, before the agent's 64-channel linear token codec) let a linear readout of Terra's within-review ratings rank a held-out climbing life's climb above the parking hillside and above its own trench, where the codec's tokens and the world model's state do not.
falsifier: The bar of Q4-L3-unseen, fixed before any score - for each of the three held-out climbing lives (c0267 body 24, c0764 body 9, c0964 body 8), a ridge readout trained on every other review's anchors (rating minus its review's mean; ridge strength chosen by 5-fold cross-validation on reviews without a climb) must put the median of the held-out climb anchors above the pool's east-hillside median and above the same life's trench median, and for body 24 above its own foot. A representation passes only with 3 of 3. Decision rule - if a raw DINOv3 representation passes and the world model's state fails, the next change is a sense that reads DINOv3 directly; if no representation passes, the views are ambiguous to every representation in the system and the fix must come from context or from reviews region by region; if the world model's state passes too, R245's failure is the C2 recipe, not the input. Reported beside it, not deciding - the zone shares of each climb anchor's 20 nearest anchors from other lives, per representation.
primary: none - an instrument; held-out lives passing, of 3, per representation
base_rate_source: R245
base_rate: 0
effect: none - an instrument; R245 had 1 of 3 with the C2 sense on the world model's state
exposure_body_hours_per_arm: 0
p_success: 0.25
codex_budget_pct: 0
max_hours: 1
stop: a crash; otherwise all four representations
arms:
  - name: representations
    what: the same anchor frames (the 1-per-game-second 256x192 frames each run saved, at each anchor's tick, upscaled to the live 320x240) through DINOv3 (CLS 768, mean patch 768), through the agent's token codec (pooled 3x4 grid plus mean and std, 896), and the anchors' 32-tick windows through q4_c1_learn's world model (h and posterior-mode z, 1,536); the pool is link 3's - the C2 boot pool's reviews plus Q4-C2-trace2's learn reviews
command: |
  C=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/repr_heldout.py --ckpt $C/Q4-C1/20261030-120852/learn/learner.pt --judged $C/Q4-C2-boot/learn_sel --judged $C/Q4-C2-trace2/20261030-184531/learn/judged,own --zones $C/Q3-review2/20261030-095014/rev --zones $C/Q4-C1/20261030-120852/learn --zones $C/Q4-C2-trace2/20261030-184531/learn --held c0267.npz,c0764.npz,c0964.npz --device cuda:0 --out ../repr.json > ../repr.log 2>&1
---

**Why.** The checklist's option for a link-3 failure is a representation fix (lab/proposals/2026-10-30-six-links.md). The token
codec is a fixed linear projection of DINOv3's patch features to 64 channels (couch/agent/replay.py Tokens.encode), so it can drop
what tells a cliff wall on the path from one in the trench; the 10-30 Q4-diag probes found the climb aliased with the trench in the
tokens and the world model's state (AUC 0.009 and 0.008) but never looked at DINOv3 before the codec. A linear readout is used for
every representation so the comparison is about the input, not the head. Prior: every climb frame's nearest neighbours in the
world model's state were trench and field frames; the forecast is low.
