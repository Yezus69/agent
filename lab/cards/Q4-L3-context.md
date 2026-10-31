---
id: Q4-L3-context
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The climb views are ambiguous on their own (R246), but where Mario came from tells them apart - adding the mean of the same life's two previous anchors (about 30 s of history) to each anchor's features lets a linear readout of Terra's within-review ratings rank a held-out climbing life's climb above the parking hillside and above its own trench.
falsifier: The bar of Q4-L3-unseen and Q4-L3-repr, fixed before any score - for each of the three held-out climbing lives (c0267 body 24, c0764 body 9, c0964 body 8), a ridge readout trained on every other review must put the held-out climb anchors' median above the pool's east-hillside median and above the same life's trench median, and for body 24 above its own foot; a representation passes only with 3 of 3. Representations - the world model's state plus its 30-s context, and DINOv3's mean patch plus its 30-s context. Decision rule - if a context representation passes, the next change for link 3 is a sense that reads a running summary of the life's recent states; if neither passes, link 3 cannot pass with history this short either, and the owner decides between a longer memory and learning the climb stretch by stretch from reviews.
primary: none - an instrument; held-out lives passing, of 3, per representation
base_rate_source: R246
base_rate: 0
effect: none - an instrument; without context the world model's state passed 0 of 3 and DINOv3's mean patch 1 of 3 (R246)
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1
stop: a crash; otherwise both representations
arms:
  - name: context
    what: Q4-L3-repr's protocol and pool; each anchor's features concatenated with the mean of the features of the same review's two previous anchors (anchors are about 15 s apart; the first anchor uses itself) - the history a live agent has from its own recent frames
command: |
  C=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/repr_heldout.py --ckpt $C/Q4-C1/20261030-120852/learn/learner.pt --judged $C/Q4-C2-boot/learn_sel --judged $C/Q4-C2-trace2/20261030-184531/learn/judged,own --zones $C/Q3-review2/20261030-095014/rev --zones $C/Q4-C1/20261030-120852/learn --zones $C/Q4-C2-trace2/20261030-184531/learn --held c0267.npz,c0764.npz,c0964.npz --reps world_model+context,dino_patch+context --device cuda:0 --out ../context.json > ../context.log 2>&1
---

**Why.** Terra rates frames with the whole life in view ("what happens before and after a frame tells you where it is"), and the
agent's state remembers about a second (RSSM update gate 0.31). Q4-L3-repr found the climb and the trench alike in every single-frame
representation. This tests the cheapest form of memory before building one: the same readout, with 30 s of the life's own history
appended. History comes only from the agent's own frames, so it is available live.
