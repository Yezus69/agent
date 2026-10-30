---
id: Q3-terra-review
question: Q3
kind: offline
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Shown each moment inside its whole life - the life's frames in time order (96 spread over the life plus the moments asked about), the brief, the star name and the milestones it wrote itself from the brief, under a reviewer's instructions at high effort - gpt-6.1-terra rates progress well enough to pass the bars that R228's two-moment harness missed, on the same moments.
falsifier: Any bar fails, each pair scored from the progress Terra gave its two moments (ties count as errors) - lobby below painting room accuracy below 0.85; in-course (summit-distance gap >= 3000) accuracy below 0.85; hub accuracy below 0.90; same-progress false preference (the two moments' progress differs by more than 5) above 0.20; within-life accuracy below 0.80 or not above the time baseline (later is further) on the same pairs; repeat consistency (20 of the lives reviewed twice, mean Spearman of the two passes over the life's frames) below 0.90.
primary: The six rates on R228's own pairs (runs/lab/Q3-terra-history/pairs.json; 333 of its 352 moments, in 169 lives; moments in the 16 dev lives excluded), plus on every reviewed frame against the evaluator's zones - pooled Spearman with the zone order, lobby-vs-painting-room AUC, within-life zone and in-course pair accuracy.
p_success: 0.5
codex_budget_pct: 4
stop: Every life reviewed once (and 20 twice). Earlier only for a broken instrument (a looked-at sheet that does not show the life's frames in order, more than 5 percent failed calls) or the weekly Codex meter at 80 percent (D031).
arms:
  - name: review
    what: gpt-6.1-terra, effort high, reviewer base instructions (scripts/terra_review.py BASE), its own milestones (runs/lab/Q3-terra-review/dev/rubric/rubric.json, written once from the brief and the star name before any review), 96 frames per life spread evenly in time plus the pair moments, sheets of 4 x 3 frames at 384 x 288 labelled with frame number and seconds since the life began, one call per life
  - name: control
    what: R228's two-moment answers on the same pairs (history arm - lobby 0.81, in-course 0.875, hub 1.00, false preference 0.016, within-life 0.58); the time baseline (later is further) on the within-life pairs; chance 0.5
trace: lab/cards/Q3-terra-review.trace.md
command: |
  R=/home/yezus/agent/runs/lab/Q3-capture/20261029-212652
  T=/home/yezus/agent/runs/lab/Q3-terra-review/test
  D=/home/yezus/agent/runs/lab/Q3-terra-review/dev
  ~/venvs/gpu/bin/python scripts/terra_review.py build --runs $R/a,$R/b --out $T --pairs runs/lab/Q3-terra-history/pairs.json --exclude $D/lives.json
  cp $D/rubric/rubric.json $T/rubric.json
  ~/venvs/gpu/bin/python scripts/terra_review.py ask --runs $R/a,$R/b --out $T --effort high --rubric 1 --frames 96 --workers 6
  ~/venvs/gpu/bin/python -c "import json; L=json.load(open('$T/lives.json')); json.dump(L[:20], open('$T/repeat_lives.json','w'))"
  mkdir -p $T/repeat && cp $D/rubric/rubric.json $T/repeat/rubric.json
  ~/venvs/gpu/bin/python scripts/terra_review.py ask --runs $R/a,$R/b --out $T/repeat --lives $T/repeat_lives.json --effort high --rubric 1 --frames 96 --workers 6
  ~/venvs/gpu/bin/python scripts/terra_review.py score --runs $R/a,$R/b --out $T --pairs runs/lab/Q3-terra-history/pairs.json --delta 5
---

**Why.** The owner (10-30): "Terra as a judge is very competent ... its probably how you tested the judge or the harness. figure out
how to use Terras intelligence." He is right on the record: R228's harness gave Terra two short clips per call under the Codex
coding-agent system prompt, with an instruction to answer only JSON and to say "equal" unless one moment was clearly further along;
Terra used a median of 25-69 reasoning tokens per answer, and 12 frames shared about 1,400 image tokens. docs/FAILED.md had the
lesson since 10-03 ("Thin System 2 probes give false negatives ... whole episodes in time order work, Sol 0.67; shuffled -0.01").

**Dev (16 lives of the capture, none in this test; runs/lab/Q3-terra-review/dev; telemetry for scoring only).** One call per whole
life, scored against the evaluator's zones: lobby-vs-painting-room AUC, within-life pair accuracy across zones, within-life
in-course pairs (summit gap >= 2000), pooled zone Spearman -
- plain (48 frames, high effort, reviewer instructions): 0.998, 0.966, 0.714 (42 pairs), 0.893
- milestones written by Terra first: 1.000, 0.981, 0.714, 0.921
- extra-high effort: 0.998, 0.972, 0.714, 0.876
- 96 frames: 0.977, 0.988, 0.966 (203 pairs), 0.893
- the old harness's instructions at medium effort: 0.939, 0.963, 0.786, 0.862
- milestones + 96 frames (this test's arm): 1.000, 0.992 (2,933 pairs), 0.995 (203 pairs, no ties), 0.928
The whole life in time order is what matters; effort and instructions add little. The equal tolerance (5) is from dev: moments of
different lives within 300 units differ by more than 5 in 0.7 percent of 1,084 dev pairs (more than 3 in 5.4 percent).

**The milestones.** Terra wrote them once from the brief and the star name (dev/rubric/rubric.json): grounds, lobby, the Bob-omb
painting room, star select, the battlefield entrance, across the lower battlefield, climbing the mountain, the summit, the king
defeated, the star collected. Our code names nothing in the game; the milestones are the thinker's prior (H2 "priors yes"; D009,
D031), generated by the same code for any star the agent's own select screen shows. The owner may rule otherwise.

This card neither plays nor trains; it runs directly under its Codex budget and is committed before any test call.
