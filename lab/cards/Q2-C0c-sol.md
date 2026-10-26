---
id: Q2-C0c-sol
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, Q2 C0'-c)
charter: e33685e62074
hypothesis: Sol (gpt-6.1-sol, medium effort), shown the D008 brief and four frames of the last 15 s with no objective line, points the hands consistently enough that a head distilled from its answers on 12 bodies agrees with its answers on 4 held-out bodies better than a shuffled-label head and the mean heatmap.
falsifier: The 95 percent body-bootstrap interval of held-out hit48 (head minus shuffled-label head, or head minus mean heatmap) includes 0. As an instrument it fails on a traceback, a brief_sha256 in the log other than e154275c600da89241f349d8b040cbc2dcadb061ce5076e0e9af3c203c24c62e, any used answer whose tokens differ from its store row, fewer than 800 valid answers, the weekly meter rising more than 2 points, or a 24-answer sheet on which Sol's point does not match its target phrase in most tiles.
primary: held-out hit48 (the head's point within 48 px of Sol's on-screen point, or the same screen edge for an off-screen answer), pooled over 4 folds of 4 bodies, for the distilled head, the shuffled-label head and the mean heatmap
effect: none (an instrument; it decides whether the parent's goals come from f5_sol or from f5_free)
base_rate: the f5_dyn head under the per-star objective line, 6-fold by body over 1,674 answers - head 0.54, mean heatmap 0.18, shuffled 0.13 (runs/motor/propose/cv_final.log, before the lab; R034 for its provenance)
base_rate_source: R034
exposure_body_hours_per_arm: 16
max_hours: 2
codex_budget_pct: 2
arms:
  - name: f5_sol collection
    what: couch.agent.hands with runs/hands/f5/dyn.pt and --goals sol (Sol the only goal source; random chunks while no goal is held), frozen, thinker off (--point 0 --judge none --sol-audit 0), one lock-step process of 16 bodies paced at 10 Hz on cuda:0, fleet on GPU 2, 60 game-minutes, process seed 32001 (outside Q2's read list), one fresh run directory
p_success: 0.8
stop: Sol stops asking once the weekly meter is 2 points above its start (the hands then play random chunks to the end); stop the run only for a crash, a constraint breach, a first-window instrument failure or spend
trace: the run logs under runs/lab/Q2-C0c-sol/
command: |
  set -e
  ~/venvs/gpu/bin/python scripts/drive.py --run ../sol --learner /home/yezus/agent/runs/hands/f5/dyn.pt --learner-module couch.agent.hands --goals sol --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --minutes 60 --device cuda:0 --seed 32001 > ../sol.log 2>&1
  ~/venvs/gpu/bin/python scripts/distil.py ../sol --out .. --device cuda:0 > ../distil.log 2>&1
---

## What runs

- **The prompt.** `couch/agent/hands.py` `Sol` restores 5ad5143's `review.Pointer`: the brief, then the pointing request, with
  the `CURRENT OBJECTIVE:` line removed and "progress toward the brief's objective" in its place. `review.BODY` is not used.
  Same model (gpt-6.1-sol), effort (medium), frames (15, 10, 5 and 0 s back, upscaled 2x), schema and schedule (every 120
  ticks, or 30 when idle, one call in flight per body) as dv1 and dv2, which made 1,158 of the f5_dyn head's answers.
- **The brief.** `couch/configs/sm64.yaml`, D008's manual-level text: 1,615 words, sha256 `e154275c...c24c62e`, frozen by this
  card and shown to the owner before launch. `hands.load` prints the hash it was given.
- **The hands never wait.** No goal is held while an answer is out, so the planner idles on random chunks. An answer voided by a
  reset is logged (`live: false`) but not steered to. Expected answers: about 6 per body-minute at dv1's rate, about 5,700 in
  the hour unless the meter stops it first. The card's 2-point cap is enforced in the client (`max_weekly = start + 2`, meter
  read every 100 calls).
- **The distillation** (`scripts/distil.py`, tracked, writing only under this card's run directory; `runs/motor/propose/*` is
  untouched). Each answer's tokens come from the run's store at the asked tick, offsets -4 to +2, checked byte for byte
  against the token hash the hands logged at the ask. motor.Head, 3 frames, width 96, dropout 0.5, 15 epochs, sigma 1, shift
  augmentation of up to 2 ticks: final.py's recipe for head_final.pt. Folds: 16 bodies in 4 random groups of 4 (seed 0). The
  shuffled-label head trains on permuted labels with the same recipe. The mean heatmap predicts the training folds' most
  common class. Scored with the deployed group rule (`Head.point`).

## How it is read

- **Pass:** both 95 percent intervals (4,000 body resamples of the paired per-answer hits) lie above 0. Then the parent's
  goals come from `head_final.pt` of this run (f5_sol), and C0'-d's f5_sol half reads it. Otherwise the parent is f5_free
  (D016).
- **Reported beside:** hit48 on screen and off screen, NLL, the on-screen share, ticks from ask to answer, the live share,
  answers per body-minute and the meter at start and end.
- **Names** (the card's declared rule, scored by `distil.names` on Sol's `target` phrase, never used for anything else): course
  = a course name from the game's own `text/us/courses.h`, as whole words after lowering and dropping punctuation; star =
  `\bstars?\b`; object = `chain chomp|\bchomp|\bstake\b|\bpost\b|king bob-omb|big bob-omb|koopa the quick|king whomp|whomp
  king|big boo\b|\bmips\b|\beel\b|ukiki|wiggler|klepto|chuckya|big penguin|baby penguin|manta|big bully|king boo|piranha
  flower`. Report each share and any of them. This is a report, not a gate: Sol's knowledge of the game is a prior (H2), and
  R034's defect was the developer's objective line, which is gone.
- **The sheet:** 24 random answers (`distil_sheet.jpg`): Sol's point in red, the held-out head's in orange, Sol's target
  phrase at the top. Someone looks at it before the result is written.

## First window (protocol 4)

Within 5 minutes of launch: `sol/answers.jsonl` grows, at least 90 percent of answers are valid, `goals` in the log rises,
no traceback, `s2_weekly` at its start value, and the log's `hands_loaded` line shows the brief hash above.

## What it cannot show

- Whether f5_sol plays better than f5_free: that is C0'-d's base read on Q2's read list.
- Thinker-on play: not read here.
