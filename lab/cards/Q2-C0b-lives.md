---
id: Q2-C0b-lives
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, Q2 C0'-b, the fresh lives head of D016)
charter: e33685e62074
hypothesis: A fresh HUD head (couch/agent/hud.Head, trained from scratch on lives only) fitted to Sol's readings of up to 6,000 own frames from 52 bodies reads the lives count on 12 held-out bodies at least as well as reader_v8, including the digit 1 that reader_v8 misreads, and the declared death rule run on its per-tick column keeps R038's recall and precision.
falsifier: On the held-out bodies the new head's exact agreement with Sol is below reader_v8's, or below 0.9 on frames where Sol reads a lives count; or the death rule on its column misses more health deaths, or calls more false deaths, than on reader_v8's column for the same bodies. As an instrument it fails on a traceback, Sol self-agreement below 0.9 on the double-labelled frames, the meter rising more than 1 point, or a test sheet on which Sol's own readings are wrong in more than 2 of 24 tiles.
primary: exact agreement with Sol's lives reading on up to 1,200 held-out frames (new head and reader_v8, overall, where Sol reads a count, and per value); death recall (health deaths, telemetry for evaluation only) and precision with each column on the 12 filmed bodies
effect: none (an instrument; D016 replaces reader_v8 as the lives sense before C1)
base_rate: R038 reader_v8 column, 321.9 body-h - death recall 128/133 health deaths, precision 132/133 by film; reader_v8 misreads the digit 1 on Q2-C0e-restarts' own rows
base_rate_source: R038
exposure_body_hours_per_arm: 9.4
max_hours: 2
codex_budget_pct: 1
arms:
  - name: new head
    what: hud.Head fitted on Sol labels (gpt-6.1-sol, low effort, the config's hud_prompt over sheets of 8 own frames upscaled 2x) of up to 6,000 1-Hz frames drawn at random from the 52 bodies that were not filmed in R039's two runs and R037's two lock-step runs; lives targets only, blank when Sol reads none, 6,000 steps
  - name: reader_v8
    what: runs/k1/hud/reader_v8.pt as stored and as read on the same frames (the reader D016 replaces)
p_success: 0.6
stop: the labelling stops once the weekly meter is 1 point above its start; stop the run only for a crash, a constraint breach or spend
trace: the run logs under runs/lab/Q2-C0b-lives/
command: |
  set -e
  R="/home/yezus/agent/runs/lab/Q2-C0d-free/20261025-211018/a /home/yezus/agent/runs/lab/Q2-C0d-free/20261025-211018/b /home/yezus/agent/runs/lab/Q2-C0e-restarts/20261025-202045/ls_a /home/yezus/agent/runs/lab/Q2-C0e-restarts/20261025-202045/ls_b"
  ~/venvs/gpu/bin/python scripts/lives.py label $R --out .. > ../label.log 2>&1
  ~/venvs/gpu/bin/python scripts/lives.py train --out .. --device cuda:1 > ../train.log 2>&1
  ~/venvs/gpu/bin/python scripts/lives.py rescore $R --out .. --device cuda:1 > ../rescore.log 2>&1
---

## Data and split (own frames only; telemetry opens only in the rescore, for evaluation)

- **Frames:** the 1-Hz keyframes every body keeps (`episodes/*.npz`), game view only by the store's own luminance flag
  (meter = 255 exactly when drive.py's luminance test fires; reader blanks are not dark), from four fresh f5_free runs: R039's real-time a and b (32 bodies x 20 min) and R037's lock-step
  ls_a and ls_b (32 bodies x about 100 game-min, lives down to 0). Pool: 197,377 training and 33,670 test keyframes.
- **Split by body:** the filmed bodies (a and b: 0-3; ls_a and ls_b: 0-1), 12 in all, are held out. Their films keep every tick, so
  the death rule can be rerun on a per-tick column. 1,200 test frames from them; 6,000 training frames from the other 52.
- **Labels:** Sol reads the existing `hud_prompt` (couch/configs/sm64.yaml, the H6 surface; no new per-game text) over sheets of 8
  numbered frames. Only `lives` is used: an integer, or blank when Sol says none is shown. 8 percent of frames are asked
  twice on a different sheet to measure Sol's self-agreement. Low effort: C0'-c's meter went from 0 to 2 in about 2,100
  medium-effort pointing calls, so 1 point buys roughly 1,000 sheets; this plan needs about 970. Primary and repeat sheets go out in one random order;
  the client stops itself at the meter's start + 1 (the meter reads whole points), so a cut leaves a random subset.
- **The head:** `couch/agent/hud.Head` trained from scratch (`hud.fit`, its shift and brightness augmentation) with every field
  but lives masked. Saved as `lives_head.pt` in the card's run directory. reader_v8 never pays the learner and does not label.

## How it is read

- **Accuracy:** exact agreement with Sol on the held-out frames, for the new head and reader_v8, overall and per Sol value (the
  digit 1 especially), and the training value counts. A 24-tile test sheet (16 random, 8 disagreements) with
  `test_sheet.json` beside it gets looked at.
- **The death rule rescored:** `scripts/senses.py score` with R038's declared rule and constant (c = 0.1252, uncapped), on the 12
  filmed bodies only, twice: once on the stored reader_v8 column and once with the new head's per-tick column swapped in
  for lives (dark rows stay dark). Report death recall (health and exit deaths), precision, deaths paid as arrivals and the
  counts by lives before the fade, with a 12-death sheet from the new column.
- **Pass:** the new head at least matches reader_v8 on held-out agreement and is at least 0.9 where Sol reads a count, and the
  death rule on its column misses no more health deaths and calls no more false deaths than on reader_v8's. Then C1 and the
  remaining base read load it as the lives sense (drive.py `--lives`).

## What it cannot show

- Telemetry has no lives field, so accuracy is against Sol, not ground truth. The death rule's truth is the health crossing
  and course exits, as in R038.
- Only f5_free play; f5_sol's base read reads lives with this head live, which is its fresh-play check.
