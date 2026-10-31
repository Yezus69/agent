---
id: L0-hud2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: A counter reader refit with mislabelled single digits dropped (frames that match another digit's glyph template far better than their own label's) and with synthetic two- and three-digit coin counts composited from the game's own median glyphs at the measured digit spacing reads real two-digit counts it never trained on.
falsifier: Real two-digit coin frames (10, 13, 15; all held out of training) read exactly in fewer than 80 percent; single-digit held-out coin reads worse than the first reader's 0.88; synthetic held-out three-digit reads below 90 percent.
primary: none - an instrument; held-out exact reads in fit.jsonl
p_success: 0.6
max_hours: 1
codex_budget_pct: 0
stop: when the fit finishes; earlier only for a crash
command: |
  ~/venvs/gpu/bin/python scripts/lean_fit.py --out $LAB_RUN/fit --device cuda:2 --hud 2 --hud-steps 8000 --place 0 --bc 0 > $LAB_RUN/fit.log 2>&1
---

Owner override D040. The glyph templates are medians of labelled frames' digit boxes (the HUD is drawn identically every frame, the
scene behind it varies), the mask the pixels whose colour barely varies across those frames, the spacing the shift that best matches
the second digit of the 73 real two-digit frames. Nothing here is written by hand except the box size and the search range.
