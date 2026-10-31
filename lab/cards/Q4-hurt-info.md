---
id: Q4-hurt-info
question: Q4
kind: instrument
diagnostic: oracle
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The health display is readable from the agent's own observation tokens (a probe on the 15 x 20 x 64 DINOv3 token grid reads the number of health units within one unit and its 1-s falls on land and under water) but is lost in the world model - its encoder embedding and its state [h, z] read it far worse - which is why the Terra-taught hurt head on the state cannot time hits (R278, R279).
falsifier: On held-out bodies 24-31, the token probe's 1-s fall AUC is below 0.95 on land or below 0.90 under water (the display is not in the tokens either, so no head on this observation can time hits and the hurt sense must rely on visible hit cues); or the state probe of q4_pay_learn reads falls within 0.02 AUC of the token probe (the state is not where it is lost).
primary: none - a quarantined diagnostic; held-out level accuracy (within one unit) and 1-s fall AUC, land and water, of probes on the tokens, the encoder embedding and the state, for q4_pay_learn and for R278's joint-trained world model
base_rate_source: R279
base_rate: 31
effect: none - a diagnostic of where information is lost
exposure_body_hours_per_arm: 0
p_success: 0.5
codex_budget_pct: 0
max_hours: 1
stop: a crash or NaN losses; otherwise the probes and the read
arms:
  - name: tokens
    what: a small convolutional probe on the token grid of one frame (no world model), trained on telemetry health units of bodies 0-19 of Q4-pay's replay (every 4th tick in play, class-balanced), read on all ticks of bodies 24-31
  - name: parent_encoder / parent_state
    what: the same probe target from q4_pay_learn's encoder embedding (3,072) and from its state [h, z] (1,536) computed by running the world model through each body's whole replay range as it ran live
  - name: joint_encoder / joint_state
    what: the same from R278's joint-trained world model (Q4-hurt2 joint/final.pt) - did training the hurt head inside the world model put the display into the state
command: |
  set -e
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  J=/home/yezus/agent/runs/lab/Q4-hurt2/20261031-122554/joint/final.pt
  ~/venvs/gpu/bin/python scripts/hurt_info.py --ckpts parent=$C/learner.pt,joint=$J --device cuda:2 --out ../info.json > ../info.log 2>&1
---

**Diagnostic only (H1, D004/D007).** Telemetry labels these probes, so their weights and numbers are quarantined under
runs/lab/Q4-hurt-info: never an input, label, reward, threshold, baseline or parent of anything. The result answers one question -
where between the screen and the agent's state the health display is lost - and passes nothing.

**Why now (ceiling test before iterating).** R278's Terra-taught head on the state catches half the land hits at 75 percent real
alarms and almost none of the air lost under water; R279 found that even telemetry labels on the state cannot time a hit. Its sheets
show the false alarms are iron balls passing close to Mario on the white slope (no contact) and the misses are air lost under water
and hits at full health where the display pops up. Both are decided by the health display itself. If the tokens carry the display
and the state does not, the next hurt sense reads the frame's own encoding beside the state; if the tokens do not carry it, the sense
must live with visible hit cues and price its uncertainty.

**Read.** Level: share of in-play ticks whose rounded predicted units equal the truth, and within one unit. Falls: for every pair of
in-play ticks 1 s apart on the same level, the probe's predicted units 1 s earlier minus now, scored against a true fall of health
units (AUC; land, water, and falls from full health); recall, precision and false rate at a predicted fall of 0.5 and 0.75 units.
