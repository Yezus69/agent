# Trace for A2-run: one target walked end to end (A1-trace2, R321)

Instrument run: `runs/lab/A1-trace2/20261101-095135` (`aim/log.jsonl`, `aim/learn.jsonl`, `aim/events.jsonl`, `aim/judge.jsonl`,
`aim/targets/`, `surgery/end.json`, `trace_walk.json`). The exact command of A2-run, 15 live minutes, before the fixes listed at the end.

## The example: target 0, body 28, arrival at tick 7,283

1. **Thinker -> target.** Terra's review `v000_00_b25` of body 25's life (96 frames) rated every frame and named frame 96 as the spot to
   practise next: "Castle bridge facing the front door", rating 4.5, practise "Walk into the castle's front door". The driver mapped
   frame 96 -> tick 1,380 -> row 1,091,685 (row = tick + off, off 1,090,305) and stored that row's tokens and pads as target 0
   (`targets/t0000.jpg`).
2. **Observation -> engagement.** At the next world-model refresh the target was encoded and calibrated on 8,192 of the agent's own
   recent moments: arrival threshold 21.6 ticks (nearest 0.3%), engagement 44.1 (nearest 5%). Body 28, assigned target 0 at its life's
   start, came within 44 of it and engaged.
3. **Search -> pads.** Every 4 ticks the world model imagined all 1,024 remembered 12-tick chunks from the body's state and scored
   each by the predicted gap to the target: chosen scores 22.6, 22.2, 23.1, 12.0 (top-5 within 1 tick of each other), while the
   body's measured gap to the target fell 42.2 -> 34.8 -> 34.8 -> 24.7. The executed pads were the chunks' own pads, played exactly
   (mode 1 on all 12 rows before arrival): stick 22, 23 and 20 (forward) with A, the run toward the bridge.
4. **Outcome -> stored row.** At tick 7,283 the gap read 20.0 <= 21.6: arrival. The driver wrote +1.0 on row 1,097,588 = 7,283 + off
   as reach pay (`r` 1.0, `cnt` 1.0, so a later relabel cannot strip it), mode 1, target 0. All 76 arrivals in the run paid once per
   (body, life, target) and on the arrival tick's own row.
5. **Return.** The exact return G of the 30 rows before the arrival rose 0.917 -> 1.004 in steps of 0.997^k: the payment reached back.
6. **Update -> changed choice.** The hands learner (GPU1) trained on those rows once they passed the 150-s maturity window
   (advantage-weighted imitation; surgery: advantage +0.32 to +0.40 at 10-100 ticks before payments). The hands' log-probability of
   each of the 12 executed pads before the arrival rose from -8.2..-9.7 (initial weights, `hands_init.pt`) to -0.16..-6.3 (end).

## Plumbing read in the same run

- Env 841-946 steps/s with search in the loop (L9 876); search 0.4 ms per decision; all three GPUs 76-81% busy.
- World learner 85 updates/s, hands 156 updates/s (uncapped); the world model improved on its own play: chunk percentile
  0.883 -> 0.921, near the post 0.868 -> 0.900, time Spearman 0.906 -> 0.949; no dead units.
- Terra: 51 reviews answered, 35 lives relabelled, 3 zooms of practice, 34 targets, 2 of them at the Chain Chomp's stake with the
  act in its own words ("jump onto the stake and ground-pound it", rated 38-40). Meter 70 of 80.
- Training telemetry (evaluation only): 445 ground-pound landings on the course in 22 body-hours (L9 about 11 per body-hour),
  none within 300 u of the post; 14.5 s within 300 u.

## Defects the trace and an adversarial review found, fixed in ba471f89 before A2-run

- Frozen reads fell back to default thresholds when targets were added after the last calibration, so the search took over the walk
  (course entries before a first death 36 of 48). Frozen reads now use the calibration's own targets and the world model the player
  used (`world_play.pt`).
- Most targets were commute steps the parent already walks. Targets are now admitted only at or above the 75th percentile of recent
  reviewed lives' peaks on Terra's own scale (the frontier).
- The uncapped hands learner ran about 80 passes over the starting ring in 15 minutes (stick entropy 0.31). Replay caps: world 48,
  hands 24 samples per new row after 3,000 warm updates.
- Library win chunks were the pads after the paid row; now the 12 pads leading into it.
- After a fade the player fed frames from before the cut; the player's history now mirrors training's segment rule (`serve_inputs`,
  with a test that fails on the old rule).
- Surgery and trace-walk tools: starting hands, channel-wise dead units, the previous pad and k >= 1 in the credit probe, the walk's
  decision window.
