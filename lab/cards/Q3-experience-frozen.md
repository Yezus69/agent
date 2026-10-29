---
id: Q3-experience-frozen
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Before-star prerequisite feedback has improved the shared controller's goal execution on new bodies, with thinker-written button programs disabled, while retaining earlier navigation.
falsifier: Final programs-off execution does not improve over both its frozen start and outcome-shuffled copy, the midpoint-to-final curve is not rising, physical recovery/navigation disagrees with completion counts, or any selected/model state changes. A changed pad, larger judge count with changed exposure, or training loss cannot pass this test.
primary: Frozen own-condition completions per all completed windows and per body-minute at0,9.9733,20additional training body-minutes; graded coverage and unknown counts. Independently read water exits per water-hour and water occupancy, plus castle-before-first-death and painting/course/star counts as retention/usefulness checks. All sheets inspected.
base_rate_source: R189
base_rate: 0.6
effect: A large effect pilot targets at least2x completion rate over frozen start and shuffled, final greater than midpoint, with positive body-bootstrap differences and no more than1of8lost castle entries versus start or legacy baseline. Training12clean/20body-minutes suggests24events per40body-minute arm, but programs-off supply may be lower; fewer20events per comparison arm is underpowered for a learning claim.
exposure_body_hours_per_arm: 0.6666666667
p_success: 0.15
codex_budget_pct: 14
max_hours: 0.6
stop: Exactly3000game ticks/body in each arm; paced5minutes for experience arms, equal game exposure for legacy. Run paired arms to completion before next pair. Earlier only broken instrument, constraint breach or absolute Codex meter23(lastobserved9). No extension based on a favorable or unfavorable rate; no network training or checkpoint promotion.
trace: lab/cards/Q3-experience-frozen.trace.md
arms:
  - name: start
    what: Frozen actual R189 first selected snapshot at1192updates, hash2e493389f42c1d27c01d11218a5692c0193832b0099a7171b1b9b14c182d0add; programs off;0additionalbody-minutes.
  - name: middle
    what: Latest actually deployed snapshot issued at or before1500ticks, issued1496 and1536updates, hash250fd1598c86bc3a7a2e374f830a83e5aa55e7165624d5ecb9b080e299c77a42; programs off;9.9733additionalbody-minutes. Selected by time only.
  - name: final
    what: R189 final1960updates; programs off;20additionalbody-minutes.
  - name: shuffled
    what: R189 final outcome-shuffled twin, same experience/batches/update count; programs off.
  - name: birth
    baseline: squirrel_practice_castle
    what: Preserved appended birth with zero motor residual and parent holdprior, under same goal interface; programs off.
  - name: programs_on
    what: R189 final with thinker-written pad programs allowed. Report separately, never count scripted success as learned execution.
  - name: legacy
    baseline: squirrel_practice_castle
    what: R177 frozen original base actor with its saved holdprocess, goals0/plan1; no thinker. Same new seeds and game-time exposure; independent earlier navigation reference.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  E=/home/yezus/agent/runs/lab/Q3-experience-actuation/20261028-225904/learn/experience.pt
  W=/home/yezus/agent/runs/lab/Q3-experience-actuation/20261028-225904/learn/weights
  read_arm() {
    name="$1"
    device="$2"
    shift 2
    ~/venvs/gpu/bin/python scripts/experience.py --run "../$name" --ckpt "$P" --experience "$E" --device "cuda:$device" --learn-device cuda:2 --search-device cuda:2 --gpus 2 --envs 8 --minutes 5 --seed 751029 --cap 23 --programs 0 --trial-ticks 30 --frozen 1 "$@" > "../$name.log" 2>&1
  }
  status=0
  read_arm start 0 --motor-state "$W/2e493389f42c1d27c01d11218a5692c0193832b0099a7171b1b9b14c182d0add.pt" & A=$!
  read_arm final 1 & B=$!
  wait "$A" || status=$?
  wait "$B" || status=$?
  test "$status" -eq 0
  read_arm middle 0 --motor-state "$W/250fd1598c86bc3a7a2e374f830a83e5aa55e7165624d5ecb9b080e299c77a42.pt" & A=$!
  read_arm shuffled 1 --arm shuffled & B=$!
  wait "$A" || status=$?
  wait "$B" || status=$?
  test "$status" -eq 0
  read_arm birth 0 --arm parent & A=$!
  read_arm programs_on 1 --programs 1 & B=$!
  wait "$A" || status=$?
  wait "$B" || status=$?
  test "$status" -eq 0
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../legacy --ckpt "$P" --frozen 1 --load-replay 0 --envs 8 --hours 0.6666666667 --device cuda:0 --gpus 2 --seed 751029 --plan 1 --goals 0 > ../legacy.log 2>&1
  ~/venvs/gpu/bin/python scripts/motion_control_read.py --arm start=../start --arm middle=../middle --arm final=../final --arm shuffled=../shuffled --arm birth=../birth --arm programs_on=../programs_on --arm legacy=../legacy --out ../gameplay.json > ../gameplay.log
  for name in start middle final shuffled birth programs_on legacy; do
    ~/venvs/gpu/bin/python scripts/squirrel_sheet.py "../$name" --out "../$name.jpg"
  done
---

R189 passed its core-feedback instrument with12clean full-window acquisitions/14accepted completions across4bodies.
Excluded from that clean count:458 already airborne at credit start (midair steering may still matter; no claim of learning
the earlier takeoff),536 standing on sand already with only the visibility clause changing. No training label is manually
edited. These caveats remain in the learner being tested; the frozen gameplay comparison must expose any resulting harm.
The first clean positive trained the actual33-step prefix and changed47/180subsequent pads, including12hold decisions.

All six experience arms begin with the identical final notebook/word embeddings, and only per-body ephemeral feedback is
available during the read. No cross-body notebook growth or weight/optimizer update occurs. Start/middle override only the
selected actual motor/Q snapshot. Initial and final selected hashes and full learner hashes are checked. Registered snapshot
exposures1192/1536/1960 determine the curve; the loaded learner's counter1960 is not the override's training exposure.

The generic condition judge is blind to arm, pads and scores; all unknown/ungraded/already-satisfied windows remain in the
primary denominator. Grade capacity is bounded identically; report service/coverage differences rather than hiding them.
An independent reviewer inspects outcome clips and gameplay sheets. Evaluation-only telemetry is read after play and never
used for reward, data weights, training inputs, thresholds inside the agent, or checkpoint selection.

Power is a pilot approximation, not a B1 sizing claim:24baseline events and48at2x imply log-rate standard error0.25 and
about79percent two-sided normal power before clustering; a design effect1.5 lowers it to about62percent. Eight body clusters
and lower programs-off rates can make this underpowered. Report bootstrap uncertainty and event counts; no small-effect null
or general learning claim from this read. All runs are lock-step (paced for experience arms), so this cannot pass H5 or B1.
No architecture, target or hyperparameter changes are made between reading the curve points. No star or super-learner claim
is licensed by a local-condition rate; physical recovery and retained navigation must agree, then a proper H5/B1 test remains.
