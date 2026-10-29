---
id: Q3-experience-retire2
question: Q3
kind: instrument
author: codex
charter: 36824df8b90e
hypothesis: Ending an attained goal and invalidating plans prepared before its completion prevents persistent repetition and improves useful frozen play with the existing learned weights.
falsifier: A completed current goal continues after its accepted grade, a stale grade retires a different goal, a queued stale plan reinstates the completed goal, or frozen play does not improve navigation or recovery versus the identical weights without retirement. Successful lifecycle plumbing alone is not improved learning.
primary: Castle entry before first death per body, water exits per water-hour, water occupancy, and completion-to-retirement delay with the complete windows and body-time denominators. Inspect all arm sheets and every retired outcome.
base_rate_source: R190
base_rate: 0.25
effect: Final R190 castle entry2/8 versus legacy7/8. This eight-body pilot detects only gross behavior defects; no powered learning-speed or small-effect claim. Require retirement on the same tick that an admissible matching success is consumed, zero stale-job reinstatements, and useful gameplay exceeding the identical-weight control without losing to the retained navigator.
exposure_body_hours_per_arm: 0.6666666667
p_success: 0.2
codex_budget_pct: 8
max_hours: 0.4
stop: Exactly3000game ticks/body in each experience arm and equal game exposure for legacy. Earlier only a broken instrument, constraint breach, or absolute weekly meter31. No training, extension, checkpoint selection, or promotion. Each five-minute window is paced lock-step and does not establish H5.
arms:
  - name: retire
    what: Frozen R189 final shared motor with explicit goal identity and retirement after own accepted completion; thinker-written programs off.
  - name: control
    what: Identical frozen weights and notebook with historical goal continuation; retirement off and programs off. Same seed and exposure.
  - name: programs_on
    what: Retirement on with thinker-written programs allowed; reported separately and never called learned skill.
  - name: frozen
    baseline: squirrel_practice_castle
    what: Frozen R177 original navigator on the same new seeds and game exposure, no thinker. Earlier-skill retention reference.
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt
  E=/home/yezus/agent/runs/lab/Q3-experience-actuation/20261028-225904/learn/experience.pt
  read_arm() {
    name="$1"
    device="$2"
    shift 2
    ~/venvs/gpu/bin/python scripts/experience.py --run "../$name" --ckpt "$P" --experience "$E" --device "cuda:$device" --learn-device cuda:2 --search-device cuda:2 --gpus 2 --envs 8 --minutes 5 --seed 951029 --cap 31 --programs 0 --trial-ticks 30 --frozen 1 "$@" > "../$name.log" 2>&1
  }
  status=0
  read_arm retire 0 --retire-completed 1 & A=$!
  read_arm control 1 --retire-completed 0 & B=$!
  wait "$A" || status=$?
  wait "$B" || status=$?
  test "$status" -eq 0
  read_arm programs_on 0 --retire-completed 1 --programs 1 & A=$!
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../legacy --ckpt "$P" --frozen 1 --load-replay 0 --envs 8 --hours 0.6666666667 --device cuda:1 --gpus 2 --seed 951029 --plan 1 --goals 0 > ../legacy.log 2>&1 & B=$!
  wait "$A" || status=$?
  wait "$B" || status=$?
  test "$status" -eq 0
  ~/venvs/gpu/bin/python scripts/motion_control_read.py --arm retire=../retire --arm control=../control --arm programs_on=../programs_on --arm legacy=../legacy --out ../gameplay.json > ../gameplay.log
  for name in retire control programs_on legacy; do
    ~/venvs/gpu/bin/python scripts/squirrel_sheet.py "../$name" --out "../$name.jpg"
  done
---

Prior R190 already found that six of eight inspected exits were undone. The retained audit now identifies that confirmed
attainment only appended memory and requested another plan; it did not end the active goal. Two observed goals continued
73.2s and141.4s after acquisition. A goal now has a distinct adoption identity. Its accepted completion ends its current
execution; a version check rejects unfinished plans prepared earlier. The retained navigator emits pads during preparation.
Same wording on a later adoption does not make a delayed grade applicable to that new goal. No terminal sensor is added.
The slow judge's delay still exists; this repair cannot protect a short success before it is recognized.

The matched control keeps the old reference/identity behavior and continuation. No learned weight or objective is changed.
The repair is not the requested general learner; this read measures whether it fixes one demonstrated failure in that path.
The proposed Q3 and charter are unchanged. No telemetry enters sensing, conditions, rewards, labels or weight selection.

The review also finds that the outcome scorer cannot distinguish useful action sequences in retained new-body play:
868known windows/64positives, actual AUC0.6676 versus action-swapped0.6696, action-advantage AUC0.49595. Continuous play
bypasses it in647/775final windows. Therefore this card does not increase its influence or spend an hour training it.
Negative outcomes have no motor gradient; positive imitation updates are not proof of a useful policy. These are diagnostic
observations, not the primary. All existing checkpoints, notebooks, replay and saves remain unchanged.

R191 stopped the prior card as BR: a null judge reply entered retained memory and caused repeat plan-formatting exceptions
before the model was called. Both arms here normalize only the presentation of non-dictionary evidence to an empty mapping.
Original unknown outcomes and raw replies remain unchanged. Actual failing R191 records must pass the production plan path
before launch, and the old implementation must fail. New seeds951029 are fixed before either arm is read. This is the same
registered behavior question after an instrument repair, not a new learner or an extension chosen from completion counts.
