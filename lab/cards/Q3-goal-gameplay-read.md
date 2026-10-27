---
id: Q3-goal-gameplay-read
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The retained goal preferences learned from own attempt outcomes improve frozen new-seed gameplay over the frozen prior and matched shuffled outcomes, with a later fitted checkpoint improving over the earlier one.
falsifier: No advantage over both prior and shuffled feedback, no middle-to-final gain, degraded earlier access, frozen-state changes, or failure of real-time control. Sparse objective events yield no winning claim.
primary: Water exits per observed water body-hour, alongside castle entry before firstdeath, painting-room/course access perbody, deaths peralivehour and stars. Own progress grades are diagnostics only.
base_rate: 123.84
base_rate_source: R085
effect: Fifty percent higher water-exit rate against both controls, positive body-clustered95percent contrasts, later-checkpoint gain and no observed access deterioration; objective access and stars reported separately and never inferred from water exits.
exposure_body_hours_per_arm: 2.6667
p_success: 0.05
codex_budget_pct: 0
max_hours: 2
arms:
  - name: prior
    baseline: q3_goal_parent
    what: Sealed pre-goal pointer lifetime; same independent-alternative prompt and preferred-first goal, no learned goal preferences.
  - name: middle
    what: R137 middle snapshot,16fitted goal outcomes from4minutes of8bodyplay,4pending. All old navigation weights frozen.
  - name: final
    what: Same lifetime with all27own outcomes fitted after7.017minutes of8bodyplay; finalization consumes eleven pending outcomes, not additional play or independent resampling.
  - name: shuffled
    what: Same final checkpoint, same observations/goals/batches, with outcomes permuted within each batch. Only goal-score column differs.
  - name: prior_off
    what: Five-minute thinker-off prior; goal proposals absent, old low-level navigator only.
  - name: final_off
    what: Five-minute thinker-off final; expected identical low-level policy toprior_off. Report separately, no autonomous-goal learning claim.
stop: Two twenty-minute paired windows and one five-minute thinker-off pair; stop only for a broken instrument, resource/constraint breach or2hours. Do not stop for poor or favorable gameplay. Actual observed exposure decides power.
trace: lab/cards/Q3-goal-gameplay-native.trace.md
command: |
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  ROOT=/home/yezus/agent
  P=$ROOT/runs/lab/Q3-goal-control-native/20261027-171118/sealed/parent.pt
  M=$ROOT/runs/lab/Q3-goal-control-native/20261027-171118/middle.pt
  F=$ROOT/runs/lab/Q3-goal-finalize/20261027-174542/final.pt
  N=$ROOT/runs/lab/Q3-goal-control-native/20261027-171118/sealed/notebook
  L=$ROOT/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  A="--learner-module couch.agent.body --goals think --thinker claude --thinker-model haiku --notebook $N --points 0 --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 20 --rt 1 --seed 527211 --xp 0.05,0.05"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../prior --learner "$P" --goal-select prior $A --device cuda:0 > ../prior.log 2>&1 &
  FIRST=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../middle --learner "$M" --goal-select learn $A --device cuda:1 > ../middle.log 2>&1 &
  SECOND=$!
  wait "$FIRST"
  wait "$SECOND"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../final --learner "$F" --goal-select learn $A --device cuda:1 > ../final.log 2>&1 &
  FIRST=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../shuffled --learner "$F" --goal-select shuffled $A --device cuda:0 > ../shuffled.log 2>&1 &
  SECOND=$!
  wait "$FIRST"
  wait "$SECOND"
  O="--learner-module couch.agent.body --goals reflex --goal-select off --points 0 --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 5 --rt 1 --seed 527212 --xp 0.05,0.05"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../prior_off --learner "$P" $O --device cuda:0 > ../prior_off.log 2>&1 &
  FIRST=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../final_off --learner "$F" $O --device cuda:1 > ../final_off.log 2>&1 &
  SECOND=$!
  wait "$FIRST"
  wait "$SECOND"
  ~/venvs/gpu/bin/python scripts/goal_read.py --arm prior=../prior --arm middle=../middle --arm final=../final --arm shuffled=../shuffled --arm prior_off=../prior_off --arm final_off=../final_off --out ../report.json > ../read.log 2>&1
---

The owner authorized Claude/local models. All thinker-on arms use the same Haiku5.5 provider, independent-alternative prompt and immutable notebook. The source27training observations were collected underTerra; this provider shift is explicit and common to all frozen conditions. No failed Qwen/Claude probe observations enter fitting. There are only2negative and25neutral outcomes, so a useful effect is unlikely; low forecast reflects this measured supply, not a demand that a star arrive on schedule.

At the earlier123.84exits/waterhour and50percentwateroccupancy, each arm would expose1.333waterhours and165events. A50percentgain gives approximately82additional events; Poisson z≈4.04, or2.86with assumed design effect2 (about80percentpower before uncertainty in these assumptions). Eight independent bodies are the bootstrap clusters. Actual occupancy, event supply, between-body variability and zero-event limitations must be reported; lower exposure makes the resultUP. This does not power a first-star claim or reliable small changes in objective access. Stars remain the final exam and in the reported objective.

The prior/middle pair and final/shuffled pair use matched new game seeds, swapping controller GPUs. Window order confounds prior-to-final differences with service conditions; final-versus-shuffled is contemporaneous. Record thinker latency, answer coverage, selected-goal counts and all gameplay denominators. No thinker-written controllers exist in these arms; programs areoff. The offpair isolates unchanged low-level behavior and cannot demonstrate a new autonomous goal policy.

Only sealed evaluation reads telemetry, after play; nothing from it selects weights, labels, thresholds or training exposure. All network/goal weights, notebook, Skills and replay remain frozen. From minute2 require capture-to-padcap_99 andfleet rt_latency_p99<100ms and<=1percentheldboundaries perwindow; reportwarmup and maxima too. Inspect contact sheets before believing counts. Never report a zero-event bootstrap[0,0] as populationprecision.
