---
id: Q3-motion-control-curve
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Continuing the retained motion learner while its predictions steer pads improves frozen motion reproduction and useful gameplay compared with its frozen parent and a matched action-shuffled learner.
falsifier: Final frozen motion reproduction does not improve over parent and shuffled control or over the earlier checkpoint. Useful gameplay additionally requires improved gameplay rates with adequate supply and retained earlier skill; a motion-only gain cannot establish it.
primary: Frozen own-motion reproduction mean squared error per three-second goal attempt, grouped by body; separate gameplay read of water exits per hour alive in water, castle entry retention, deaths and stars. Motion control is not gameplay success.
effect: Detect35percent lower motion-goal MSE. Motion-control positive requires final-minus-parent and final-minus-shuffled body-bootstrap95percent intervals below0 and final-minus-middle below0. Gameplay requires its own positive rate intervals and retention without camera exploitation; sparse gameplay is UP. No B1 claim from an instrument.
base_rate: Native frozen read152complete attempts across8bodies in1minute each, mean motion MSE0.04326489, between-body SD0.00862968. R128 has0true water exits after ordinary restarts are excluded; gameplay event supply is unestablished.
base_rate_source: R131
exposure_body_hours_per_arm: 0.666667
arms:
  - name: learn
    what: Same R128 lifetime continued through two further five-minute legs, snapshots at7 and12minutes of motion-controlled learning including the native trace.
  - name: frozen
    baseline: q3_motion_128
  - name: control
    what: Same warm motion sufficient statistics and25pending rows; same new observations, targets, admitted rows and32row batches, candidate action descriptors permuted within each horizon group. No future-batch data. Only motion weights differ during frozen reads.
  - name: legacy
    what: Registered q3_body_parent through unchanged Body control, no new motion steering, to expose losses in earlier navigation.
p_success: 0.15
codex_budget_pct: 0
max_hours: 1.2
stop: Two five-minute learning legs and all five frozen eight-body five-minute reads finish, integrity/constraint failure, or72minutes. Do not stop for an early flat or adverse rate. All states and evidence retained.
command: |
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ROOT=/home/yezus/agent
  LIFE=$ROOT/runs/lab/Q3-motion-native/20261027-142927/native
  SEALED=$ROOT/runs/lab/Q3-motion-control-native/20261027-155037/sealed
  A="--run $LIFE --learner $SEALED/parent.pt --learner-module couch.agent.body --goals reflex --consequence 1 --motion-control 1 --motion-goals $SEALED/goals.npz --point 0 --judge none --sol-audit 0 --film 1 --gpus 2 --envs 1 --minutes 5 --seed 641330 --device cuda:0 --learner-dev cuda:1 --rt 1 --resume 1"
  ~/venvs/gpu/bin/python scripts/drive.py $A > ../middle_train.log 2>&1
  cp "$LIFE/learner.pt" ../middle.pt
  ~/venvs/gpu/bin/python scripts/drive.py $A > ../final_train.log 2>&1
  cp "$LIFE/learner.pt" ../final.pt
  ~/venvs/gpu/bin/python scripts/motion_control.py shuffled "$SEALED/parent.pt" ../final.pt ../shuffled > ../shuffle.log
  B="--learner-module couch.agent.body --goals reflex --consequence 1 --motion-control 1 --motion-goals $SEALED/goals.npz --point 0 --judge none --sol-audit 0 --film 1 --gpus 2 --envs 8 --minutes 5 --seed 713131 --device cuda:0 --learner-dev cuda:1 --rt 1 --resume 0 --frozen 1"
  ~/venvs/gpu/bin/python scripts/drive.py $B --run ../parent --learner "$SEALED/parent.pt" > ../parent.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py $B --run ../middle --learner ../middle.pt > ../middle.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py $B --run ../final --learner ../final.pt > ../final.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py $B --run ../control --learner ../shuffled/checkpoint.pt > ../control.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py --run ../legacy --learner "$ROOT/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt" --learner-module couch.agent.body --goals reflex --point 0 --judge none --sol-audit 0 --film 1 --gpus 2 --envs 8 --minutes 5 --seed 713131 --device cuda:0 --learner-dev cuda:1 --rt 1 --resume 0 --frozen 1 > ../legacy.log 2>&1
  ~/venvs/gpu/bin/python scripts/motion_control_read.py --arm parent=../parent --arm middle=../middle --arm final=../final --arm shuffled=../control --arm legacy=../legacy --out ../report.json > ../read.log
---

Q3 remains proposed; this card measures the newly wired control mechanism and cannot pass a rung. The full inherited experience of f5 and the R1282361-row source is prior experience, not newly acquired sample efficiency. The pre-steering checkpoint has2361rows/2336fitted rows. Actual new rows, game frames, body-hours, camera input share and frame-to-pad latency are reported at each checkpoint. The old learner, replay, optimizers, notebook and ordinary game save persist; no savestates, placements, human labels, model grades or evaluation telemetry enter learning or goal selection.

Five-minute eight-body reads provide0.667body-hours per arm and about792complete motion-goal attempts. The native one-minute eight-body instrument measured mean per-body MSE0.04326489 with SD0.00862968. For a35percent reduction, a normal-mean approximation with two comparisons (two-sided alpha0.025 each) and80percent power requires2*(2.241+0.842)^2*0.00862968^2/(0.35*0.04326489)^2=6.18bodies per arm. Eight bodies provide a modest margin; the body, not the hundreds of correlated attempts, is the independent sampling unit. Longer play may change variance, so body-bootstrap intervals govern the conclusion. Missing-observation coverage, goal energy, actual outcome motion, camera share and deaths remain visible rather than being optimized away.

The prior apparent92water exits/hour was one ordinary restart misclassified as an escape. Restart-aware evaluation finds zero true exits in R128. There is no measured useful-gameplay base rate for this controller and no honest power claim for it. The same fixed frozen reads still test gameplay and retention without human/model judges; insufficient opportunity supply yields UP, not a gameplay null or positive. All rates and denominators are published, including no-exposure cases.

The same sealed1174one-second own-motion outcomes and seeded goal schedule are used by parent, middle, final and shuffled frozen reads. Goals are drawn without inspecting their later score, semantic meaning, telemetry, or human judgement. Motion error uses only a goal-period start with a valid later one-second observation; missing outcomes remain in coverage reports. Continuous replanning scores hypothetical nine-pad sequences, executes one pad, then senses again. Training labels contain the actual applied sequence, including all interruptions; no abandoned plan suffix is credited. Goal matching can reward camera movement or visual flow without navigation, so it cannot settle the primary. Gameplay is evaluated separately after all checkpoints are sealed, using existing evaluation-only water/retention/death/star measures. The thinker and its written controllers are off in all arms and cannot act on this narrow primary; broader thinker-on transfer remains untested.

Prior: R010 and matched Dyn continuation improved predictions without gameplay; R123/R127 established the specific adjacent-motion action signal. The material difference is that the same measured weights now select actual pads every tick, frozen inference receives current context, and outcome/choice/state provenance is retained. This test can disprove useful control despite a positive prediction result.
