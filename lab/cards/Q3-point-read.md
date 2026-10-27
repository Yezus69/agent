---
id: Q3-point-read
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The pointer experiment's frozen final controller retains any gameplay advantage over its frozen parent and shuffled twin on new seeds, with the same time-zero notebook and no shared-memory learning during evaluation.
falsifier: Final learn does not beat both parent and twin on target-step completion and exits per water body-hour, the middle checkpoint does not support an increasing curve, earlier castle/room access deteriorates, an evaluation state changes, or the real-time controller fails H5. Inadequate exposure or exhausted shared budget yields no supported gameplay claim.
primary: Target steps completed per graded target step and exits per water body-hour for frozen parent, learn at 75 minutes, learn at 150 minutes and final twin; per-body denominators, room passes per visit, deaths per minute alive, thinker latency and frame-to-pad latency alongside them. Shorter parent/final reads with the thinker off report autonomous water exits and retention; target-step completion is undefined without assigned steps.
base_rate: R073 had about 64 exits per water body-hour and target-like swim/exit steps completed around 0.10-0.13. This read tests the already declared Q3-point-learn effects on new play.
base_rate_source: R073
effect: Target completion +0.08 and exits per water body-hour +25 percent against both parent and twin. This is a limited frozen diagnostic, not Q3 ratification or a B1 pass.
max_hours: 2
codex_budget_pct: 8
arms:
  - name: frozen
    baseline: q3_body_parent
    what: R066 parent, immutable time-zero notebook, eight new-seed bodies from power-on for 40 minutes on the real-time fleet.
  - name: middle
    what: The learning arm's 75-minute checkpoint, same notebook and read conditions as parent.
  - name: learn
    what: Final learning checkpoint, same notebook and read conditions as parent.
  - name: control
    what: Final shuffled checkpoint with its saved deployed gate/threshold, same notebook and read conditions as parent.
  - name: parent_off
    what: Frozen R066 parent, thinker off via goals reflex, eight new-seed bodies for 20 minutes.
  - name: learn_off
    what: Final learning checkpoint, thinker off via goals reflex, same 20-minute conditions as parent_off.
p_success: 0.25
stop: Two 40-minute thinker-on windows and one 20-minute thinker-off window completed, any broken instrument or constraint breach, or the original Q3-point-learn absolute Codex cap plus the owner's eight additional evaluation points. Training's cap stays unchanged. Do not start unless at least five points remain at the evaluation cap and final/middle checkpoints exist. No training runs concurrently.
command: |
  set -e
  TRAIN=/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820
  P=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt
  N=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/notebook
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  test -f "$TRAIN/learn/body/final.pt"
  test -f "$TRAIN/twin/body/final.pt"
  test -f "$TRAIN/learn/body/ckpt_05.pt"
  ~/venvs/gpu/bin/python -c 'import torch; from pathlib import Path; p=Path("/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820"); rows=[(p/"learn/body/ckpt_05.pt",45000,45600),(p/"learn/body/final.pt",89990,90600),(p/"twin/body/final.pt",89990,90600)]; checks=[(str(f),torch.load(f,map_location="cpu",weights_only=False)["t"],lo,hi) for f,lo,hi in rows]; print(checks); assert all(lo <= t < hi for _,t,lo,hi in checks), "checkpoint exposure differs from the registered 75/150-minute points"'
  CAP=$(~/venvs/gpu/bin/python -c 'import json; from pathlib import Path; from couch.agent.s2 import S2; r=json.loads(Path("/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn/body/meter.jsonl").read_text().splitlines()[0]); s=S2(model="gpt-6.1-terra"); cap=r["cap"]+8; left=cap-s.weekly; s.close(); assert left >= 5, "frozen reads need five remaining points within the approved evaluation cap"; print(cap)')
  export BODY_CAP=$CAP
  A="--learner-module couch.agent.body --goals think --notebook $N --points 8 --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 40 --rt 1 --seed 39001 --xp 0.05,0.05"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../parent --learner "$P" $A --device cuda:0 > ../parent.log 2>&1 &
  FIRST=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../middle --learner "$TRAIN/learn/body/ckpt_05.pt" $A --device cuda:1 > ../middle.log 2>&1 &
  SECOND=$!
  wait "$FIRST"
  wait "$SECOND"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn --learner "$TRAIN/learn/body/final.pt" $A --device cuda:1 > ../learn.log 2>&1 &
  FIRST=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../twin --learner "$TRAIN/twin/body/final.pt" $A --device cuda:0 > ../twin.log 2>&1 &
  SECOND=$!
  wait "$FIRST"
  wait "$SECOND"
  O="--learner-module couch.agent.body --goals reflex --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 20 --rt 1 --seed 39002 --xp 0.05,0.05"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../parent_off --learner "$P" $O --device cuda:0 > ../parent_off.log 2>&1 &
  FIRST=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn_off --learner "$TRAIN/learn/body/final.pt" $O --device cuda:1 > ../learn_off.log 2>&1 &
  SECOND=$!
  wait "$FIRST"
  wait "$SECOND"
  ~/venvs/gpu/bin/python scripts/bodyread.py .. --arms parent middle learn twin parent_off learn_off --clustered --out ../final_comparison.json > ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/pointsheet.py ../learn --out ../sheets_learn >> ../read.log 2>&1
  ~/venvs/gpu/bin/python scripts/pointsheet.py ../twin --out ../sheets_twin >> ../read.log 2>&1
---

The original learning card requires frozen real-time reads after training. This card makes that comparison concrete before the training result is known. All four controllers use the R066 notebook to isolate weight learning. Shared skill memory, notes and assignments stay frozen; only each body's recent decisions change. Programs are off throughout, so no thinker-authored controller contributes. This does not test the separate contribution of the learned notebook or pass a rung.

Owner's budget amendment in this Codex chat, 2026-10-27: "Allow up to 8 extra evaluation points" in response to the explicit request to reserve them solely for this frozen comparison after training. This raises only the evaluation ceiling from 45 to 53; the running training card remains at 45. Any unspent portion of the original allocation remains available. This is a resource choice, not a charter or protected-question change.

Eight bodies for 40 minutes give 5.33 body-hours per arm. At 60 percent water exposure and 64 exits per water body-hour, expect about 205 exits per arm. A 25 percent difference is only roughly 2.4 unclustered standard errors, before body clustering; target completions can also be underpowered. Report body-clustered intervals and treat this read as a diagnostic; do not convert a favorable point estimate into a supported learning claim. Full Q3-sized reads remain necessary for B1.

The parent and middle run together, then the final learner and twin run together on swapped controller GPUs, preserving 16 thinker bodies and four calls in flight. Seeds differ from training. No saves are restored or bodies placed. Evaluation telemetry supplies only reported gameplay denominators and outcomes. Read the film before trusting numbers. The horizon repair does not change frozen pad choices; it changes consequence diagnostics only, and the full-length candidate summary is checked unchanged. R079's read-only repair is required for every arm.

The fixed window order confounds parent-to-final differences with changes in thinker service conditions; only final-versus-twin is contemporaneous. Report that limit, per-arm thinker latency, the share of target steps graded and confirmed completions per all target steps alongside the registered graded-step primary. The latter is a missingness sensitivity check, not a rule that ungraded means failed. Checkpoint filenames are insufficient evidence of exposure: the preflight verifies actual saved ticks and refuses incomplete training.

Real-time instrument stop thresholds follow the earlier Q3-C0a/C0b read: from process minute 2, stop for capture-to-pad `cap_99` or fleet `rt_latency_p99` at or above 100 ms, or more than 1 percent of scheduled boundaries held in a process-minute (deltas of `held_intervals` divided by `controller_intervals`). Report warm-up minutes too. A traceback or missing real-time counters is a broken instrument. Training's separate 50-ms frame-to-pad threshold is unchanged.

The final 20-minute thinker-off pair costs no external-model points and meets the charter's on/off reporting requirement. Its 2.67 body-hours per arm are a retention/identity check, not a powered learning claim: the pointer is absent and the command-conditioned heads are inactive, leaving the same parent Dyn/reflex policy in both arms. This pair cannot establish autonomous weight learning. Report the off-to-off comparison separately, with zero graded target steps as undefined rather than zero success.
