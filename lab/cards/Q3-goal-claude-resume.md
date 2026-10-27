---
id: Q3-goal-claude-resume
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The same continuing lifetime can use the authorized Claude provider for its own goal experience and resume again with that provider inherited, preserving completed/pending updates and all prior navigation state.
falsifier: Any prior state is lost, provider silently returns to Codex, a new Codex budget is needed, goal feedback is mismatched, or controller timing fails. Lack of positive objectives remains a measured limitation, not a repaired sense.
primary: Two natural two-minute continuation legs of eight bodies, own attempts and provider/state integrity; no frozen gameplay-improvement claim.
base_rate_source: R137
p_success: 0.75
codex_budget_pct: 0
max_hours: 0.3
stop: Four game minutes, broken instrument/resource/constraint breach, or18minutes. Launch after the frozen gameplay read and objective/fixture check; no results-based stopping.
command: |
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  LIFE=/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn
  mkdir -p ../sealed
  ~/venvs/gpu/bin/python - <<'PY'
  import hashlib, os, shutil
  from pathlib import Path
  life = Path('/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn')
  original = Path('/home/yezus/agent/runs/lab/Q3-goal-control-native/20261027-171118/final.pt')
  finished = Path('/home/yezus/agent/runs/lab/Q3-goal-finalize/20261027-174542/final.pt')
  if hashlib.sha256((life / 'learner.pt').read_bytes()).digest() != hashlib.sha256(original.read_bytes()).digest():
      raise RuntimeError('canonical lifetime changed since the retained source; do not overwrite it')
  shutil.copyfile(life / 'learner.pt', '../sealed/before-finalize.pt')
  shutil.copytree(life / 'notebook', '../sealed/notebook')
  shutil.copyfile(finished, '../sealed/parent.pt')
  shutil.copyfile(finished, life / 'learner.pt.next')
  os.replace(life / 'learner.pt.next', life / 'learner.pt')
  PY
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  A="--learner ../sealed/parent.pt --learner-module couch.agent.body --goals think --goal-select learn --points 0 --lives $L --frozen 0 --resume 1 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 8 --minutes 2 --seed 36001 --xp 0.05,0.05 --device cuda:0 --learner-dev cuda:0 --rt 1"
  ~/venvs/gpu/bin/python scripts/drive.py --run "$LIFE" --thinker claude --thinker-model haiku $A > ../native.log 2>&1
  cp "$LIFE/learner.pt" ../middle.pt
  ~/venvs/gpu/bin/python scripts/drive.py --run "$LIFE" $A > ../resumed.log 2>&1
  cp "$LIFE/learner.pt" ../final.pt
---

The owner authorized Claude/local inference and an absolute Codex ceiling80percent. This instrument makes no Codex calls. Haiku5.5 uses existing claude.ai authentication. First-leg provider is explicit; second-leg provider/model are inherited from the continuing checkpoint. Both use the same original run directory, notebook, seed, eight bodies and ordinary game save. No network is reinitialized. All preexisting goal observations, batch permutations and navigation weights/optimizer/replay remain retained.

R144 already finished eleven pending neutral observations from this exact lifetime. The card first verifies the canonical source has not advanced, retains it, then atomically installs the full R144 checkpoint as completion of that pending work. This is not selection by evaluation performance. New observation feedback uses objective-or-progress-v2, tested on the preceding objective-check card. Any new event claims require inspected exact clips; sensor precision cannot be established from zero actual positive events. The second restart must preserve all newly accumulated rows and any partial batch. A few minutes can yield no new readable progress, which is reported rather than replacing unknown with fabricated reward. The longer frozen gameplay result remains a separate earlier test and is not extended with these training diagnostics.
