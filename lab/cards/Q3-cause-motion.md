---
id: Q3-cause-motion
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Generic measured pixel motion exposes action information that R118's pooled semantic-token representation failed to generalize.
falsifier: At each horizon separately, future-informed retrieval must exceed0.55 held rank and before-only/shuffled ranks by0.05 in all three seeds. SP requires both horizons, PP one, VN neither. Failure does not prove absent physical information.
primary: R118 matched inverse-retrieval experiment with only observation representation changed; train and held rank at0/256/1024updates and0.3/1s reported separately.
base_rate: R118 mean future-informed train rank0.987825, held0.490895; before-only training0.975555 supports memorization.
base_rate_source: R118
p_success: 0.4
codex_budget_pct: 0
max_hours: 0.5
stop: Three seeds finish1024updates/arm, first integrity failure or30minutes. No tuning, game, human/model labels, telemetry or thinker calls.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  SOURCE=/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn
  for SEED in 641200 641201 641202; do
    ~/venvs/gpu/bin/python -m scripts.cause_probe "$SOURCE" --out "../probe_$SEED" --seed "$SEED" --sense motion --device cuda:2 > "../probe_$SEED.log" 2>&1 || exit 1
  done
---

No semantic appearance or body identity is fed to this probe. Its observation features are generic dense Farneback flow on the agent's own saved96x72 images: previous two0.1s motion fields, average future motion and its change from the last observed motion, each pooled to7x5 and normalized by image dimensions and observed elapsed time. All rows are retained, including small or noisy motion. Before-only zeroes both future-dependent blocks. The preceding/staged pads, candidate features, classifier hidden architecture, samples, update budget and shuffle remain R118's. Lower input dimensionality is part of the representation intervention, not an isolated proof about DINO alone.

Prior: DINO goal carry20/42/57px versus DIS3.6/10/19px; dynamic-water flow targets failed(R103 and earlier water dynamics). This instrument never labels a body, transports a chosen object, or calls flow ground truth. It asks whether these machine-measured motion features predict randomized actions beyond matched controls. Pixel motion may still be ambiguous or wrong. Source split is development data; any proposed forward repair needs sealed new experience.

The exact command runs once as an instrument and saves its feature matrix with source identities, matched traces, model/optimizer snapshots and all curves. No probe changes the original lifetime or controls gameplay.
