---
id: Q3-cause-sense
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: Actual later visual observations contain learnable information about the randomized action beyond the preceding observations and shuffled labels; R114's weak action learning is not solely missing visual information.
falsifier: At each horizon separately, before-plus-future retrieval must exceed0.55 held pairwise rank and both before-only and shuffled probes by0.05 in all three seeds. Both horizons pass for SP; only one passes for PP; neither passes for VN. Failed training fit remains ambiguous rather than proving absent information.
primary: Action retrieval rank at both0.3s and1s, train and held reported separately, after0/256/1024 updates. Diagnostic only; actual future is deliberately available to the inverse probe and cannot be passed to the forward controller.
base_rate: R114 held rank0.50861; read-only causality_review shows train1s action swap changes MSE only0.60percent and held0.045percent. Distinct candidate action support exceeds14 per row.
base_rate_source: R114
p_success: 0.35
codex_budget_pct: 0
max_hours: 0.5
stop: All three seeds finish1024 updates per arm, first integrity failure, or30minutes. No tuning, gameplay, telemetry targets, judge or thinker calls.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  SOURCE=/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn
  for SEED in 641200 641201 641202; do
    ~/venvs/gpu/bin/python -m scripts.cause_probe "$SOURCE" --out "../probe_$SEED" --seed "$SEED" --device cuda:0 > "../probe_$SEED.log" 2>&1 || exit 1
  done
---

The same3072 training rows and1024 held rows as R114 are diagnostic development data. All arms receive identical candidate sets, sampled row indexes, initialization, optimizer and1024x64 replay draws. The before-only arm zeroes only the future-difference feature; the shuffled arm randomizes the executed candidate index within each minibatch. Identical executed prefixes share a positive class, so duplicate candidates are not contradictory labels. Input features are pooled own tokens, preceding motion, actual future-token changes, and the two prior pads plus the already staged first pad known before the candidate's outcome. Candidate features contain the executed-horizon suffix only, never later actions. No semantic labels or sensor geometry are used.

This tests recoverable information, not policy improvement. Prior inverse-dynamics AUCs0.87–0.94 in the JEPA lineage used walk-dominated data and did not establish a live planner; R052/R087 found action-indifferent heads and incorrect horizons. The difference here is verified randomized candidate supply, exact observed prefixes, and before-only/shuffled controls on the same data. No probe is promoted. A successful repair still needs new sealed experience.

Exact command first runs as this instrument. Each report traces sampled source rows, executed picks, loss, gradient and changed scores/choices through the first real update; diagnostic weights and optimizers are retained at every mark.
