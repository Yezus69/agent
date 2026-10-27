---
id: Q3-goal-local-replay
question: Q3
kind: instrument
author: codex
authorization: Owner explicitly requested Claude or local RTX models as fallback and reuse of the agent's local experience.
charter: e33685e62074
hypothesis: Reconsidering the same own goal-attempt clips with an explicit distinction between nonterminal progress and completed objectives yields usable feedback without new gameplay or Codex calls.
falsifier: No valid model answers, no goal-dependent positive/negative observations, mismatched images, model claims unsupported objective completions, or any old learned state is lost.
primary: Supply and provenance of progress observations on32previouslyunknown own attempts; no gameplay claim and no weights fitted in this first probe.
base_rate_source: R137
p_success: 0.45
codex_budget_pct: 0
max_hours: 0.5
stop: All32ownattempts read, model failure, or30minutes. Preserve every answer and frame.
command: |
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_USE_FLASHINFER_SAMPLER=0
  CUDA_VISIBLE_DEVICES=2 ~/venvs/vllm/bin/vllm serve /home/yezus/models/Qwen3.8-27B-FP8 --served-model-name qwen3.8-27b-fp8 --host 127.0.0.1 --port 8100 --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.75 --limit-mm-per-prompt '{"image":16}' > ../server.log 2>&1 &
  VLM_PID=$!
  trap 'kill "$VLM_PID" 2>/dev/null || true' EXIT
  ~/venvs/gpu/bin/python scripts/goal_replay.py --run /home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn --checkpoint /home/yezus/agent/runs/lab/Q3-goal-control-native/20261027-171118/final.pt --notebook /home/yezus/agent/runs/lab/Q3-goal-control-native/20261027-171118/sealed/notebook --out ../probe --limit 32 --fit 0 > ../probe.log 2>&1
---

R137 supplied183unknown/210graded goals,25zero and2negative; there were no positive objective-advancement observations. The paired images were aligned and the old learner state retained. A successful approach was called unknown merely because no ultimate objective completed. This probe clarifies the semantic distinction and uses the owner's requested local model, Qwen3.8-27B-FP8, already cached on this machine. The prompt is generic and unchanged across attempts; it contains no route, coordinates or developer-named game objective.

Prior art: Qwen3.6-35B missed raised landings and overcalled some hits in the10-24localjudge experiment. A newer local model is not presumed reliable. The32items are the first32previouslyunknown uncensored attempts in temporal order, selected without telemetry. Exact START/MIDDLE/END images and the pre-run own notebook are used; current game frames, evaluator fields, previous grades, scores and arm are absent. This diagnostic tests supply and visible grounding only. It does not establish objective truth, reward quality or a gameplay benefit. The subsequent decision must use frozen gameplay against the original and label-shuffled models.
