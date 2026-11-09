---
id: O84-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The rarity pay reaches the closed-form learner in the live loop - each lit tick every body is paid 0.001 times the rarity of its standardized trunk state (centred and scaled), the writer counts it, re-solves, and its logits move
falsifier: a crash; novelty pay rows at zero after warm-up; writer solves 0 or logit change 0; ms per tick above 200
primary: plumbing only (log.jsonl novelty and write fields); no gameplay claim
max_hours: 0.3
codex_budget_pct: 0
p_success: 0.8
stop: the planned end at 8 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --device cuda:2 --gpus 2 --seed 9303 --frozen 1 --envs 8 --minutes 8 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --novelty-reward 0.001 --novelty-space state > $LAB_RUN/learn.log 2>&1
  grep -c Traceback $LAB_RUN/learn.log
  ~/venvs/gpu/bin/python -c "import json,sys; [print(r['minutes'], r.get('novelty'), {k: r.get('write', {}).get(k) for k in ('pay', 'solves', 'fast_norm', 'logit_rms', 'v_sd')}) for r in map(json.loads, open(sys.argv[1]))]" $LAB_RUN/learn/log.jsonl
---
11-09 day, owner override D061, 0 Codex, no teacher. O80 showed the frozen policy cannot reach new ground however the engine
picks goals (all arms saturate at about 1,600 cells of 200 units, 10-40 new per 15 minutes), so the policy itself must learn to
cross into it. The pay is rarity of place (R505), which habituates as places fill the memory - unlike R497's fixed precursor,
a place the learner keeps visiting stops paying. 8 bodies on the PRO 5000 beside O80/O83.
