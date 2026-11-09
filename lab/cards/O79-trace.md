---
id: O79-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The novelty swap works in the live loop - each tick every body's view is scored by how unlike it is from a uniform memory of all bodies' past views, that score replaces the progress sense in the practice engine, the frontier fills with spots ranked by it, bodies pick goals among them and return, and with the lost rule off no body is reset
falsifier: a crash; novelty rows missing, constant, or with memory not growing; the frontier holding no spots or giving no goals; any lost reset; ms per tick above 200
primary: plumbing only (log.jsonl novelty, front and lost fields); no gameplay claim
max_hours: 0.3
codex_budget_pct: 0
p_success: 0.8
stop: the planned end at 8 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/nov --device cuda:2 --gpus 2 --seed 9301 --frozen 1 --envs 8 --minutes 8 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --novelty-progress 1 --lost-s 1000000 > $LAB_RUN/nov.log 2>&1
  grep -c Traceback $LAB_RUN/nov.log
  ~/venvs/gpu/bin/python -c "import json,sys; [print({k: r.get(k) for k in ('minutes', 'ms_per_tick', 'novelty', 'front')}) for r in map(json.loads, open(sys.argv[1]))]" $LAB_RUN/nov/log.jsonl
  grep -c '"why": "lost"' $LAB_RUN/nov/events.jsonl
---
11-09 day, 0 Codex, no teacher, judge or LLM; owner override D061 (target: Big Bob-omb on the Summit). Why: in 204 course
body-h of last night's frozen play no body was above 2,000 after landing (summit 4,193; q99.9 1,331), and no life came within
3,800 units of the summit (scripts/climb_read.py on O72). The practice engine already remembers spots, picks reachable ones
above the body's own level, returns there (about 25 percent of goals reached in O72) and practises; it ranks spots by the old
progress sense. Ranking them by rarity of the view across all past views (Go-Explore's 'go to the least-visited cell, then
explore', without restores) should push bodies outward to ground no life has reached. Rarity steers only where to go and
practise; nothing pays the learner for it (R193-R198: novelty as pay was gamed). 8 bodies on the PRO 5000, frozen.
