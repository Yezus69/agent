---
id: Q3-onelearner-check
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Step 0 of lab/proposals/2026-10-29-one-learner.md restored R177's learner and driver exactly (the files of aad2d05e, plus only the frame capture and the watcher's retry that no longer deletes a failed read), so R177's final checkpoint plays and trains on the cleaned code as it did when R177 ran.
falsifier: The frozen read of R177's final checkpoint (48 bodies x 6 game-minutes from power-on, seed 9001, lock-step, presses held at 0.75, plan 1) has castle below 33 or painting room below 23 of 48 before a first death; or the 5-minute training smoke from R177's weights and replay makes fewer than 200 online updates, logs a NaN, or logs a row with rec, dyn, contrast, critic, actor or sil outside half the minimum to twice the maximum of R177's own last 20 learner rows (rec 3.83-5.58, dyn 5.80-8.50, contrast 0.40-1.07, critic 5.06-6.69, actor 0.10-0.24, sil 1.27-2.64).
primary: Castle and painting-room entries of 48 before a first death in the frozen read (R177's own last read 39 and 27, R218's start read 37 and 27 without camera buttons); the smoke's online updates and loss magnitudes against R177's learn log.
p_success: 0.85
codex_budget_pct: 0
max_hours: 1
stop: Both parts end by themselves (the read after 6 game-minutes per body, the smoke after 5 live minutes); earlier only for a crash.
arms:
  - name: read
    what: R177's final weights (squirrel_practice_castle) read frozen with R177's own watch protocol, on cuda:2
  - name: smoke
    what: R177's learn command (Q3-squirrel-practice5) from R177's final weights and replay for 5 live minutes on cuda:2, no kept checkpoints; its weights are not used again
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref r177=$P/learn/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 > ../watch.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../smoke --labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0.5 --ratio 8 --envs 32 --minutes 5 --restart-every 6 --keep-min 0 --archive 0 --cap 900000 --gpus 2 --log-every 30 --ckpt $P/learn/learner.pt --device cuda:2 --learn-device cuda:2 > ../smoke.log 2>&1
---

**Why.** Step 0's acceptance (the owner's order of 10-29 evening): tests pass, R177's checkpoint loads, its frozen read gives castle at
least 33 and painting room at least 23 of 48, and a 5-minute training smoke updates like R177's own log. The checkpoint already
loads with every key equal (137 tensors, none missing or extra) and ruff F,E9 plus couch/tests/test_squirrel.py and
test_climb.py pass (27 tests). The read and the smoke run one after the other on cuda:2 while Q3-capture uses cuda:0 and cuda:1.
