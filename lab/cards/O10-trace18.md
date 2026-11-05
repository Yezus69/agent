---
id: O10-trace18
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: v11 runs end to end on the long run's exact command and its new parts act - (1) a step Terra's check confirms moves that body on to the next milestone of Terra's plan for the rest of its life, and a body ahead takes goals only for that milestone (Terra-picked spots, else spots at the place Terra names for it, else where its last step was made), is never restarted as lost, holds its shard's scheduled restart, has its presses near the target checked first, and gets a look from Terra every 60 s whose chosen frames become its goals (R397 - body 8 wandered 38 game-minutes after releasing the Chain Chomp; R398 - body 4 came within 492 u of the star and was restarted as lost at 6.5 minutes when its progress sense fell to 0.9 in the changed world); (2) Terra names the places of the milestones after the current one and picks spots at them before the earlier steps on the way, every 120 s; (3) at the decisive spot the policy's own move competes with Terra's moves on outcomes, so the pads self-imitation learned before confirmed pounds (R397 +2.23 log-probability) can act, and a still move holds the stick still from its start (R397 - on the post top bodies hopped with the stick still and pressed A 12 to 21 times, Z never); (4) an imagined death costs 1.0 in search and dreams everywhere while a real death near the frontier still pays -0.2 (R385 - a uniform price taught bodies to leave the Chomp's area; with 0.2 in search the critic's -0.22 for the post top made dying and living cost the same); (5) a quarter of each batch favours the highest Terra ratings (e times per 5 points), so a newly best-rated situation is learned within minutes; (6) a lost body is restarted after 90 s instead of 180 s (R397 - half of the castle-grounds time was spent in the moat); (7) no move is installed as proven any more (R398 - the proven move for the first stake pound was 'A then A', credited from the try running when Terra's frame showed the stake sunk 1 to 3 s after the pound, and took 46% of tries); (8) the moments around a star touch are labelled a step of the current star, so the approach to it is imitated; (9) the log reports milliseconds per tick by part of the loop
falsifier: Read after 40 live minutes by post_read.py, check_read.py and the surgery (telemetry for evaluation only) - a crash, a NaN, no learner updates, no dreamer output, no Terra labels, a part without gradient; no try of the policy's own move recorded at a spot; Terra's places not named for the milestones after the current one, or no Terra pick for one of them; any body moved on by a confirmed step that then takes a goal outside its own milestones, or is restarted as lost, while ahead; a live look asked but never answered; the Codex weekly meter rising more than 3 points
primary: instrument parts first (steps that moved a body on, goals taken for the body's own milestone, live looks asked and answered and their pins, places and picks for later milestones, tries of the policy's own move and their pay, imagined-death price in use); beside them pounds on the post per 20-minute window and lives with two and three pounds against R398, deaths within 1,200 u of the post per course body-hour against R398, seconds on the post top, castle-grounds share, and for any release the closest approach to the star
max_hours: 1
codex_budget_pct: 3
p_success: 0.65
stop: instrument failures only; the planned read is post_read.py, check_read.py, window_read.py and the surgery after 40 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O10-trace17/20261104-183206/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 40 --ckpt $TR/net.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 625 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 20 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-04 evening, after R398 (O10-trace17, v10.3, PP). The trace of the 10-hour run's exact command: it resumes O10-trace17's replay, frontier, vault, Terra's picks, places, milestone votes, lives and final network. Nothing in v11 names a game, course, object or star: the ladder is the milestone list Terra wrote from the brief, the places are Terra's own names from its reviews, every trigger is a Terra verdict or the agent's own senses, and the policy's own move is the learned controller acting.
