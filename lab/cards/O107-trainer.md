---
id: O107-trainer
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: Moved off the third GPU and slowed to two updates a second, O107-seen's critic trainer keeps following the five pooled processes and republishing the critic they re-read, and the processes on the third GPU tick under 150 ms again
falsifier: the trainer crashes or never publishes; the pooled processes stop re-reading the critic (far_loads flat for 5 minutes); ms per tick on O107-seen's p2 and hold still above 150 five minutes after the move
primary: the trainer's rows (streams 5, held-out explained variance, loss); far_loads on the lead; ms per tick by process
base_rate: at minute 4 of O106-told and O107-seen the four processes on cuda:2 ticked at 174-227 ms beside both trainers at five updates a second, the other eight at 103-108
base_rate_source: R535
max_hours: 1.8
codex_budget_pct: 0
p_success: 0.8
stop: a crash; the planned end with O107-seen
command: |
  T=/home/yezus/agent/runs/lab/O107-seen/20261110-054535
  ~/venvs/gpu/bin/python scripts/far_train.py --runs $T/lead $T/p1 $T/p2 $T/p3 $T/p4 --init $T/pool/critic.pt --out $T/pool/critic.pt --minutes 92 --rate 2 --device cuda:1 > $LAB_RUN/far_train.log 2>&1
---
11-10, owner override D063. An instrument fix inside O107-seen's first window, not a change to its pay, learner or arms:
its critic trainer ran on the third GPU beside four play processes and O106-told's trainer, and those four processes fell
to half speed. The first trainer is ended by its PID and this one takes over from the critic it last published. No
telemetry, nothing of O106-told read or written.
