---
id: Q3-upgrade
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Paying the change of a 20-s median of the progress sense instead of the 1-s smoothed sense (far less flicker, views must last about 10 s to count) with a death that costs 1.0, R226's learner keeps improving where R226 flattened - continued for 60 minutes from R226's final state, its training course entries keep rising and its frozen play from power-on enters Bob-omb Battlefield more often than the same learner continued under R226's rules.
falsifier: Either K1 or K2 fails. K1 (the curve keeps rising, training, evaluation only) - the up arm's Bob-omb Battlefield entries per 6000-tick block have an OLS slope over the run whose 90 percent bootstrap interval (bodies resampled) is not above 0, or its entries over the last third of the run's ticks do not exceed the old arm's over the same ticks with a 90 percent bootstrap interval of the difference above 0. K2 (frozen) - the up arm's last four frozen reads pooled enter the course before a first death in fewer than 26 of 192 lives (R226's last four), or not more often than the old arm's last four pooled at one-sided Fisher p below 0.05.
primary: K1 and K2 on the up and old arms; beside them painting-room arrivals per block, power-on to castle, painting room and course (medians by third), deaths per episode, gross paid progress per minute, course depth (closest approach to the Chain Chomp's post, furthest from the course entry, highest point), frozen castle and painting-room reach, and the sense's ranking on the capture's own moments.
base_rate_source: R226
base_rate: 0
effect: R226's last four frozen reads 2, 4, 12, 8 of 48 (26 of 192); training course entries 11-16 per block over its last 30 minutes, painting-room arrivals about 30 per block throughout. R227 expected R226 continued unchanged to settle at 8-10 of 48 per read.
exposure_body_hours_per_arm: 53
p_success: 0.3
codex_budget_pct: 3
max_hours: 1.5
stop: The cap (60 live minutes); earlier only for a crash, NaN losses, an idle learner, a broken first window, the Codex meter at 80 percent (D031), or a constraint breach. First window at 10 minutes - both learners and senses update; in the up arm each death writes minus its life's positive paid progress minus 1.0 and gross paid progress per minute, up plus down, is at least 5 times below R226's; a looked-at sheet of the newest frames with their sense values ranks them sensibly; no telemetry in the loop. Frozen reads before the last four are not a stop reason (R209).
arms:
  - name: up
    what: R226's learn arm resumed from its learner.pt and learner_replay.npz (86,319 online updates), its judged pairs copied, the replay's old rows re-paid under the new rule from their own stored payments (--repay 1), paid by the change of the 20-s median (--ps-median 200, theta 0.5), a death costs 1.0 (--death-cost 1.0); the live judge as in R226 (16 pairs every 5 minutes, the last 2 s); 32 bodies on cuda:0
  - name: old
    what: R226's learn arm resumed the same way under R226's rules unchanged (the smoothed sense paid up and down, a death forfeits the life's positive progress, the replay's rewards kept) - Q3-onelearner2's learn arm for 60 minutes; on cuda:1
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's read on this code is R220 (34/23/0/7), not repeated; R226's last four reads are the regression line
trace: lab/cards/Q3-upgrade.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-onelearner/20261030-002356
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1 --ckpt $O/learn/learner.pt --judged-boot $O/learn/judged"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../up $A --repay 1 --ps-median 200 --death-cost 1.0 --minutes 60 --device cuda:0 --learn-device cuda:0 > ../up.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../old $A --minutes 60 --device cuda:1 --learn-device cuda:1 > ../old.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms up=../up,old=../old --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Step 5 of lab/proposals/2026-10-30-next-session-brief.md (owner D032 item 3: no long or continuation run until the
upgraded system shows it keeps improving), with the parts of steps 2-4 that do not rest on the judge. The judge did not pass its
bars with 30 s of history (R228), so the frontier probes and the history are not in this run (D032; owner's call).

**What the diagnosis of R226 found (its own logs, evaluation only).**
- The reward was about 95 percent flicker: last 20 minutes +10,451 and -9,917 paid (net 534), the shuffled control as much, rising
  threefold over the run as the sense's scale grew. The sense moves with the view, so views were paid.
- While the learner learned the paid jump (entries per painting-room visit about 5 to 40 percent), its walk slowed: median
  power-on to castle 78 s to 113 s, to the painting room 152 s to 233 s (control 68 to 76 s, 148 to 154 s); lives reach the course
  at about 275 s of a 360-s episode.
- Unpaid steps: lobby to painting room +0.28 (median sense step within a life, 37 percent of lives paid at least 0.5); inside the
  course the sense is unrelated to the distance to the post (rank correlation -0.04).
- Deaths were not the problem the brief assumed: R226's last four 29 of 192 is 7.25 per read against R220's 7 of 48; training
  deaths per power-on episode fell 0.42 to 0.15.

**What changes, and why it is not a new part.** The payment rule is replaced: the paid level is the median of the smoothed sense
over the last 200 lit ticks instead of the smoothed sense itself, and its change is paid up and down in steps of at least 0.5 as in
R226, so a life's payments still sum to its net change. A death writes minus the life's positive paid progress minus 1.0 (owner
D032 item 2). The replay's old rows are re-paid under this rule from their own stored payments, so the learner starts from
consistent targets instead of a cleared replay. Learner, sense, judge and every other setting are R226's. A first fix - pay only a
new best level held for 2 s - paid lives for the top of their zone's view spread (grounds-only lives 3.96 against castle lives
4.14) and was replaced before any long run (R230); replayed offline on R226's logged sense, the 20-s median keeps the zone steps
(grounds-only 0.08, castle 2.70, painting room 3.07, course 7.61) with gross payments 4.0 times the net instead of 38.4.

**How it would reach the Chain Chomp star.** It does not by itself: inside the course nothing new is paid (the sense is flat there
and the probes that would extend it rest on the judge). What it should show is whether the commute and the course-entry rate keep
improving once flicker no longer pays - the frontier then is the course, where the owner's decision on the judge applies.
