---
id: Q3-review2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Labelled by gpt-6.1-terra's reviews of whole lives instead of two-moment pairs, the progress sense pays the steps the pairwise labels left flat - inside the castle and inside the course - so the learner continued 60 minutes from R232's up arm gets further into Bob-omb Battlefield toward the summit than the same learner continued with the pairwise judge, without losing its course entries.
falsifier: Either D1 or D2 fails. D1 (depth, training, evaluation only) - over the last third of the run's ticks, the rev arm's course visits' median closest 3-D approach to the summit plateau is not nearer than the up arm's with a 90 percent bootstrap interval of the improvement above 0 (scripts/keeps.py --depth 1, D1_summit). D2 (no regression, frozen) - the rev arm's last four frozen reads enter the course before a first death less often than the up arm's at one-sided Fisher p below 0.05.
primary: D1 and D2; beside them the per-visit furthest distance from the landing and the climb, the closest approach to the Chain Chomp's post, K1/K2 as in R232 (training course entries per block, frozen course entries), painting-room arrivals, castle reach, gross payments, reviews and pairs per minute, and the sense's within-life order on R233's reviewed capture lives.
base_rate_source: R232
base_rate: 0
effect: R232's up arm - last-third course visits' closest summit approach median 8,855 (old 8,873), climb q90 0-200; frozen course entries last four 56 of 192. Every course visit ends near the barred gate about 1,100 from the post; nothing climbs.
exposure_body_hours_per_arm: 53
p_success: 0.3
codex_budget_pct: 3
max_hours: 1.5
stop: The cap (60 live minutes); earlier only for a crash, NaN losses, an idle learner, a broken first window, the Codex meter at 80 percent (D031) or a constraint breach. First window at 10 minutes - both learners and senses update; the rev arm has completed reviews with no tool items, chunks built from them, review sheets looked at; no telemetry in the loop. Frozen reads before the last four are not a stop reason (R209).
arms:
  - name: rev
    what: R232's up arm resumed (learner.pt, learner_replay.npz, judged pairs; median payment 200, death cost 1.0), the live judge in review mode - 8 lives per round every 120 s (half those whose smoothed sense peaked highest, half random), 96 frames each in time order, Terra's milestones (runs/lab/Q3-terra-review/dev/rubric/rubric.json), high effort, reviewer instructions, finer wording, 64 pairs per review drawn among 24 anchor frames whose windows are stored once, the label pool capped at 200 review chunks in memory (R235), with a 1-point equal band (inside one life a rating difference above 1 orders frames right 0.998-1.000 on dev; the trace's 5-point band labelled whole grounds lives equal); on cuda:0
  - name: up
    what: R232's up arm resumed the same way with its pairwise judge unchanged (16 two-moment pairs every 5 minutes, medium effort, the last 2 s); on cuda:1
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's read on this code is R220 (34/23/0/7), not repeated; R232's up arm's last four reads (56 of 192) are the regression line
trace: lab/cards/Q3-review.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-upgrade/20261030-060900
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $O/up/learner.pt --judged-boot $O/up/judged"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rev $A --judge-review 8 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --minutes 60 --device cuda:0 --learn-device cuda:0 > ../rev.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../up $A --judge-every 300 --judge-pairs 16 --minutes 60 --device cuda:1 --learn-device cuda:1 > ../up.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms rev=../rev,up=../up --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Rerun of Q3-review (R235, BR).** Its rev arm's learner was killed by the kernel's memory limit 21 minutes into play: every
judged pair stored both frames' full windows (78 MB per review) and the pool held a second concatenated copy. Before it died its
frozen reads were 12, 19, 22, 22, 24 of 48 against the pairwise arm's 18, 15, 12, 13. The design and bars are unchanged; reviews
now store 24 anchor frames once (about 15 MB) with pair indices, the pool samples without copying and keeps the newest 200 review
chunks in memory (Q3-review-trace2 measures the memory on real frames).

**Why.** The owner (10-30): "Terra as a judge is very competent ... its probably how you tested the judge or the harness. figure out
how to use Terras intelligence." R233 (PP): given each moment inside its whole life in time order, Terra orders moments of one life
right (R228's own pairs 0.944, every backward pair; lobby vs painting room 37/37) where the two-moment harness scored 0.58 and 0.81.
Inspection of its dev reviews (three agents, about 230 tiles looked at): it names places right and pays no off-route view; its
misses were ties from a compressed scale, flat inside areas - the course's lower trench, where every course visit of R232 ends,
rated 30-31 end to end. The finer wording (the same spot the same number, nearer the way on higher inside an area, one decimal)
halved same-area ties on dev (0.77 -> 0.33) and ordered in-course pairs with summit gaps of 1,000 or more at 0.954 against 0.902
(a clock 0.908). Labels come only from pairs inside one review, so the drift between reviews that failed R233's cross-life
in-course bar does not enter them.

**What changes, and why it is not a new part.** The judge's labels: each call reviews a whole life that just ended and yields up to
64 pairs (R226-R232: one pair per call); the sense, its Bradley-Terry loss, the payment and the learner are R232's. Lives are chosen
without telemetry - by the agent's own sense (half those whose smoothed sense peaked highest) and at random.

**How it would reach the summit star.** If the sense learns the trench's order toward its exit and the climb, the learner is paid
for leaving the place where every visit now ends; the summit's king and the star need more than this card shows.
