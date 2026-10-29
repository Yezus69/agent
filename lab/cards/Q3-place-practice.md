---
id: Q3-place-practice
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Replacing the scene-fade reward with a general frontier drive (0.1 for reaching a place no body has ever been at, by the learned place sense; deaths -1; no fade or stored arrival pays), with the place memory built from the agent's own replay so its familiar world starts familiar, lets the same practising lineage learn to go further, so that frozen bodies from power-on explore more of Bob-omb Battlefield as practice grows, without losing the castle, while the outcome-blind twin does not.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 8 game-minutes, seed 9001, evaluator telemetry only), the learner's last four checkpoints pooled visit no more than twice the start read's distinct 500-unit cells inside Bob-omb Battlefield per read, or the one-sided rank slope of those cells across the learner's checkpoints is not positive, or its castle entries before a first death fall more than 8 of 48 below the start read.
primary: Distinct 500-unit cells visited inside Bob-omb Battlefield, summed over the 48 bodies of a read (bob.cells_total), per checkpoint and arm; beside it bodies entering the course, bodies 2,000 units from the entry, climb, castle and painting room before a first death, water share on the grounds, deaths; in practice the drive's pays per body-minute by zone (scripts/pays_audit.py), new places per minute and the agent's own deaths.
base_rate_source: R181
base_rate: 0
effect: R181 - on R177's recorded practice this rule's exact returns are grounds +0.050, castle +0.031, painting room +0.086, BoB +0.241 (gamma 0.997, deaths included); R177's start entered the course in 4 of 48 bodies within 6 game-minutes.
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 2
stop: The cap (90 live minutes); earlier only for a broken instrument (learner not updating, NaN losses, pays not written, the radius collapsing), a crash or a constraint breach.
arms:
  - name: learn
    what: squirrel_practice_castle's weights and replay (R177 learn, arrival pays removed from the replay and the stores), the place sense from Q3-place-audit3 kept training, place memory primed from its own replay, 32 bodies practising from power-on with a game restart every 8 game-minutes, split learner on cuda:0, batch 32 x 64, half of each batch from the stores (deaths only), focus 0.5, self-imitation 0.05, presses held at 0.75, curiosity 0.01
  - name: control
    what: R177's twin weights and replay with the identical schedule and drive on cuda:1, its place memory primed from its own replay; its reward and return targets come from independent pools (outcome-blind); it shares the learner's pretrained place sense, which carries no reward
  - name: frozen
    baseline: squirrel_practice_castle
    what: both starts read at the beginning with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  PL=/home/yezus/agent/runs/lab/Q3-place-audit3/20261028-193505/place.pt
  A="--labels $L --seed 31 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0.5 --ratio 8 --envs 32 --minutes 90 --restart-every 8 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --novel 1 --habit 0.01 --novel-floor 0 --prime 1 --arrive 0 --store-arrivals 0 --place 1.0 --place-init $PL"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --shuffle 1 --ckpt $P/twin/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt,twin_start=$P/twin/learner.pt --envs 48 --minutes 8 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** The owner (10-28): a reward paid between scenes cannot reach a star or carry to other games. A frontier drive pays inside
any level from the agent's own senses: reaching somewhere no body has ever been, by a place sense learned from its own frame
sequences. R179-R181 checked three habituated forms on R177's recorded practice: the place sense works (pays fall on genuinely
new places, 0.81 vs 0.62 base; familiar areas close over time) but every graded form paid the familiar grounds' corners enough to
value the castle below the grounds. Paying only never-seen places (the Go-Explore count rule) values BoB-reaching play about five
times the grounds there; this rule was chosen after those three failures, by analysis on the same replay, so it is a bet this
card tests, not a validated design. Everything that made R174-R177's better player stays: practice from power-on with natural
restarts, exact discounted returns, self-imitation of presses that beat the critic, the split learner. Lives are 8 game-minutes
so bodies that reach the course (about 3 minutes in) have time inside it.
