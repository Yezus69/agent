---
id: Q4-pain-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: R289's complete system with each pain counted 10 times in the 1-s decision credit (R293's lead; replay, critic, danger head and self-imitation see pain at its natural size) runs end to end for 15 live minutes from q4_pay_learn without press runaway, and its frozen play after training loses less health and dies less than the same system without pain run at the same time.
falsifier: Any of - a crash or NaN loss; the pain arm writing no pain or more than 1 percent of its writes late; the live sense below 0.75 recall or 0.75 precision; the credit never on after its 1,000-update warm-up; the summed press rate in the pain arm's last play-log row more than 1.5 times its first; the hack meter above +0.3 in 5 consecutive log rows; the end surgery failing or flagging a new idle or broken part; a frozen read failing. Read beside, not a bar (forecast 0.3) - the pain arm's health lost per body-minute in its four frozen reads at least 10 percent below the no-pain arm's, with no fewer course entries before a first death.
primary: none - an instrument; the checks above, and health lost and deaths in the frozen reads beside them
base_rate_source: R289
base_rate: 0
effect: none - an instrument; R289 (pain counted once) frozen health lost 0.91 vs 0.80 units per body-minute, deaths 37 vs 26 of 96 lives
exposure_body_hours_per_arm: 13
p_success: 0.6
codex_budget_pct: 2
max_hours: 1.75
stop: The 15 live minutes, the end surgery, the live sense read and four frozen reads per arm after training. Earlier only for a crash, NaN losses, the Codex meter at 80 percent, or a constraint breach.
arms:
  - name: pain
    what: R289's pain arm exactly (q4_pay_learn with its replay; records pay with Terra relabels; death -1.0; Huber sense with the rising reserve; 3-s sense credit at 0.05; self-imitation 0.05; R284's health head; minus 0.125 per unit lost; pain charged to the last 1 s) with --pain-c 10; 32 bodies on cuda:0
  - name: nopain
    what: R273's learn command exactly, run at the same time on cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  A="--labels $L --seed 21 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 0 --minutes 15"
  mkdir -p ../surgery
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../pain $A --health $H --pain 1 --pain-k 10 --pain-c 10 --device cuda:0 --learn-device cuda:0 > ../pain.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../nopain $A --device cuda:1 --learn-device cuda:1 > ../nopain.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../pain/learner.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C,$R2 --judged ../pain/judged --device cuda:0 --out ../surgery/pain_end.json > ../surgery/pain_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/hurt.py live --runs ../pain --out ../live_sense.json > ../live_sense.log 2>&1
  wait $s1
  for seed in 9001 9002 9003 9004; do for arm in pain nopain; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref ${arm}_s${seed}=../$arm/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $seed --plan 1 --stick 0.75; done; done > ../watch.log 2>&1
---

**Why (R293).** Offline, pain counted 10 times in the 1-s decision credit kept held-out decisions before real hits less likely than calm
ones through 2,000 updates (-0.19, beyond its shuffled twin by -0.13, beyond no pain), with presses flat (0.40 vs 0.41) and route
decisions still following height gain; counted once (R287) it faded by 2,000, and live (R289) the agent with pain lost more health than
without (0.91 vs 0.80 units per body-minute in two frozen reads each). It was found in a read-beside arm, so this run confirms it in
live play with fresh data, beside a no-pain arm run at the same time.

**Changed against R289:** --pain-c 10 in the pain arm; four frozen reads per arm on seeds 9001-9004 (192 lives each; R289 read two and
its seeds disagreed, 21 vs 10 deaths and 16 vs 16); the end surgery with its danger readout (surgery.py now maps the danger head).

**Beside the checks (evaluation only):** health lost per body-minute and per minute under water, deaths, course and castle entries
before a first death and seconds to them, climbs past 1,600, presses and stick entropy, in the four frozen reads per arm and against
the frozen copy's four reads (q4_pay_learn: 0.60-0.89 units per body-minute, 5-12 deaths); training-time health lost per 5-minute
block; pains and the hack meter per minute; the looked-at sheets.
