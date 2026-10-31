---
id: Q4-pain-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The complete system - R273's upgraded learner plus the health sense reading the frame's tokens (R284), pain written into the replay (minus an eighth of a death per unit lost) and charged to the decisions of the second before it (R287), and the danger head learning the coming pain as a sense (R288) - runs end to end for 15 live minutes from q4_pay_learn; the sense is about as accurate in live play as on the held-out replays, every pain lands in the replay without marking a death, the danger head learns, nothing runs away, and the end surgery verifies.
falsifier: Any of - a crash or NaN loss; the pain arm writing no pain, or more than 1 percent of its writes refused as late; a non-death negative reward that is not a whole number of eighths between -1.0 and -0.125, or a death not at exactly -1.0; the live sense (pain.jsonl against the arm's own telemetry, evaluation only) below 0.75 recall or 0.75 precision; the credit never on after its 1,000-update warm-up; the danger head's loss not finite or its mean output not below 0 after the warm-up; the summed press rate in the pain arm's last play-log row more than 1.5 times its first; the end surgery's mirror below cos 0.99999 for any group or a new idle or broken flag; a frozen read failing.
primary: none - an instrument; the checks above
base_rate_source: R273
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 13
p_success: 0.6
codex_budget_pct: 2
max_hours: 1.5
stop: The 15 live minutes, the surgeries, the live sense read and two frozen reads per arm after training. Earlier only for a crash, NaN losses, the Codex meter at 80 percent, or a constraint breach.
arms:
  - name: pain
    what: R273's learn command exactly (q4_pay_learn resumed with its replay; records pay with Terra relabels; death -1.0; Huber sense with the rising reserve; 3-s sense credit at 0.05) plus --health (R284's head), --pain 1 and --pain-k 10; the danger head trains by itself once pain is in the replay (a sense read in surgery, not in the credit); 32 bodies on cuda:0
  - name: nopain
    what: R273's learn command exactly, run at the same time on cuda:1 - the same system without pain (its danger head stays at zero)
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  A="--labels $L --seed 21 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 0 --minutes 15"
  mkdir -p ../surgery
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../pain $A --health $H --pain 1 --pain-k 10 --device cuda:0 --learn-device cuda:0 > ../pain.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../nopain $A --device cuda:1 --learn-device cuda:1 > ../nopain.log 2>&1 &
  p2=$!
  ( until [ "$(ls ../pain/ckpt_u*.pt 2>/dev/null | wc -l)" -ge 2 ]; do sleep 30; done; K=$(ls -t ../pain/ckpt_u*.pt | head -1); ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $K --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C,$R2,../pain --judged ../pain/judged --device cuda:2 --out ../surgery/pain_first.json > ../surgery/pain_first.log 2>&1 ) &
  wait $p1
  wait $p2
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../pain/learner.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run ../pain,$C,$R2 --judged ../pain/judged --device cuda:0 --out ../surgery/pain_end.json > ../surgery/pain_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/hurt.py live --runs ../pain --out ../live_sense.json > ../live_sense.log 2>&1
  wait $s1
  for seed in 9001 9002; do for arm in pain nopain; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref ${arm}_s${seed}=../$arm/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $seed --plan 1 --stick 0.75; done; done > ../watch.log 2>&1
---

**What is new against R273 (each part measured offline first).**
- **Health sense (R281, R282, R284).** The world model's state drops the health display (R281); a small head reads the display's units
  from the frame's own tokens, taught only by Terra's readings of the agent's own frames, counting a reading only at a confidence whose
  accuracy on Terra's validation frames is 99 percent. On held-out replays it catches 83 percent of losses (under water 85) and 81
  percent of its pains are real; its weights look at the POWER meter (saliency and occlusion).
- **Pain (R286, R287).** A lower reading held for 3 confident ticks pays minus 0.125 per unit (a whole display = one death) at the tick
  it first held; the replay keeps a pain column so Terra's relabels and the repay leave pain and deaths alone, and the 3-s credit ends
  at the replay's death flag, not at any negative reward. Each pain is charged only to the decisions of the second before it: over 3 s
  it churned presses (R286), over 1 s it steered offline decisions away from hits without churn (R287, at 1,000 updates).
- **Danger head (R288).** A small head on the world model's state learns the pain of the next 3 s from the agent's own pain; offline it
  tells moments before a real hit from calm ones at AUC 0.89 on held-out play. In the credit's potential it added nothing measurable to
  decisions, so it is a sense the surgery reads, not part of the credit.

**Beside the checks (evaluation only, not bars):** health units lost per body-minute and deaths in the frozen reads of both arms on seeds
9001-9002 against the frozen copy's four reads (0.60-0.89 units per body-minute, 5-12 deaths) and R273's learn read (0.93, 18 deaths);
course entries, trail start, presses; pains, danger and credit per 5-minute block; the looked-at sheets.
