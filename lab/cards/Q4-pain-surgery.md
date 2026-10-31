---
id: Q4-pain-surgery
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The D038 surgery of Q4-pain-trace's arms, which broke there because the surgery did not map the danger head's loss to its group, runs on the saved checkpoints with the mapping fixed - the pain arm's mirror check verifies for every group including the danger head, no new idle or broken part appears, and the live-trained danger head ranks the parent replay's held-out moments before real health losses below calm ones (telemetry for scoring only), while the no-pain arm's danger head stays at zero.
falsifier: A crash; any group's mirror cosine below 0.99999 in the pain arm's end surgery (0.9999 for the world model under bf16, as in R273); a new idle or broken flag beyond the lineage's known ones; the pain arm's danger head AUC (calm over pre-hit) below 0.6 at the end.
primary: none - an instrument; the surgery's mirror, flags and danger readout
base_rate_source: R273
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 0
p_success: 0.7
codex_budget_pct: 0
max_hours: 1
stop: a crash; otherwise the three surgeries
arms:
  - name: pain_first
    what: the pain arm's second kept checkpoint (about minute 10) against q4_pay_learn, over q4_pay_learn's replay with Q4-pay's telemetry for zones and the danger readout
  - name: pain_end
    what: the pain arm's final checkpoint, the same way
  - name: nopain_end
    what: the no-pain arm's final checkpoint, the same way (its danger head never saw a pain)
command: |
  set -e
  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  T=/home/yezus/agent/runs/lab/Q4-pain-trace/20261031-150137
  K=$(ls $T/pain/ckpt_u*.pt | sort -V | sed -n 2p)
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $K --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C,$R2 --judged $T/pain/judged --device cuda:0 --out ../pain_first.json > ../pain_first.log 2>&1
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $T/pain/learner.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C,$R2 --judged $T/pain/judged --device cuda:0 --out ../pain_end.json > ../pain_end.log 2>&1
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $T/nopain/learner.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C,$R2 --judged $T/nopain/judged --device cuda:1 --out ../nopain_end.json > ../nopain_end.log 2>&1
---

**Why.** Q4-pain-trace's two surgeries crashed (surgery.py's TERMS had no entry for the danger head's loss term). The fix maps it, adds
the danger head to the per-state heads and the credit curves, and adds a readout scored by telemetry (evaluation only): over the
replay's held-out-in-time ticks, moments 0.5-2.5 s before a real fall of health units (no fall in the first 0.4 s, in play throughout)
against calm moments (no fall in the next 4 s), the AUC of the danger head, the critic, the 3-s baseline and the outcome head. The
trace saved no replay of its own (--save-replay 0), so the parent's replay - which has no pain rewards - carries the batch and the
sweep; the readout reads the live-trained heads on the parent's play.
