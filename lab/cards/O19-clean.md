---
id: O19-clean
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The 11-06 clean-up (the holders' special cases replaced by one star-progression rule for every body; the star head --task deleted; the dead Terra-pays-progress, dream front-death and strict-pick paths deleted) leaves the frozen path playing as before and the learning path running - the start network (O15-on at 45 minutes), frozen with no LLM in real time on new saves at O18-curve's seed, plays its first 10 minutes like O18-curve's start arm, and a 5-minute Terra-free learning run from it updates without error
falsifier: Read from frozen/log.jsonl, learn.log, learn/learn.jsonl and learn/log.jsonl - a crash, NaN or error in either arm; frozen late pads at or above 5% of body-ticks over minutes 3-10, or at or above 10% in any minute after minute 2; the frozen arm's mean over minutes 3-10 of still share, stick entropy, Z share, A share or plans per minute outside the range of O18-curve's start arm's minutes 3-10 (still 0.317-0.429, entropy 1.85-2.12, Z 0.083-0.117, A 0.161-0.251, plans 5739-6124; runs/lab/O18-curve/20261106-060451/start/log.jsonl); fewer than 100 learner updates in the learning arm, a non-finite loss, or no pub.pt reload by play; any LLM call
primary: the frozen arm's per-minute play statistics against O18-curve's start arm (same network, same seed, same GPU); beside them late pads, frame-to-pad latency, learner updates and every loss term of the learning arm
max_hours: 0.75
codex_budget_pct: 0
p_success: 0.85
stop: instrument failures only; read at the end of both arms
arms:
  - name: play
    what: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt, frozen, real time, 32 bodies, 10 minutes, seed 9106, cuda:1, games on GPU 1 (O18-curve's start arm without the other two arms beside it)
  - name: train
    what: the same network, lock-step, 5 minutes, empty replay (cap 320,000), no Terra (--judge-every 0), --mem 1, games on GPU 2, learner cuda:1, dreamer cuda:0; run after the frozen arm
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/frozen --ckpt $S --device cuda:1 --gpus 1 --frozen 1 --rt 1 --envs 32 --minutes 10 --seed 9106 --archive 1 > $LAB_RUN/frozen.log 2>&1
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --ckpt $S --envs 32 --minutes 5 --cap 320000 --keep-min 0 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 9107 --judge-every 0 --mem 1 > $LAB_RUN/learn.log 2>&1
---

11-06 morning, the clean-up the owner asked for ("its time for next session to clean up your mistakes and mess"). R423 showed a
change to play() can break every frozen arm at start, so the frozen path is read first, against the same network's own frozen
play at the same seed in O18-curve (its start arm). The learning arm checks the learner, dreamer and replay after the star head and
its replay field left the network; it uses no Terra and its weights are never used. Neither arm is a learning result.
Neither arm runs the thinker, so the star-progression rule is checked by unit tests and an offline read of O18-dense's
review history; the first window of the next Terra card checks it in play (log thinker.votes).
