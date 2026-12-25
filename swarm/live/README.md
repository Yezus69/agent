# Headless gameplay with one cached transformer

**About 43,100 moments/s across 144 games** on one RTX 4090 and 42 EPYC 9575F CPU threads, one reserved for the controller. While the GPU decides for one group, others play. Interleaving four groups improved throughput by **28%**.

| Groups × size | Moments | Seconds | Moments/s | Independent repeat |
|---|---:|---:|---:|---:|
| 4 × 36 | 905,328 | 21.005 | 43,100.5 | 43,097.4 |
| 1 × 144 | 708,336 | 21.007 | 33,719.7 | 33,702.1 |

**Bottleneck.** Waiting for twin replies fell from 81.8% to 52.1% of wall time. With four groups, inference including transfers and synchronization took 40.2%, posting pads 6.2%, gathering and restarts 1.4%. CUDA samples averaged 326 µs for the network and 16 µs for transfers per batch. Each group waits for its slowest game. Try serving games as replies arrive, with independent cache positions.

**Method.** Each counted moment includes a twin report, one sampled pad and a completed step. Warm up 1,500 steps per game, then time through the last reply. Restarts cost time but earn no steps. Memory persists across lives. One random 7,238,802-weight FP16 transformer shares weights across groups. Each of four layers has six query heads, one KV head and a 1,500-slot ring per game. No pictures, reward or learning.

**Scope.** Equal numbers of star_isles, silent_shrines, toy_planets, pocket_kingdom, wide_ashes and ashen_keep. Stage uses pictures=False and aside=True. Inputs include health, progress, player xyz and up to 90 object IDs and positions. Deterministic pads left some players motionless. Sampling from network outputs restored movement on 86–100% of sampled steps by title. [Repeats](results.log) use identical seeds. Other mixes may differ.

**Run** from the repository; needs the worktree practice-worlds, the engine under runs/lab/worlds/20261223 and cc.

```sh
CUDA_VISIBLE_DEVICES=0 capped --max 30G taskset -c 0-41 ~/venvs/gpu/bin/python swarm/live/bench.py
```

Append `--groups 1 --batch 144` for one batch. Substitute `swarm/live/check_brain.py` to test cache wraparound.
