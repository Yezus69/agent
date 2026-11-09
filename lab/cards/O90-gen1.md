---
id: O90-gen1
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Pooling what three rarity-paid learners learned (summed learner statistics, merged memory of past places) and running three learners from the pool, each with its own lineage of remembered spots, carries the agent from the mountain's foot up the mountain - lives peaking above 1,600 / 2,000 after landing appear and the closest summit approach falls below O85-O89's
falsifier: an instrument failure (a pre-merge or end merge that fails, a crash, ms per tick above 150, no solves, novelty pay at zero after warm-up); no gameplay falsifier - this is one generation of a chain, read by climb curves and the frozen reads of its merged weights
primary: per learner and pooled - lives peaking above 1,600 / 2,000 / 3,000 after landing, closest approach to the summit, new course cells, HUD stars (scripts/climb_read.py)
base_rate: O85/O86 learners - no life above 1,600 except 1 (O86 learn, 1,691); closest 4,435-4,509; cells 1,734-1,759
base_rate_source: R510
max_hours: 2
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only (first window at 15 live minutes); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  A=$(ls -d /home/yezus/agent/runs/lab/O89-cont/*/learn | tail -1)
  O6=$(ls -d /home/yezus/agent/runs/lab/O86-learn/*/ | tail -1)
  for p in $A ${O6}learn ${O6}full; do for f in net.pt writer.pt novelty.pt frontier.npz; do test -f $p/$f || { echo "missing $p/$f"; exit 1; }; done; done
  ~/venvs/gpu/bin/python scripts/merge_write.py $LAB_RUN/start $B/writer.pt $A,${O6}learn,${O6}full --device cuda:0 --write 1000 > $LAB_RUN/merge_start.log 2>&1 || exit 1
  ~/venvs/gpu/bin/python scripts/merge_novelty.py $LAB_RUN/start $A,${O6}learn,${O6}full >> $LAB_RUN/merge_start.log 2>&1 || exit 1
  S=$LAB_RUN/start
  L="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --write 1000 --novelty-reward 0.001 --novelty-space state --lost-s 1000000 --archive 1 --ckpt $S/net.pt --write-from $S/writer.pt --novelty-from $S/novelty.pt"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn1 --device cuda:0 --gpus 0 --seed 9361 $L --front-from $A/frontier.npz > $LAB_RUN/learn1.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn2 --device cuda:1 --gpus 1 --seed 9362 $L --novelty-reward 0.003 --write-cap 2.0 --front-from ${O6}learn/frontier.npz > $LAB_RUN/learn2.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn3 --device cuda:2 --gpus 2 --seed 9363 $L --novelty-progress 1 --front-from ${O6}full/frontier.npz > $LAB_RUN/learn3.log 2>&1 &
  wait
  ok=""; for k in 1 2 3; do test -f $LAB_RUN/learn$k/writer.pt && test -f $LAB_RUN/learn$k/novelty.pt && ok="$ok,$LAB_RUN/learn$k"; done; ok=${ok#,}
  ~/venvs/gpu/bin/python scripts/merge_write.py $LAB_RUN/merged $S/writer.pt $ok --device cuda:0 --write 1000 > $LAB_RUN/merge_end.log 2>&1
  ~/venvs/gpu/bin/python scripts/merge_novelty.py $LAB_RUN/merged $ok >> $LAB_RUN/merge_end.log 2>&1
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/learn1 $LAB_RUN/learn2 $LAB_RUN/learn3 > $LAB_RUN/climb.json 2>&1
---
11-09 day, owner override D061: "it needs to get a star and not just reach Bob-omb's mountain". 0 Codex, no teacher, judge or
LLM. The one drive that moved the agent toward the summit is rarity of place (R510: the learner reached the mountain's foot
on its own, replicated on a second seed). The chain needs far more of that learning than one learner gets in two hours, so
from here three learners learn in parallel and are pooled after every generation (merge_write.py sums their statistics over
the common start, as O56-three did for coins; merge_novelty.py merges their memories so ground one learner explored stops
paying the others). The same drive covers the later links: a rare state pays, whether it is higher ground, holding a boss or
a star appearing, and a touched star pays 50. Each learner keeps its own lineage of remembered spots (frontier.npz).
learn2 gets three times the rarity pay (0.003) and twice the trust region (--write-cap 2.0): at the foot the policy may need a larger
departure from its habits than the 1.0 RMS logit cap allows (O89 at 85 minutes had not climbed). learn3 also steers its practice
engine by rarity. Frozen reads of the merged weights (with controls) are separate cards.
