# Learning to play from experience

The goal is one learning process that uses a game's visible output, controls and manual, gains skills through play, and reuses them when the goal changes. [The charter](AGENTS.md) describes the boundaries. SM64 is the current experiment.

## What the player can do

**The player earned zero stars in 32 new, frozen 10 Hz games.** It entered the course in 31 and started the summit conversation in five. The earlier navigation player started zero conversations, and a control copying another game’s inputs started one. Neither control collected a star. [Full matched results](runs/lab/Control/20261212/memory/frozen/primary.json)

In unpaced practice the player earned and saved Big Bob-omb on the Summit. It began at the title screen on a blank file. A separate run of the exported weights on those same 36 training starts reproduced all 174,600 requested inputs from the pictures, including the one game that earned the star. The star persisted after reboot.

The first attempt to resume stalled at the changed file selector. The next player learned when its controls worked again but [failed to enter the course in 16 timed games](runs/lab/Control/20261212/memory/continuity/clock/natural_summary.json). After training on delayed inputs the [latest player](couch/brain/response.py) started the new race on 12/16 fresh 10 Hz starts from the earned save, versus 0/16 for its predecessor and 8/16 for copied controls. **No second star.** [All runs](runs/lab/Control/20261212/memory/continuity/reaction/natural_summary.json)

[Watch from power-on](runs/lab/Control/20261212/memory/active_contact/export/start11.mp4) · [Watch the 26-second pickup clip](runs/lab/Control/20261212/memory/active_contact/refine39/collection11.mp4) · [Check the reboot](runs/lab/Control/20261212/memory/active_contact/refine39/reboot/t65.png) · [Inspect the experiment](runs/lab/Control/20261212/memory/ORIGIN.md)

Practice runs can pause for computation. The [separate evaluation](runs/lab/Control/20261212/memory/frozen/design.md) starts a live game clock and checks actual commands against the native logs. Only new starts count toward the main result. The [results ledger](lab/results.jsonl) and [research notes](docs/STATE.md) distinguish these rates from development observations.

## What learned

| Experience | Training source | Deployed behavior |
|---|---|---|
| Commands followed by movement in the player's own images | [Motion](scripts/learn_motion.py), [3D supervision](scripts/lift_views.py) | [Predict displacement for candidate commands](couch/brain/control.py) |
| Persistent changes to visible counters | [Discover indicators](scripts/discover_indicators.py), [reinforce approach](scripts/learn_control.py) | [Choose a target and correct course](couch/brain/control.py) |
| Failed approaches, messages, falls and subsequent movement | [Infer actuation](scripts/learn_contact.py), [learn steering and reactions](scripts/learn_terrain.py) | [Navigate](couch/brain/terrain.py) and [act relative to a moving entity](couch/brain/relative.py) |
| A new object appeared after an interaction. Earlier attempts missed it as the camera changed scale. | [Refit contact locations and the response](scripts/learn_pursuit.py) | [Recognize the opportunity, refine contact estimates, and act](couch/brain/pursuit.py) |
| Progress changed the starting screen and available interactions | [Test for visual effects of actions](scripts/learn_transfer.py) | [Reuse movement and approach](couch/brain/transfer.py) |
| The same command had different effects at two delays | [Learn from adjacent observations](scripts/learn_response.py) | [Estimate the delay from movement and its visual effect](couch/brain/response.py) |

The local vision-language model proposed hypotheses from the manual and the player's own images. Several of its judgments were wrong. We checked changes in actual play. A researcher designed experiments, inspected failures and chose which approaches to test. The code does not yet independently discover a whole campaign. The previous researcher-directed star sequences were excluded from this training.

## Reproduce the practice player

Run from the repository root on the research workstation. The local archive includes previously learned weights, practice data and general vision models. Git contains the source. The game, its assets and the training archive are not distributed here. This step refits the pursuit behavior given the earlier player and recorded observations. It does not repeat every prior exploration experiment.

```bash
export PYTHONPATH=.:$HOME/venvs/jepa/lib/python3.12/site-packages
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=$HOME/venvs/gpu/bin/python
study=runs/lab/Control/20261212/memory
out=$(mktemp -d runs/pursuit.XXXXXXXX)
"$py" -m scripts.learn_pursuit --start "$study/packed/experiment.pt" \
  --practice "$study/packed/practice.pt" --out "$out/player.pt" --device cuda:0
```

The game loop loads `couch.brain.pursuit:PursuitArm` and local vision weights. It requires no API or teacher process. The [recorded launcher](runs/lab/Control/20261212/memory/frozen/run.py) specifies all controls, seeds and checkpoint hashes. To play a new matched group, use the same environment and leave the workstation free of competing runs. The full RGB record uses about 29 GB.

```bash
"$py" -m scripts.paired_exam --arm couch.brain.pursuit:PursuitArm --trained "$out/player.pt" \
  --start-arm couch.brain.continuation:ContinuationArm \
  --start runs/lab/G11-hypotheses/20261212/joined/frozen/latest.pt --shuffle \
  --seed "$("$py" -c 'import secrets; print(secrets.randbits(31))')" --bodies 8 --ticks 5200 \
  --device cuda:0 --gpus 1,0 --turn-degrees 0 --turn-ticks 5 --out "$out/play"
```

The comparison includes the earlier navigation policy and a player receiving a neighboring player's commands. Inspect `fleet.json`, each player's `meta.json` and the recorded images before interpreting a result.

## Continue from the earned save

These refits use recorded training observations and the existing visual navigation weights. The [protocol](runs/lab/Control/20261212/memory/continuity/reaction/plan.md) starts each game from power-on. The only file copied into the game is the save generated during the winning practice attempt.

```bash
q="$study/continuity"
"$py" -m scripts.learn_transfer --start "$out/player.pt" \
  --navigation runs/lab/G5-recover/20261212/compile_r2/spatial_recover.pt \
  --continuation runs/lab/G8-compose/20261212/compile_g8_r2/g8_spatial_after.pt \
  --practice "$q/transfer_data.pt" --device cuda:0 --out "$out/transfer.pt"
"$py" -m scripts.learn_response --start "$out/transfer.pt" \
  --views "$q/latency76/features.pt" --probes "$q/motion_probe" --out "$out/response.pt"
"$py" -m scripts.paired_exam --arm couch.brain.response:ResponseArm --trained "$out/response.pt" \
  --start-arm couch.brain.transfer:TransferArm --start "$out/transfer.pt" --shuffle \
  --initial-save "$study/active_contact/refine39/games/sim11/sm64_save_file.bin" \
  --seed "$("$py" -c 'import secrets; print(secrets.randbits(31))')" --bodies 8 --ticks 2500 \
  --device cuda:0 --gpus 1,0 --turn-degrees 0 45 -45 90 -90 135 -135 180 --turn-ticks 5 \
  --out "$out/continue"
```

## More experiments

[Earlier sensor and motion training](runs/lab/Control/20261212/RUN.md) · [Interaction learning](runs/lab/Control/20261212/novel/ORIGIN.md) · [Independent exploration loop](scripts/acquire.py) · [Known failures](docs/FAILED.md) · [Scaling questions](docs/SCALING.md)

Earlier spatial and goal-conditioning reproduction commands are preserved in Git at `3e04a004:README.md`.
