# Learning to play from experience

The research goal is a single player that gets better through its own experiments in unfamiliar games. SM64 is the current environment. The [charter](AGENTS.md) defines the input boundary. All training episodes begin through normal gameplay. No hidden game state is used by the learner.

## Current result

[Two learned controllers](docs/STATE.md) reached the path beyond the first wooden bridge in Bob-omb Battlefield on 14/32 and 16/32 frozen starts, compared with 0/32 for the parent. A shifted control also crossed on 10/12 ordinary starts. All seven nonzero turns failed. A separate recovery study learned to compensate for 38/42 initial turns on the castle approach. No autonomous star yet.

[Full game](runs/lab/G6-traverse/20261212/exam/clean/gameplay.mp4) · [Key frames](runs/lab/G6-traverse/20261212/exam/clean/proof.jpg) · [Weights](runs/lab/G6-traverse/20261212/cross/latest.pt) · [Training history and limitations](runs/lab/G6-traverse/20261212/ORIGIN.md)

## Training from an earlier discovery

A small [neural player](couch/brain/skills.py) learns joint button and stick choices, together with a prediction of when it has reached each requested outcome. Its movement policy takes the current image, the change from the previous image and a learned goal vector. The original opening routine is shared. Goal names select vectors. They are not free-form instructions.

To learn more, [the training program](scripts/acquire.py) makes fresh visits under that policy. It can test controls, measure whether subsequent movements become effective, explore possible directions, ask a local visual teacher to propose interactions, and retry from new places seen in failed attempts. For a visible textured object, [the steering estimate](scripts/skill_geometry.py) compares scale and bearing changes under different inputs. Approaches used only in training are discarded when compiling the new shared policy. A fresh comparison against its predecessor is required before the new policy becomes the starting point of another round.

This example runs two training rounds on the workstation. It needs the existing practice index and independent opening checkpoint, local captures, the optional `practice` dependencies and a local OpenAI-compatible multimodal server. Here the worker uses GPU 1 for game rendering and CPU for its neural controller. Give it an unused output directory. `--budget` limits decisions per game including opening. Each round can contain multiple batches and use several gigabytes. Do not overlap the run with latency measurements.

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
py=~/venvs/gpu/bin/python
study=runs/lab/G4-acquire/20261212
"$py" -m scripts.acquire --start "$study/frozen" --out runs/local-practice \
  --seed 1753626 --rounds 2 --gpu 1 --url http://127.0.0.1:8792 \
  --model Qwen/Qwen4-35B-A3B-FP8 --workers 6
```

Read each `round*/status.json` for the current policy folder, pending opportunities, failed hypotheses, local call counts and total decisions. To continue from an existing complete round, repeat with `--resume`. No inference server is needed to run the resulting controller. Never use training judgments alone as evidence that a task was achieved. In development the teacher described a disappearing wall when a message cleared. The useful measurable result was that different subsequent movement attempts started producing repeatably different views.

## Earlier neural comparison

The [earlier frozen comparison](docs/STATE.md) used one goal-conditioned neural player to read a sign and grip a tree. It completed 14/40 assignments. It earned no stars and failed castle entry. The [footage](runs/lab/G2-motion/20261212/round3/interactions.jpg) shows every successful response to a nonzero turn by that player in the primary trial. The earlier example-based player still reaches the castle more often.

On the workstation, this runs the follow-up with a fresh output directory, local pretrained encoders and the archived evaluation actor. It uses the original follow-up seed for reproduction. Run it on an idle workstation. It launches 48 games for 80 seconds and records roughly 9 GB of RGB observations. The command requires the local run archive.

```bash
export g1=runs/lab/G1-gcrl/20261212
export e3=runs/lab/G2-motion/20261212/round3
bash "$e3/control.sh" "repeat_$(date +%s)" 17
```

The two assignments use the same trained weights. The controls remove extra goal guidance or send requested inputs to a different game. Each player receives a named goal selected by the evaluator. No language model serves the game loop.

## Where the training experience came from

1. [Acquire control](scripts/learn_access.py) from random play. Locate a period when actions have predictable effects. Test which earlier actions were prerequisites by removing them and starting new games.
2. [Discover interactions](scripts/learn_landmarks.py) using a local vision-language model, a manual and the player's own views. Try different approaches. Use camera-relative depth estimates during search and train on outcomes.
3. [Practice corrections](scripts/improve_landmarks.py) using the earlier visual judgments and fresh control experiments. This stage makes no language-model calls.
4. [Extend a failed approach](scripts/explore_landmarks.py) by sampling short continuations and reusing previously learned interactions. Verify a proposed transition by examining what happens next.
5. [Play](couch/brain/landmark.py) using frozen local weights. The controller matches two consecutive images to learned actions. The task name selects a learned goal. It cannot interpret arbitrary new instructions.

The independent player has learned a few interactions. It has earned **zero stars**. The [earlier campaign](docs/STATE.md) reached three stars using AI-assisted movements. None of those movements were supplied to the independent player.

## Comparing choices after practice

The [matched experiment](docs/STATE.md) compares the earlier spatial player with goal-conditioned imitation and contrastive control on fresh starts. To find the decisions separating success from failure in the original practice archive, install the optional `practice` dependencies and run

```bash
~/venvs/gpu/bin/python -m scripts.decision_pairs runs/lab/S9-spatial/20261212/frozen runs/choices.json
```

Each record points to two attempts in the same batch and the first time their requests differed. Index `rgb.npy` and `plans.npy` by time and attempt. The view at time `t` precedes the requested action at `t`. Unknown outcomes and identical request sequences supply no action comparisons. Later requests can also differ, so these pairs identify decisions worth investigating. They do not prove which action caused a win.

## Reproduce the spatial player

On the research workstation, use an unused output directory. This example reuses the independent opening checkpoint, previously grounded observations and logged intervention trials. It runs without a model server or new game launches. The practice archive and checkpoints are local and excluded from Git.

```bash
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=~/venvs/gpu/bin/python
data=runs/lab/S9-spatial/20261212
out=runs/spatial-rebuild
"$py" -m scripts.learn_landmarks --game sm64 \
  --opener runs/core/baselines/s8_access.pt --practice "$data/sustained" \
  --out "$out/first" --seed 76431604
"$py" -m scripts.improve_landmarks --game sm64 \
  --opener "$out/first/latest.pt" --practice "$data/sustained" --reuse "$data" \
  --out "$out/second" --seed 4457843
"$py" -m scripts.explore_landmarks --game sm64 \
  --opener "$out/second/latest.pt" --proposals "$data/complete" --practice "$data/causal1" \
  --out "$out/third" --seed 782917482
```

For new experience, omit `--practice` from the first and third commands and provide a local multimodal server using `--url` and `--model`. The experiment used Qwen4, the locally installed VGGT-SLAM fork with `--geometry-python ~/venvs/slam2/bin/python`, and `--gpus 0 1`. For the second command, point `--practice` to the first command's output and omit `--reuse`. The correction learner uses a cached DINOv3 encoder. For the third command, supply a teacher archive with at least one unfinished goal via `--proposals`. New runs may discover different tasks or fail. The programs assume the current adapter's analog stick representation, camera-relative movement, and a visible avatar.

Read [the results](docs/STATE.md), [failure modes](docs/FAILED.md) and [scaling questions](docs/SCALING.md) before extending the agent. The run cleanup is recorded under D099 in [the decisions ledger](lab/decisions.jsonl). Historical reports may reference retired source or raw captures that were removed. Git revision `8cc1b126` contains the retired training code.
