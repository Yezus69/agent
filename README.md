# Couch: Learning to Play Any Game from Pixels and Controls

The goal is one general learning agent that plays any video game from raw pixels, controller inputs, and a manual-style text brief — and surpasses humans given enough compute. See [AGENTS.md](AGENTS.md) for the charter and hard constraints (`H1`–`H7`).

## Repository status

This repository has been deep-cleaned back to its verified infrastructure, general perception/sensing primitives, and evaluation harness (`D100`). Every prior brain lineage (pure RL, novelty/Go-Explore, phase-clocked rehearsal tapes, strided-pixel skill chains, CAWL single-step intervention banks, GCRL/corridor recovery, Nova, and the 10-class Control probe tower) failed to produce an autonomous general player and has been deleted from the working tree.

All experimental evidence, checkpoints, saves, films, and failure analyses remain preserved:
- [docs/FAILED.md](docs/FAILED.md) — measured failure modes across every retired architecture
- [docs/STATE.md](docs/STATE.md) — full frozen evaluation ledger
- [docs/SCALING.md](docs/SCALING.md) — open research bottlenecks and evaluation bar
- [lab/results.jsonl](lab/results.jsonl), [lab/decisions.jsonl](lab/decisions.jsonl), [lab/baselines.json](lab/baselines.json) — append-only ledgers
- Git commit `097dd7be` preserves the retired source code in history.

## What remains

| Component | Path | Purpose |
|---|---|---|
| Game adapters & fleets | [couch/adapter/](couch/adapter/) | Lockstep and real-time (`>= 10 Hz`) pixels-in / pad-out bridges for SM64 (`H1`, `H4`, `H5`, `H6`) |
| Game configs & manuals | [couch/configs/](couch/configs/) | Manual-style text brief and control spec (`sm64.yaml`) |
| General 3D spatial eye (Gate 0) | [couch/brain/spatial3d.py](couch/brain/spatial3d.py), [scripts/gate0_eval.py](scripts/gate0_eval.py), [scripts/gate0_rt_verify.py](scripts/gate0_rt_verify.py) | Pure-pixel `DA3` + `MoGe-2` + CUDA-graphed `DINOv3-B/16` metric 3D geometry, 6-DoF pose with fade/cut reset, and general 3rd/1st-person avatar separation (`>= 10 Hz` sealed RT, `H1`/`H2`/`H5`/`H6` clean) |
| Embodied 10 Hz motor foundation (Gate 1–1.5) | [couch/brain/motor/](couch/brain/motor/), [scripts/train_gate1.py](scripts/train_gate1.py), [scripts/gate1_exam.py](scripts/gate1_exam.py), [scripts/gate1_rt_and_transfer.py](scripts/gate1_rt_and_transfer.py) | Cold-start sensorimotor avatar & control discovery, 15-tick self-supervised edge-aware 3D action-effect + pure-pixel hazard world model (`ActionEffect3DNet`, 1.95 ms MPC), and hindsight + imagination-distilled 10 Hz visuomotor policy (`MotorPolicy3D`, 0.61 ms) unified across `GOTO`/`LEDGE`/`LOOK`/`ORBIT`/`RECOVER`/`ENTER`/`INTERACT`/`CONFIRM` (`R1130`, `R1131`, `D103`, `D104`) |
| Local persistent 3D spatial map & geodesic routing (Gate 2–3) | [couch/brain/local_map3d.py](couch/brain/local_map3d.py), [scripts/train_traversability.py](scripts/train_traversability.py), [couch/brain/motor/arm.py](couch/brain/motor/arm.py) (`Gate2NavArm`) | Rolling 64×64 (`0.5 m`) zero-blur egocentric 2.5D/3D spatial memory fusing Day-0 `SpatialEye3D` walls/cliffs/doorways/elevation, self-supervised 1×1 pointwise `TraversabilityNet3D` (`< 0.2 ms` GPU, OOD-safe), online contact/hazard painting + DINOv3 hazard propagation, 0.45 ms 8-connected height-aware Dijkstra sub-waypoint routing, dry-shore escape, and off-FOV active camera alignment (`R1132`, `D105`) |
| Embodied spatial memory & epistemic System 1.5 / 2 brain (Gate 4 / Subproblem B) | [couch/brain/spatial_memory.py](couch/brain/spatial_memory.py), [couch/brain/subgoal_brain.py](couch/brain/subgoal_brain.py), [scripts/train_subproblem_b.py](scripts/train_subproblem_b.py), [scripts/eval_subproblem_b.py](scripts/eval_subproblem_b.py), [scripts/bench_vlm_spatial3d.py](scripts/bench_vlm_spatial3d.py) | 6-DoF room-graph memory, moving-actor 3D tracker, causal modal/fluid monitor, 44-d geodesic-aware `K=5` Osband randomized-prior `SubgoalBrainNet` (`< 1 ms`), and conformal epistemic gating into non-blocking local GPU-2 `Qwen4-35B` (`$0` API cost) with geodesic SoM tags and direct pixel-to-3D pointing fallback (`R1131`, `R1132`, `D104`, `D105`) |
| General visual backbone | [couch/brain/tri_eye.py](couch/brain/tri_eye.py), [couch/perception/encoder.py](couch/perception/encoder.py) | CUDA-graphed frozen `DINOv3-B/16` + `Depth-Anything-V2-Small` + optional `V-JEPA 2 ViT-L` (`< 5 ms/tick`, `H2`-clean) |
| Self-discovered screen indicators | [couch/brain/indicators.py](couch/brain/indicators.py), [scripts/discover_indicators.py](scripts/discover_indicators.py), [scripts/read_indicators.py](scripts/read_indicators.py) | Pure-pixel, game-agnostic discovery and temporal ordering of HUD counters/health meters from raw video |
| Fast GPU HUD senses | [couch/brain/hud_sense.py](couch/brain/hud_sense.py), [couch/agent/hud.py](couch/agent/hud.py) | Pure-pixel GPU HUD reader wrapper (`< 1.2 ms`) |
| Frozen RT evaluation & diagnostics | [scripts/gate.py](scripts/gate.py), [scripts/paired_exam.py](scripts/paired_exam.py), [scripts/motion_challenge.py](scripts/motion_challenge.py), [scripts/summit.py](scripts/summit.py), [scripts/film.py](scripts/film.py) | Sealed 10 Hz real-time exams, matched perturbations, save/star verification, and contact-sheet/video tools |

## Tests

```bash
~/venvs/gpu/bin/python -m pytest -q
```
