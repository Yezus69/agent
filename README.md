# Couch: General Embodied Learning from Pixels and Controls

The goal is one general learning agent that plays any 3D video game or controls any physical body from raw pixels, continuous/discrete controls, and a manual-style text brief — and surpasses both its teacher and humans given experience. See [AGENTS.md](AGENTS.md) for the charter and hard constraints (`H1`–`H7`).

## Repository status

The Gate 0–5 2.5D SLAM/Dijkstra/candidate-dot navigation stack was retired (`D107`, preserved at git commit `8d8a3c31`; all evidence remains in `runs/`, `docs/`, `lab/`).

We are testing one universal, navigation-free embodied learning loop across two completely different 3D domains using the **exact same brain code** (`H6`):
1. **3D MuJoCo extreme-sparse-reward physics manipulation** (`arm3d`: barrier pick-and-place from raw monocular RGB pixels)
2. **Super Mario 64** (`sm64`: real-time 3D platforming/interaction from blank power-on)

Core architecture: frozen general vision/physics priors (`TriEye`: `DINOv3-B/16` + `Depth-Anything-V2-Small` + optional `V-JEPA 2`) + a single universal continuous action-chunk visuomotor policy & Twin-Q critic + latent world-model imagination + a frontier cognitive coach used sparingly during training (`H7`: zero paid calls at test time).

## Tests

```bash
~/venvs/gpu/bin/python -m pytest -q
```
