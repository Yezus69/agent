# COUCH

An agent that learns unfamiliar 3D games from pixels at 10 Hz, with a slow VLM teacher.

The spec is `docs/COUCH_agent_architecture.md`. It is the only source of truth. Appendix A holds every number
(mirrored verbatim in `couch/configs/default.yaml`), section 13.1 the layout, 13.2 the milestones, 13.3 the
tests that must exist, Appendix D the gradient-ownership oracle. Build from it; do not reinterpret it. A
deviation (a third GPU, 20 Hz, a different emulator) is reported as a deviation.

## Tree (2026-09-12, M0 built)

```
couch/adapter/base.py            section 3 types; STICK (named grid cells), stick_dir
couch/adapter/sm64.py            Sm64: the GameAdapter over Sm64Process (lockstep timestamps, acks, boot, reset)
couch/adapter/sm64_process.py    the native SM64 game over a TCP bridge, hash-checked against binaries/manifest.json
couch/adapter/sm64_boot.yaml     power-on -> file select -> intro, controller only, 2352 frames
couch/perception/encoder.py      DINOv3 (bf16, CUDA graph, 2.2 ms/frame), PCA fit/apply, desc
couch/perception/exposure.py     causal exposure from acks (3)
couch/student/blocks.py          the one attention / SwiGLU / RMSNorm implementation (bf16 streams)
couch/student/{compressor,rssm,kvring,planner,goal_encoder,grounder,hudcnn,heads}.py   5.1-5.6; rssm.py holds the deferred-weight-grad scan
couch/student/model.py           Student: groups(), step (actor, one CUDA graph), wm_forward, goal_path, plan, policy, sem_forward, mgr_forward
couch/assessor/{psi_kappa,versions,thresholds}.py   8.1, 8.2, tau_K from FPR
couch/learn/{losses,vtrace,rewards}.py   9.3, 9.4 real-data V-trace, 1.1/8.4 segments, shaping, carry-forward
couch/learn/trainer.py           one update (10.2, C.3) minus HER/imagination/anchors/plasticity (M4); 8 AdamW groups; CUDA graphs
couch/memory/replay.py           6.6 memmap store, hz every 16, jpeg, goals table, window sampler
couch/runtime/{actor,publish,learner}.py   10.1 tick, 9.7 publish with state rebuild, 10.2 loop
couch/configs/default.yaml       Appendix A (byte-identical); configs/__init__.py: load(game)
couch/tests/                     79 tests; the 13.3 names that apply to M0 exist
scripts/m0_actor.py              the actor gate: real game + student, 3000 paced ticks, one publish
scripts/m0_learner.py            the learner gate: random replay, synthetic providers, `B T [starts|all]`
scripts/build_sm64_port.ps1      rebuilds binaries/ (gitignored) from extern/sm64-port + the two live patches
```

Not built yet (13.1): perception/hud.py, tracker.py; memory/topomap.py, ledger.py, schemas.py, skills.py; verifier/; teacher/;
manager/; learn/her.py, imagination.py, qh.py, plasticity.py, anchors.py; runtime/teacher_loop.py, probe.py, calib.py, checkpoint.py.
The actor feeds zeros and masks for HUD, tracker, map, ledger and manager inputs (goal instance 0) until M1-M3 exist.
`git log` before `9a1de86` is history, not reference.

## M0 (13.2), measured 2026-09-12 on this box

- p99 tick with the teacher's 12-image prefill on the same GPU and the learner ladder on the other: 28.0 ms (p50 9.7, max 34)
  over 3000 paced ticks on the real game (`scripts/m0_actor.py`), 0 lag ticks, 80 LIVE-shaped requests of ~1485 prompt tokens
  at 4-6 s each. Gate < 40 ms: met. Exposure exact on every tick.
- Publish swap on the tick thread: 0.18-0.39 ms (bf16 live student, one flat buffer, raw copy_); rebuild of 128 ticks ~300 ms on
  a side stream. Gate < 1 ms: met. `test_publish_state_rebuild` is bit-exact.
- Learner on random replay, every stream: 3.16 updates/s at B=12, T=48+1, burn-in 64 (13.7 GB); the spec rung B=16, T=64+1 gives
  2.32/s (17.6 GB, GEMM-bound: ~412 ms of SM work per update against 333 ms). The rung is the bottom of 9.1's own ladder.
  Deviation to report: L_open rolls out from 4 starts per window (`Trainer.open_starts`; every start costs 2.31/s at B=12).
- Decisions made at M0: SM64 declares `[("stick_l","grid",25), ("btn","tap_hold",14)]` (no stick_r/trig: the N64 has neither;
  the C buttons are the camera), so S=15 sub-factors and 67 logits, not the default gamepad's 20/104. Lockstep time is game time:
  `capture_ns = frame_id * 1e9/30`, one command id per set_pad, a tap is two ACTFRAMEs under one id. The teacher shares
  torch cuda:0 = PCI index 1 (bus 0x42). Window starts are multiples of 16 so the stored (h,z) initialises the burn-in exactly.
  A 10 Hz paced loop on an idle GPU downclocks it (tick 9 -> 40-50 ms); measure with the teacher running.

## Substrate (the SM64 game the adapter wraps)

13.1 names `adapter/sm64_mupen.py`; this box has a patched sm64-port native build instead, which satisfies
section 3 in lockstep exactly. `couch/adapter/sm64.py` wraps `Sm64Process`; the bridge facts:

- `Sm64Process(instance_dir, seed, executable=binaries/sm64.us.strict.exe, framebuffer=(320, 240), visible=False)`; `start()` verifies the exe's sha256 against `binaries/manifest.json`, launches it hidden, fast, strict-pixels, takes the single-process mutex and does the hello + SEED handshake. The client speaks only ACTFRAME and QUIT; the strict build refuses every state command at the wire anyway. No savestates inside the agent, by construction.
- `send_act_frame(sx, sy, buttons, repeat=3)` then `recv_frame()` -> `(rgb uint8 [h,w,3], tick, action_seq)`; `act_frame` does both. One tick = one ACTFRAME with `repeat=3` at native 30 fps; `realtime=False`, exposure exact, `ambiguous` always 0. A tap (`tap_frames=2`) is two calls (2 frames pressed, 1 released). Pipeline the send before the student forward.
- Buttons: A 0x8000, B 0x4000, Z 0x2000, START 0x1000, C-up 0x0008, C-down 0x0004, C-left 0x0002, C-right 0x0001. Also valid on the wire: D-pad 0x0800/0x0400/0x0200/0x0100, L 0x0020, R 0x0010. Stick axes are ints in [-127, 127], north = +y. The game applies an 8-unit deadzone, subtracts 6 and caps the magnitude at 64, so every raw magnitude >= ~70 is the same full run and ~40 is a walk: map grid cells to {-127, -40, 0, 40, 127} (diagonals ~28 and ~90 per axis), not to evenly spaced levels. The N64 has no right stick: SM64 declares no `stick_r` factor, the C buttons are the camera. Every button slot is named (`BUTTONS` in sm64.py): macros and CONTROLS address controls by name; stick directions by the `STICK` names in base.py.
- Framebuffer 64x48..640x360; the hidden Windows surface may widen a narrow request (160x90 came back 232x90): read the reply's shape. 320x240 is 4:3, P=300 (4.1). `reset()` = QUIT, relaunch with a new seed, replay `sm64_boot.yaml` then A x3 frames + 30 idle, three times, plus 30 idle. Never branch on game state.
- Measured 2026-09-12 through `couch/adapter/sm64_process.py`: start 1.2 s, the boot record 0.4 s (fast mode, no vsync), 1.1 ms per 3-frame tick, so the game costs ~1% of the 100 ms tick.
- A bridge error is fatal for the run (never auto-restart; 10.4 restarts from checkpoint). One native process per box (`exclusive=True` takes a named mutex).
- Every ACTFRAME reply carries a 24-byte TELEMv1 tail, kept raw in `Sm64Process.telem` (`struct '<IhhBBhfff'`: frame idx, level, area, flags {1 paused, 2 death, 4 holds King Bob-omb, 8 game complete}, reserved, stars, x, y, z). It is privileged state. The agent never unpacks it; an owner-side scorer for M3/M5/M6/M7 may (level 6 castle inside, 9 Bob-omb Battlefield, 16 grounds, 26 courtyard).

## Weights (HF cache `C:/Users/Asav/.cache/huggingface/hub`, token saved, all verified 2026-09-12)

- `facebook/dinov3-vitb16-pretrain-lvd1689m`: `AutoModel`, 85.7M params, `last_hidden_state` = [CLS, 4 registers, patches]; 320x176 -> 225 tokens, 320x240 -> 305; 12.5 ms/frame eager bf16 on a 4090 (4.1 wants 2-3 ms: compile + CUDA graph).
- `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`: `gemma-4-26B_q4_0-it.gguf` + `gemma-4-26B-it-mmproj.gguf`. Served by `C:/Users/Asav/tools/llamacpp/llama-server.exe`; 18.7 GB VRAM at `-np 2 -c 16384`; a one-image JSON-schema query answers in 1.8 s with correct HUD reads and a box on the 0-1000 grid.
- `unsloth/embeddinggemma-300m` (Google's repo is license-gated on this account; same weights): `AutoModel`, 302.9M params, 768-d.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 C:/Users/Asav/tools/llamacpp/llama-server.exe -m <q4_0.gguf> --mmproj <mmproj.gguf> --host 127.0.0.1 --port 8090 -np 2 -c 16384 -ngl 99 -fa on --jinja --image-max-tokens 280 -b 4096 -ub 4096
```

Request facts: `--jinja` is required for `chat_template_kwargs: {enable_thinking: false}`; `response_format: {type: json_schema, json_schema: {schema}}` compiles to a grammar; check `finish_reason == "length"`; per-image token budgets are set by pre-resizing the image, not by a request field; an aborted request needs the socket closed (not urllib); never put example values in a prompt (the model copies them).

## Box

Windows 10. Python `"C:/Program Files/Python310/python.exe"` (torch 2.13 cu126, transformers 5.13). GPUs by PCI order: 0 = RTX 2080 Ti (monitor), 1 and 2 = RTX 4090. Torch's default order puts the 4090s at cuda:0 and cuda:1; pick devices by name or set `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Appendix A's cuda:0/cuda:1 are the two 4090s, never the 2080 Ti. Call `torch.cuda.set_device` once per process and `torch.set_num_threads(1)` in the actor. Use bash, not PowerShell, for tooling here; the build is `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_sm64_port.ps1 -Mode strict` (MSYS2 at C:/msys64).

## Style

George Hotz. Delete before adding; collapse structures; no abstraction layers; no comments, no docstrings; small diffs; a file that is touched leaves smaller. No placeholder modules, no TODO stubs, no unused parameters. Plain functions and tensors over classes. `ruff check` and `ruff format` at 120 columns.

## Run

```bash
"C:/Program Files/Python310/python.exe" -m pytest -q
```
