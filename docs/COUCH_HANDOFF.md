# COUCH — handoff

Canonical handoff, condensed on 2026-09-15 during the repository cleanup. The full per-run narrative up to `05a07fc` is in git history (`git show 05a07fc:docs/COUCH_HANDOFF.md`). Nothing is running. The last run (run8) was stopped at the user's request. No castle-to-course entry, boss completion or Power Star has ever been achieved. No gameplay improvement has been attributed to trained weights.

## 1. Mandate

Solve the learning problem, implement it, and demonstrate competent SM64 play: enter the castle, enter a painting/course, beat the boss, collect a Power Star. Show that the improvement is retained in the student weights. Movement-only diagnostics are intermediate checks.

- First-principles redesign beyond the spec is authorized. Reuse what works; do not assume the spec must work or that only wiring is missing.
- [COUCH_agent_architecture.md](COUCH_agent_architecture.md) was designed by Fable 5.1 and GPT-6 Pro without measurements on this machine. It is a preserved reference, not proof of learnability. Keep it byte-identical: SHA256 `de293c40aa69c2e94fb5f6052bae19221fa5dc5e2516b676a14d1c4effe3c7f0`, 150,794 bytes. `scripts/m5.py` archives it into every run's `source.tar`, and `scripts/m4b.py` hashes it.
- Constraints:
  - Frames, controller and a text brief only.
  - No human gameplay data or routes, no privileged state as a training input, no savestates. A normal adapter reset is allowed.
  - Owner telemetry is for evaluation only.
  - The same architecture must learn other games through an adapter; weights need not transfer.
  - Two RTX 4090s, 10 Hz, useful learning in hours.
  - Pretrained open models and working memory are allowed; learned competence must live in weights.
- The original brief also asked for these to be addressed: partial observability, control latency, stable continual optimization, credit assignment, forgetting, memory that reinterprets past failures, no enter/exit loops, and no novelty sinks such as circling in the moat.

## 2. What exists

| Path | Capability and limit |
|---|---|
| [couch/adapter](../couch/adapter/) | Native SM64 lockstep bridge (`realtime=False`), frames/pad at 10 Hz, exact action exposure, normal reset |
| [couch/perception](../couch/perception/) | Frozen DINOv3-B/16 + fixed PCA, HUD crops, DINO and RGB trackers, effect-table servo |
| [couch/student](../couch/student/), [couch/learn](../couch/learn/) | RSSM world model, KV ring, planner, goal-conditioned actor/critics, SEM/MGR heads, assessor, V-trace, filtered and motor BC, HER, gated imagination, plasticity, anchors |
| [couch/teacher](../couch/teacher/), [teacher_loop.py](../couch/runtime/teacher_loop.py) | Frozen Gemma requests (LIVE, CONTROLS, HUD, VERIFY, RETRO, STRATEGY, CONTROL_REVIEW, grounding, menu), guards, admission |
| [couch/manager](../couch/manager/), [couch/memory](../couch/memory/), [couch/verifier](../couch/verifier/) | Goal/attempt lifecycle, directed topomap, ledger, schemas, replay, skills; typed completion checks |
| [couch/runtime](../couch/runtime/) | Actor tick graph, learner, publish with state rebuild, checkpoint/final save, initial transfer, rehearsal of finalized runs |
| [scripts/m5.py](../scripts/m5.py), [scripts/m4b.py](../scripts/m4b.py) | Live run plus owner scorer; frozen-weight matched evaluation |
| [scripts/build_sm64_port.ps1](../scripts/build_sm64_port.ps1) | Native strict build from `extern/sm64-port` plus `scripts/patches` |

## 3. Why it has not learned (diagnosis, 2026-09-14)

Code, spec and runs 1-8 were read, and every root cause was adversarially re-checked. Also recorded in user memory `couch-why-no-learning-2026-09-14.md`.

1. **Before the first Star, every signal about progress comes from one frozen, greedy VLM.** Gemma writes the goals, boxes, criteria, VERIFY answers and motor reviews. The only teacher-independent objective signal is a Star, and there were 0 real root events in 38 live runs. So `R_root` and `y_H` stay at 0, `lambda_prior` stays 1, and the manager's "progress with experience" path (Q_H calibration needs 3 root events) never engages.
2. **The teacher's errors are systematic, so repeated queries do not average them out.**
   - It boxed the HUD camera icon as an enemy in 11-13 of 17-19 pointing probes.
   - Run2 re-proposed "enter the castle" 27 times while already inside.
   - Run5 treated the 8-star door as "the star painting" in 67 of 105 interior goals, and paid a framed wall sign as the star painting.
   - At M2, RETRO order-swap agreement was 0.26 (B preferred 50/58) and camera-only clips scored 0/20.
3. **Paid credit is scarce and lands in the wrong place.**
   - Runs 1-8 paid 7 completions; 1 was a real physical transition (run4 castle entry).
   - Only 1 of 8 real castle entries was paid. Run2 predates transition review, and two run5 entries fell under shelved goals.
   - VERIFY rewards are stamped at the answer tick during injected-neutral waits (`verifier.waiting` in actor.py; `complete(self.t)` in confirm.py). V-trace therefore scales them by rho = pi(neutral): 0.0005-0.006 in run5, median about 0.25 in runs 4 and 6b.
   - Enabling actions lie 31-176 ticks before payment.
   - Shaping is nearly silent: 50 of 14,134 run5 text-goal ticks had |F| > 0.01.
4. **Imitation collapsed the policy.**
   - About 294 reviewer-positive ticks exist: 98% forward stick cells, 288 of them with every button "release".
   - Motor BC supervises all 14 factors (`override |= student_motor` in trainer.py), a departure from spec 4.7, which masks only the factors actually set.
   - Result: P(A) sits at the unimix floor (0.0067), and lateral or back stick is at most 5.5% of student ticks. The collapse began earlier, from servo held-gain BC and skill consolidation.
5. **Action-effect models do not generalize.**
   - IDM held-out accuracy is 8.7% against 96.8% train, below the majority class.
   - The effect table has no state index.
   - The only valid RSSM action-sensitivity test (long_gemma) gave 0.952 against a gate of < 0.8. Imagination never produced an update.
   - The map is 3-10 view-cluster nodes shared by the interior and exterior; this is secondary.
6. **Runtime.** 59% of post-probe ticks in runs 2-8 were injected neutral (config dependent: 71-76% in runs 2, 4 and 8, 53% in run3, 49.6% in runs 5 and 6b). Motor labels are capped by review throughput: run5 had 240 student trials, 56 student-trial reviews with 5 positives (73 reviews and 8 positives overall).
7. **Painting near miss (run5, ticks ~16129-18758).**
   - At 17275 Mario stood in the Bob-omb painting room facing the painting.
   - LIVE proposed entering it with an A tap and later forward+A.
   - Guards rejected 7 of 12 proposals for a missing target box (`place_transition`/`state_change` box requirement in guards.py). Dedup rejected 4 more; it was poisoned by the false wall-sign completion because the dedup key ignores the criterion.
   - Earlier, a menu heuristic rejected 12 dialogue clears.
   - Mario stayed pinned on a pillar until the run ended on a learner stall.
8. **Process.**
   - The longest continuous run was 37.6 game-minutes, against 3 h / 12 h gates.
   - M1-M3 gates failed and M4b was never run. Code changed between every run.
   - Only held-out action prediction changed with weights: the run2 episode went 0/19 to 19/19, a forward-magnitude shift.

A working design therefore needs:
- A progress signal that the frozen teacher does not author and that improves with experience.
- Exploration and credit that cover buttons and jumps.
- Milestones that can be repeated.
- Proof from the frozen matched comparison.

Cheap implementation defects to fix regardless:
- Stamp verified rewards at the judged frame, or mask verification holds.
- Supervise only set factors in BC.
- Allow box-less painting goals.
- Include the criterion in the dedup key.

A conditional RLS effect predictor was tried and rejected: held-out scaled MSE 16.24 against 12.95 for the table.

## 4. Experimental configuration

`couch/configs/default.yaml`, `sm64.yaml` and the spec are unchanged. [motor_learning.yaml](../couch/configs/motor_learning.yaml) is the opt-in live configuration; its departures are:

- Settled action effects: 4 valid intervals, 8-tick holds, 5 samples. RGB tracking with area-weighted potential.
- Teacher full-controller macros of at most 2 s, with neutral settling. Blind two-order CONTROL_REVIEW, whose `clip_labels kind=2` give exact-endpoint BC.
- Signed motor credit: negative 0.25, sample fraction 0.5. (The weak frozen-teacher prior at 0.1 was removed on 2026-09-15.)
- Recurring student practice: 2 s trials, 1 s settle, 30 s epochs, replay `motor_trial` byte.
- Independent transition, scene and goal-switch verification with a neutral wait of at most 30 s. Reserved STRATEGY without thinking.
- Independent life-loss evidence. Rehearsal of finalized runs every third batch.
- Eager learner (`cuda_graphs: false`, `release_cuda_cache`). 6 GiB checkpoint reserve, 2 GiB minimum free. Exception-safe final save with a `clean_exit=false` restart guard. Mmap initialization.
- M4b disables practice, teacher macros, servo and the learner. It keeps teacher goal guidance and the confirm/recover reflexes, so its result measures teacher-guided control, not teacher-free competence.
- Rejected or unapplied: Qwen2.5-VL-7B teacher, extra SCENE pass, single-frame criterion gate, staged RGB scale search, LIVE thinking.

## 5. Retained learning state

Everything is under ignored `runs/learning_loop_20260914/`.

| Item | Path | Identity |
|---|---|---|
| Full state (model, optimizer, EMAs, approved 4840 blob and sidecar) | `motor_learning8/checkpoints/final-1789439999283-4850.pt` + `final.json` | step 4850, approved 4840, clean_exit, SHA256 `4776d671e3a08052a2e338214181bd69706271c0069456b80725632003defdcd` |
| Fixed PCA | `motor_learning8/pca.pt` (identical in every kept run) | `b797bea1712a6824a58da149de9514d48a72f545238ae01693b1f58b9c628c0c` |
| Run8 effective config | `motor_learning8/config.yaml` | motor_learning.yaml plus `learn.rehearsal` (absolute source paths) |
| Rehearsal sources | `motor_learning2` (+ `review_staged/review_all36.jsonl` `95eb5649…`, `review_all36.manifest.json` `c8148f5e…`), `motor_learning3`, `motor_learning4`, `motor_learning5`, `motor_learning6b` | Admission (`couch/runtime/rehearsal.py`) needs `run.json` rc [0,0], `checkpoints/final.json`, `pca.pt`, `source.tar`, `config.yaml`, `replay/`, `teacher.log`, `map/snapshot.npz`, `hud_schema.json`. Replays are NTFS-compressed. |
| Frozen-eval baseline | `motor_learning2/initial/weights.bin` + `weights.json` + `motor_learning2/initial.json` | step 980, SHA256 `e41569b537b2c17bf6accb1055d588e1ccdde5de69caa827952d016dc9ae5427` |
| Teacher launch record | `teacher560.json` | exact llama-server args |
| Matched-eval launcher | `start_matched_eval.py {baseline,trained} --training motor_learning8 --baseline-training motor_learning2` | runs `scripts/m4b.py`; both flags are required (the defaults point at moved runs) |

Lineage: run8 started from `evaluation_audit7/eager2` 4764. That descends from `trainer2` 4762, which was initialized with approved model 4760 over optimizer/EMA 4741 (run7's unapproved updates were lost). Run8's own replay is kept but rejected by current admission, because it has no reviewed motor episodes. `runs/m1_1/replay/{jpeg.bin,offsets.bin}` are kept as the fixture for `couch/tests/test_teacher_client.py`.

## 6. Operating this computer

- Windows 10. Use bash. Python is `C:/Program Files/Python310/python.exe` (bash: `/c/Program Files/Python310/python.exe`), with torch 2.13/cu126 and transformers 5.13. `rg` is unavailable.
- GPUs by PCI index: 0 = RTX 2080 Ti (never used for learning), 1 = teacher + actor, 2 = learner. CUDA, PCI and DXGI indices are different namespaces.
  - Actor/learner child environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1,2`, `SM64_DXGI_ADAPTER=2`, `PYTHONPATH=.`, cwd = repo.
  - Torch's default CUDA order puts the 4090s at cuda:0 and cuda:1 and the 2080 Ti at cuda:2, so always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` before choosing indices.
  - Isolated GPU tests use PCI2 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`), never beside a live actor/learner. CPU tests use `CUDA_VISIBLE_DEVICES=-1`. A full CPU suite writes about 14 GiB of fixtures into its `--basetemp`; remove it afterwards.
- Teacher, with child env `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`:
  - Command: `C:/Users/Asav/tools/llamacpp/llama-server.exe -m <gemma-4-26B_q4_0-it.gguf> --mmproj <gemma-4-26B-it-mmproj.gguf> --host 127.0.0.1 --port 8090 -np 2 -c 16384 -ngl 99 -fa on --jinja --image-max-tokens 560 -b 4096 -ub 4096 --reasoning-budget 512`
  - Models are in `C:/Users/Asav/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it-qat-q4_0-gguf/snapshots/d1c082be9cf3c8a514acf63b8761f4b41935842e/`.
  - Request facts: `--jinja` is needed for `enable_thinking: false`; `json_schema` response formats compile to a grammar; check `finish_reason == "length"`; image budgets come from pre-resizing; an aborted request needs its socket closed; never put example values in prompts.
- Other cached weights: `facebook/dinov3-vitb16-pretrain-lvd1689m`, `unsloth/embeddinggemma-300m`.
- Live run: `scripts/m5.py RUN SEED MINUTES unwhitened http://127.0.0.1:8090 CONFIG [INITIAL_CHECKPOINT INITIAL_PCA [MODEL_BLOB MODEL_SIDECAR]]`.
  - Initial transfer keeps model, optimizer and EMAs, and starts fresh replay, working memory and validation.
  - A new run needs a new directory, a clean git tree and at least 25 GiB free.
  - Stop through the run's `STOP` file and let the final checkpoint finish.
- Frozen evaluation: `scripts/m4b.py RUN BLOB SIDECAR PCA --config CONFIG --seed SEED --minutes 15 --unwhiten-tracker`, then `scripts/m4b.py compare BASELINE TRAINED OUTPUT`. `compare` rejects mismatched source hashes, so run baseline and trained on the same code.
- Native build: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_sm64_port.ps1 -Mode strict`.
  - Needs MSYS2 at `C:/msys64`, the ignored baserom, and clean git trees.
  - Needs `extern/sm64-port` at `9b76826c` on local branch `codex/dxgi-render-device`. Its 19 commits are not on any remote, so do not delete it.
  - Output: `binaries/sm64.us.strict.exe`, SHA256 `94662dae49263b7f8f5384a53005397f927f07402ae0073a961c7df1b49a29de`, plus `manifest.json`.
- The GPU tracker DLL `binaries/tracker_<sha256(tracker.cu)[:16]>_sm_89.dll` rebuilds automatically with VS2022 + CUDA 12.6 when `tracker.cu` changes. `.gitattributes` pins `*.cu` to LF so the checked-out bytes keep hashing to the cached `tracker_031b17b9034d4ba5_sm_89.dll`; with CRLF the tag becomes `4d6c3a57c222e104` and every run rebuilds through nvcc.
- Resources: CUDA-graph training expands the Windows pagefile by about 12 GiB, so the motor learner runs eager. Full-loop p99 was about 49.5 ms with teacher load, against a 40 ms spec gate.

## 7. Run ledger

| Run | Source | Ticks / wall s | Full / approved | Outcome |
|---|---|---|---|---|
| motor_learning | 65da7d9 | 793 / 106 | 980 | probe only |
| motor_learning2 | 9c1ce96 | 8,795 / 907 | 1733 / 1720 | assisted castle entry 3891 (also 5948, 6011); unpaid |
| offline_rehearsal2 | — | 120 updates | 1853 / 1840 | reviewed-label rehearsal |
| motor_learning3 | e33f8ec | 9,192 / 947 | 2651 / 2640 | moat, off-screen entrance stall |
| motor_learning4 | 7ff0f9f | 9,187 / 950 | 3360 / 3360 | castle entry 5476, paid crossing 5534 |
| motor_learning5 | cbf626b | 18,758 / 2,034 | 4446 / 4440 | entries 3109 (student practice), 4461, 5208, 5845; Bob-omb room near miss; learner stall |
| ordinary40 | — | 40 updates | 4486 / 4480 | first rehearsal of runs 2-4 |
| motor_learning6 | 16165e4 | 170 | — | failed at rehearsal PCA admission |
| motor_learning6b | c188ae2 | 3,974 / 428 | 4713 / 4700 | false HUD life_lost; poor STRATEGY |
| ordinary20a / ordinary8 | — | 28 updates | 4741 / 4740 | unknown life boundaries masked |
| motor_learning7 | ac20bb0 | 1,576 | approved 4760 | ENOSPC; optimizer state lost |
| trainer2 | — | 2 updates | 4762 / 4760 | model 4760 over optimizer 4741; graph memory profile |
| eager2 | — | 2 updates | 4764 / 4760 | eager memory profile |
| motor_learning8 | d9c7868 | 2,589 / 289 | 4850 / 4840 | no entry; stopped by user |

Earlier: M1 IDM gate failed (1.7%). M2 RETRO agreement 0.26 and camera-only 0/20. M3 castle entry 0/2 and 0/1. There were 27 random-init runs with 0 entries. `painting_20260914/long_gemma` ran 38 min with no entry.

## 8. Working rules

- Judge learning by behavior under the frozen matched comparison, never by losses, counters or tests.
- Never silently discard learned state; record lineage here.
- Record intentional departures and measured outcomes in this file rather than creating another handoff.
- Review action/exposure timing, target identity, goal/reset boundaries, reward endpoints and gradient ownership together before spending live time.

## 9. Cleanup of 2026-09-15

- **Git:**
  - Removed `scripts/{m0_actor,m1,m2,m3,prerequisites,diagnose_idm,diagnose_servo,diagnose_tracker,profile_learner}.py`, `couch/configs/control_bootstrap.yaml`, `couch/tests/test_prerequisite_approval.py`, `docs/archive/`, and a few unreferenced symbols.
  - Synthetic trainer fixtures moved from `scripts/m0_learner.py` to `couch/tests/synthetic.py`.
  - All of it is recoverable from commit `05a07fc`.
- **Ignored data:** everything under `runs/` except section 5, plus the unused `extern/{mast3r-geometry,nitrogen,open-p2p}` clones and the stale tracker DLL, was moved to `C:/Users/Asav/couch_removed_20260915/` with the same relative paths, and the user then deleted that content (about 190 GB; free space went to 225 GB). Only the retired SigLIP observer package and its rebuild inputs remain there.
  - That covers owner evidence, films, telemetry, audits, preflights, superseded checkpoints and publications, and M0-M3/prerequisite/painting/control runs.
  - Provenance paths that point there are historical. `motor_learning8/initial.json` still names the moved 4764 initializer.

## 10. Second cleanup pass, 2026-09-15

`codex/painting-20260914` was fast-forwarded into `main` (it was 20 commits ahead and main had nothing it lacked) and the branch was deleted. Everything below is recoverable from git.

Deleted as dead code:
- `couch/runtime/episodic_retry.py` and its `main.py` wiring: its only switch, `runtime.retry_after_lost_s`, exists in no committed config.
- `Version.phi` in `couch/assessor/versions.py`: no caller; both call sites blend inline.
- Tests `test_episodic_retry.py`, `test_servo_area_guard.py` (subsumed by `test_motor_bootstrap.py` and `test_servo_settling.py`) and `test_imagination_training.py` (subsumed by `test_imagination_gate.py` and `test_imagine.py`).

Deleted as failed experiments (each measured, none produced anything):
- The SigLIP2 mechanics observer: `couch/teacher/observer.py`, its `teacher_loop.py` scheduling, the `teacher.motor.mechanics` config block and `test_observer.py` / `test_mechanics_schedule.py`. It was selected once, ever, with `selected=false`. Its package and rebuild inputs moved to the holding folder.
- The weak frozen-teacher action prior: `motor.priors`, its trainer/learner wiring, `learn.bc.motor_prior_weight` and `test_teacher_prior.py`. It supplied 79 and 105 prior ticks in runs 6b and 8 with no outcome credit.
- Dialogue memory: `menu_history`, the LIVE prompt injection, `teacher.grounding.remember_dialogue` and `test_dialogue_memory.py`. The MENU_VISIBLE check itself stays. It did not unblock the run5 near miss.

Fixed: `.gitattributes` pins `*.cu` to LF, so the cached tracker DLL matches `sha256(tracker.cu)` again.

**Not deleted, deliberately.** Two audits proposed removing about 100 "unreferenced" keys from `default.yaml`. That is wrong: `couch/learn/trainer.py:175` builds optimizer keys as `lr_{group}`, so `learn.opt.lr_*` and similar dynamic lookups do not appear as literals. The config mirrors the spec's Appendix A; leave it alone unless each key is checked at runtime.

**Known defects, none fixed here (each changes behavior):**
- `couch/teacher/admission.py:90` gives unforced LIVE a priority above CONTROLS whenever `teacher.admission.interleave_bootstrap` is set, so CONTROLS can never be popped while a LIVE is queued: 30 pushed, 0 popped in runs 6b and 8.
- `couch/teacher/schema.py:6` reads `load()['teacher']` at import, so schema image budgets never see `motor_learning.yaml`.
- `couch/teacher/guards.py:204` catches `KeyError` from `decode_macro` and reports it to the teacher as `requery: <key>`, so a missing context key is retried forever instead of failing loudly.

## 11. Direction after the 2026-09-18 review (proposed; owner decisions pending; nothing built)

Source: a literature sweep, a repo inventory and a four-critic red-team, all in [COUCH_EVIDENCE_2026-09-18.md](COUCH_EVIDENCE_2026-09-18.md). This section replaces no earlier section and records no measurement.

**What the review found beyond section 3.**
- Every run was paced (`Actor.run(pace=True)`, about 9 ticks/s). The bridge steps at about 650 ticks/s and a pre-pivot `Sm64Fleet` (`git show 60e9ae4^:src/agent/sm64_env.py`) stepped 8 instances. Total experience, about 3e5 steps, is 100-1000x below every long-horizon precedent found (RAM-state SM64 RL: 0.6-12M steps per skill; DreamerV3 diamonds: about 30M steps with programmatic milestone rewards). No pixels-only, no-demo SM64 star has been published by anyone.
- Retained replays are 56-79% stick-centre with A on 1-2.6% of ticks, which by itself explains the below-majority IDM and the action-blind RSSM.
- TELEMv1 carries true Mario xyz, level, area and stars every tick. It was never used to benchmark a component, and the old `telem.bin` files are gone. `scripts/m4b.py` was never executed live and keeps teacher guidance on.
- v7 (`git show 60e9ae4^:docs/ARCHITECTURE.md`) and COUCH both stalled in the Bob-omb painting room. Neither failure was diagnosed against ground truth before the design was replaced.
- Literature: zero-shot VLM yes/no verification of an intended goal is 50-77% accurate with a false-positive bias; area naming, neutral hindsight description and single-image pointing are usable. Hindsight BC on undirected play scores about 0-11% on OGBench visual tasks. Every long-horizon success used deterministic programmatic reward, cell or coordinate novelty with a return mechanism, 1e7+ steps and small policies. A learned world model should not be load-bearing while the real game runs faster than real time.

**Working rules added by the review.**
1. The project's asset is a results table (git hash, seeds, N, Wilson 95% bound), not a design document. No new architecture document until the first rows exist.
2. One mechanism per rung. No mocks (the game boots in about 1.4 s). Nothing is composed before it is measured alone against telemetry.
3. No VLM yes/no pays reward. Milestones are ordered, once-per-episode pixel events; detector acceptance is telemetry-free, and telemetry only scores that procedure (false positives per 1e5 ticks, recall, timing).
4. Every evaluation is frozen-weights and teacher-free, starts after a random-length random-action prefix, and reports a blind-student control and the best constant-action and open-loop-tape baselines beside it.
5. The deployed agent's evaluation-time inputs are written down before any rung that trains a student.

**Ladder.**
- R0 (at most about 400 lines on `Sm64Process`, no learner, no VLM): opt-out singleton lease, `SM64_RL_NO_AUDIO=1`, fleet stepping, per-tick frame + action + TELEMv1 sidecar. Harness check: the recorded open-loop castle route reaches level 16 -> 6 on 8/8 instances (never training data). Throughput table for N = 1, 4, 8, 12: bare, with batched DINOv3, learner-inclusive, with VLM wait. Baselines at N >= 200: random, constant-forward, action-dense babble. Output: the ruler, the baselines and an action-dense labelled dataset.
- R0.5 probes on that harness: (i) body bake-off, P(true XZ goal reached in 3 s) by bearing for the v7 RLS servo, the COUCH servo, constant-forward, random and NitroGen zero-shot; (ii) stick and pose decodability from frozen DINOv3 + frame difference against a small trainable conv stem on an avatar-centred crop; (iii) kNN purity of candidate place codes against true 500-unit XZ cells; (iv) whether an open-loop tape alone passes the castle gate.
- R1 frontier diagnosis: v7 in a git worktree with a telemetry sidecar, 5 runs of 15 min, each painting-room failure classified from film as pointing, approach, jump program or judge. Measure the VLM's jobs on telemetry-labelled lobby frames.
- R2 first learning-in-weights row: distil the best measured body into a small student with one imitation objective on exact executed actions (transition-balanced, per-factor masked), evaluated under rule 4.
- Fork, decided by R0-R2 data and not before: (A) prior-heavy: the slow mind drives measured skills past the frontier while the game waits, successes are distilled, then RL against that baseline; (B) emulator regime: small end-to-end conv policy, pixel-cell novelty, ordered event rewards, return to the frontier, 1e7-step budgets. The summit climb (no pixel event for roughly 600-900 ticks) and the boss are the research risk under either branch.
- Parked, not deleted: RSSM imagination, assessor, manager `Q_H`, topomap planner, ledger. Retained state in section 5 is untouched.

**Owner decisions (2026-09-18).** (a) Faster-than-real-time multi-instance training: yes. (b) The game waits for the VLM during training: yes. (c) NitroGen as a prior: yes (whether SM64 footage is in its data is still unverified). (d) Returning to the frontier by replaying recorded action tapes: NO, because online multiplayer has no such luxury; no mechanism may depend on it. (e) WARP-build boss diagnostics and (f) TELEMv2: undecided, so neither is used; TELEMv1 already carries death and holds-boss flags. (g) Second game: Montezuma's Revenge (installed `ale_py`), or another extreme sparse-reward environment that is cheap to add; every mechanism must run unchanged on both games. (h) The goal stays a true agent; intermediate rows are evidence, not the deliverable. The owner also asked for speed and full use of the two 4090s and 24 cores: build with parallel agents, keep both GPUs busy.

## 12. Results table (measured on this machine; code at af29488 unless noted)

All numbers were taken while other builders loaded the box, so throughput is a lower bound. Raw outputs are under ignored `runs/r0/`. One decision is one 10 Hz tick (3 game frames, frame read back). Telemetry scored every row and entered no model.

| Row | What | Result | N | Reproduce |
|---|---|---|---|---|
| R0-1 | SM64 lock-step fleet, one process, 320x240, bare | 417 / 840 / 912 / 934 dec/s at n = 1 / 4 / 8 / 12 | 300 steps | `scripts/r0.py throughput --part grid` |
| R0-2 | same, three 8-instance shards | 1584 bare, 1528 with JPEG logging | 600 steps | `r0.py throughput --part shard` |
| R0-3 | same with CUDA-graphed DINOv3-B/16 on the render GPU | 562 at n = 12; 1356 when the 2080 Ti renders only (owner approval needed before relying on it) | 300-600 steps | as above |
| R0-4 | free-running single-instance processes | about 1960-1990 per 4090 adapter, about 3000 across three adapters | 1500 steps | `r0.py free` |
| R0-5 | SM64 baselines from power-on, 30-100 random prefix ticks then 1200 ticks | castle entry 0/240 random, 0/240 constant-forward, 0/240 babble (pooled babble 0/504, Wilson 95% upper bound 0.76%); 0 deaths | 984 episodes | `r0.py baselines`, `r0.py report` |
| R0-6 | action-dense SM64 dataset | 264 episodes, 333,900 ticks, 5.2 GB, 344 distinct 500-unit XZ cells, stick centre 4%, A 15.6% | - | `runs/r0/sm64-fleet/babble/` |
| R0-7 | Montezuma adapter (`couch/adapter/ale.py`, 10 Hz, sticky 0.25, 18 actions) | 5,000-7,200 dec/s at n = 24-48 | 500 steps | `python -m couch.adapter.ale bench 1 8 16 24 48` |
| R0-8 | Montezuma random policy | 0/2400 episodes with any reward (upper bound 0.16%), start room only | 2400 episodes | `python -m couch.adapter.ale random 2400 0` |
| R0-9 | NitroGen zero-shot on SM64 (`couch/prior/nitrogen.py`, 494M, 1.7 GB) | castle entry 0/25 sighted; max displacement 4.8-7.6k units against 0.85k random and 2.4k babble, but 5.0k when fed only the frozen spawn frame, so the movement is a run-forward bias and not steering; A pressed on 0.26-0.45 of ticks; 420-690 ms per 18-step chunk under contention | 5 episodes x 600 ticks per cell | `runs/r0/c/smoke.py` |
| R1-1 | v7 from power-on, Gemma 4 26B teacher (worktree `C:/Users/Asav/couch_v7_wt`) | castle entry 0/5 in 12,952 decisions; 3 of 5 runs ended in the moat; 62-82% of decisions motionless. The recorded "castle in 30-60 s" did not reproduce (one GPU instead of two, native binary rebuilt after v7, shared server) | 5 runs | `runs/r0/d/` |
| R1-2 | v7 jump-into-painting program from under the painting | course entry 3/3 (deterministic, effectively one trajectory) | 3 | `runs/r0/d/jump_test.py` |
| R1-3 | v7 placed in the Bob-omb room (owner diagnostic start, not an agent mechanism) | 0 entries. With the painting in view the teacher boxed it 17 times in a row and Mario stood 51 units from it for 24 decisions, but the walk-to-program trigger (feet within 60 px of the box's bottom-centre) never fired. With the painting out of view the teacher's box was null in 77-98% of answers and the rest were hallucinated (pillar edge, star door). The teacher also hallucinated the star-select menu (49 A presses) | 4 runs, 8 classified opportunities | `runs/r0/d/` |
| R1-4 | one llama-server, Gemma 4 26B | 0.56-0.65 queries/s solo, 1.5-2.0 s per query; does not keep up with two clients | - | `runs/r0/d/llama_server*.log` |
| R2-1 | process-sharded SM64 fleet (`couch/adapter/fleet.py` `ShardedFleet`, same duck type as `AleVec`), 5-minute soak | 773 dec/s at n = 32, 8 shards, 320x240, uniform-random tri-state buttons; 24 power cycles, no stall, hang, port collision or leaked process. One adapter saturates at about 700-900 dec/s natively; a "tap" button value costs a second render per tick | 233,600 decisions | `runs/r2/w1/bench.py --n 32 --shards 8 --steps 7300 --episode 2400` |
| R2-2 | PPO + RND pixel explorer (`couch/agent/explore.py`, `scripts/explore.py`), Montezuma, extrinsic reward identically zero | 4,050 dec/s learner-inclusive under contention, 4,800-5,100 quiet; env-bound (58%), then copy-bound (18%). 3.77M decisions: start room only, 0/16,575 episodes scored, which the reference also shows this early (first key typically 5-20M decisions) | 230 updates | `runs/r2/w2/mz9/log.jsonl` |
| R2-3 | optimiser check only (`--debug-extrinsic`, refused for montezuma and sm64): Breakout with ALE score sign as reward | mean episode score 1.45 -> 4.43 in 2.1M decisions with the RND configuration; extrinsic-only variants stall near 2.6. A synthetic contextual bandit through the same `train()` went 0.17 -> 0.63 reward per step against a blind ceiling of 0.167 | - | `runs/r2/w2/bo9`, `runs/r2/w2/bandit` |
| R2-4 | same explorer on SM64, 48 games, 8 shards, adapters 1 and 2, binary buttons (88c3da7) | 960-1,160 dec/s learner-inclusive; initial entropy 8.06 of 8.07 | 27 updates | `runs/r2/sm64_smoke2/log.jsonl` |
| R2-5 | `sm64_explore_a` after 2 h (pure RND exploration, zero extrinsic reward) | 3.98M decisions at about 590 dec/s (CPU shared with the Montezuma run); entropy 8.07 -> 4.96; 412 distinct 500-unit XZ cells (babble reached 344); castle entry 0 of 1,776 episodes; 0 deaths | 1,776 episodes | `runs/r2/sm64_explore_a/log.jsonl` |
| R2-6 | `mz_explore_a` after 2 h | 20.6M decisions at about 2,980 dec/s; entropy 2.89 -> 0.84; start room only; no key since the random initialisation. A telemetry-only rollout of the 20.5M checkpoint covers x 24-145 and y 148-252 in room 1: it descends, crosses the bottom floor past the skull and reaches the bottom-left, but has not climbed to the key | 69,742 episodes; eval 16 x 1500 | `runs/r2/mz_eval.py` |
| R3a | offline PAIRWISE screenshot ranking by progress toward the brief, both orders, first-token logprobs, 830 telemetry-ordered pairs (`scripts/r3_rank.py`, `runs/r3/report.txt`) | Gemma 4 26B: unusable (confident half at or below chance on interior-vs-grounds and near-door tiers). Qwen3.8-27B: 0.95-0.97 on the confident half for near-door-vs-far and interior-vs-grounds ONLY with both orders queried (it answers "A" 93% of the time), moat-water frames excluded (it prefers them 69% of the time) and equal lives; it ranks the Bob-omb painting room below the lobby (0.37). Montezuma: key-vs-no-key 1.00 by reading the score, but at equal score both models prefer the start room (0.18-0.21). About 0.5 queries/s. Rejected as a reward-model label source: the errors are systematic | 520 SM64 + 310 Montezuma pairs | `scripts/r3_rank.py report runs/r3/rank_*` |
| R2-7 | `mz_explore_a`, stopped cleanly at 23.66M decisions to give SM64 the CPU (checkpoint kept, resumable) | first regular key pickups at about 23M decisions (reference range 5-20M); at 23.6M: 53% of the rollout's episodes score, best episode 400 (key and a door), rooms {0, 1}. Pure exploration, zero reward. The learner is validated on the second game | 75,728 episodes | `runs/r2/mz_explore_a/log.jsonl` |
| R2-8 | `sm64_explore_a`, stopped at 4.82M decisions and superseded (checkpoint kept, not resumed: run B has a different action set). Telemetry-only rollout of the 4.76M checkpoint | novelty was farmed through the camera: C_UP (first-person look, Mario stands still) held on 54% of ticks, C_RIGHT 36%, C_LEFT 24%, A 62%; z never below 0; closest approach to the castle door 3,885-7,491 units against 7,626 at spawn; castle entry 0 of about 2,100 episodes | 8 x 1200 ticks | `runs/r2/sm64_eval.py runs/r2/sm64_explore_a/ckpt.pt 1200` |
| R2-9 | `sm64_explore_b` (no camera buttons), stopped at 2.15M decisions as the no-prior baseline (checkpoint kept) | 479 cells at 2.15M decisions (run A: 353 at 2.0M); castle entry 0 of 1,008 episodes. Rollout of the 1.69M checkpoint: closest approach to the door 3,810-6,994 units, z never below 0, A on 62% and B on 65% of ticks: local acrobatics, no travel | 8 x 1200 ticks | `runs/r2/sm64_eval.py runs/r2/sm64_explore_b/ckpt.pt 1200 A,B,Z` |
| R2-10 | `sm64_explore_c` (run B plus NitroGen-led prefixes) at 2.25M decisions | first castle interior (level 6) at 0.4M decisions; entries stay at about 0.4% of episodes and do not rise; 661 cells. Prior-free rollout of the 2.15M checkpoint: closest approach to the door 2,983-6,211 units, 2% of ticks north of z = 0, castle entry 0/8. The learner has not learned to travel | 1,056 episodes; eval 8 x 1200 | `runs/r2/sm64_eval.py runs/r2/sm64_explore_c/ckpt.pt 1200 A,B,Z` |
| R3b | PER-FRAME VLM progress scoring, Qwen3.8-27B, same 830 pairs, scores compared per frame (`runs/r3b/report.txt`) | Name-then-rank fails: 0.55 overall; far frames named "near the front entrance"; underwater frames draw hallucinated course names that the text scorer rates high; the same name gets 15 and 35 in different chunks; the painting room is named in 29% of its frames. P("Yes") to a plain per-frame question (V3) is a weak coarse signal: water-vs-anything 0.94-0.99, interior-vs-grounds 0.88-0.90, near-door-vs-far 0.82, distance gap 0.66-0.83, mean score by region water .35, far .56, mid .62, near .69, lobby .77; painting room vs lobby 0.52 (none); no lives penalty. Montezuma: equal-score new room 0.62-0.71, key-vs-no-key 0.61-0.65 (fails). Fails the pre-set bar; only the outdoor gradient is carried forward | 863 + 312 frames | `scripts/r3_rank.py table GAME ...` |
| T2-1 | TELEMv2 (evaluation only), builder ce0e70d: `binaries/v2/sm64.us.strict.exe`, sha256 `14602bee...c36175`, 64-byte record = the 24 TELEMv1 bytes unchanged + camera xyz, focus xyz, forwardVel, action id, faceAngle yaw, camera yaw (the stick-mapping frame), health | v1 fields equal on 191/191 ticks and frames bit-identical to the v1 binary on two adapters; forwardVel caps at 32.35; heading from x/z against face yaw: median error 0.022 degrees; all v2 fields are zero when Mario is not live. Select with `exe=` / `--exe binaries/v2/sm64.us.strict.exe`; `STRICT_EXE` still defaults to v1 | 2 x 191 ticks | `runs/telemv2/check.py ADAPTER SEED` |
| R3c | `couch/agent/phi.py`: Qwen3.8-27B per-frame P(yes) distilled into frozen DINOv3-B/16 + MLP (`runs/r3c/phi.pt`, `scripts/r3c_phi.py`); 5,192 frames chosen without telemetry (2,640 babble, 2,552 NitroGen play), labelled at 1.01 frames/s | held-out Pearson 0.81, Spearman 0.79. Telemetry-ordered pairs: 0.767 overall and 0.962 on the confident half (the VLM itself: 0.794 and 0.892); water-vs-anything 0.976, distance-gap tiers 0.74-0.88, painting room vs lobby 0.33. Mean Phi by door distance on the grounds: 10k .47, 8k .50, 6k .59, 4k .63, 3k .71, 2k .78, then .71 and .67 on 11 frames; moat .21-.31 at every distance. Only 18 of 5,192 training frames are within 2,000 units of the door or inside. 48 frames in about 60 ms | 520 pairs; 777 held-out frames | `scripts/r3c_phi.py pairs`, `regions` |
| R2-11 | `sm64_explore_c` final, stopped at 8.45M decisions (checkpoint kept; comparison arm for run D) | castle entries 0.38% of 3,624 episodes, flat since 0.4M decisions; 698 cells; entropy 5.30 -> 2.62 | 3,624 episodes | `runs/r2/sm64_explore_c/log.jsonl` |
| R2-12 | prior-free rollout of run C's FINAL checkpoint (8.45M decisions): the comparison arm for run D | closest approach to the door 4,234-5,488 units; z never below 0; mean y 636 (it climbs the hills by spawn); B almost never pressed; castle entry 0/8 | 8 x 1200 ticks | `runs/r2/sm64_eval.py runs/r2/sm64_explore_c/ckpt.pt 1200 A,B,Z` |
| R2-13 | run D at 2.15M decisions (about 630 dec/s; progress reward about 0.05 per episode per rollout; mean Phi 0.47 -> 0.54; stream scales 0.04 against 0.013 before per-stream scaling) | prior-free, Phi-free rollout: closest approach 2,985-7,520 units, 0.9% of ticks north of z = 0, castle entry 0/8. No better than R2-9 or R2-10 at equal experience. Too early to judge: the same learner needed 23M decisions for Montezuma's key | 8 x 1200 ticks | `runs/r2/sm64_eval.py runs/r2/sm64_explore_d/ckpt.pt 1200 A,B,Z` |

What the rows say: the data shortfall is closed (1e7 SM64 decisions is about 2-5 hours, Montezuma about 30 minutes). Undirected play never enters the castle, so exploration needs direction. An online VLM pointer at about 0.6 queries/s with 64-98% null boxes cannot direct it in the loop. NitroGen is an action-dense babble source, not a navigator.

**Fork taken (2026-09-19), from rows R0-5, R0-9 and R1-1 to R1-4.** The backbone is branch B of section 11: a small end-to-end pixel policy trained at 1e7-step scale, the same code on both games, with no VLM in the control loop. Priors are added later as separately measured accelerators (offline VLM scoring of discovered scenes, NitroGen as an exploration source). Path A is not pursued: the teacher answered 0.6 queries/s with 64-98% null boxes.

**The explorer's departures from CleanRL `ppo_rnd_envpool` / Burda et al. 2018.** Constant learning rate 1e-4 (the paper's; CleanRL anneals). The RND predictor trains on the same next-frames that produced the reward. The intrinsic-return filter runs over time per environment. Frame-stack history is zeroed after an episode boundary. Both critics are one `Linear(448, 2)`. ALE runs at frameskip 6 (10 Hz) with sticky actions 0.25 and all 18 actions. Extrinsic reward is identically zero: no privileged reward exists, and pixel-event rewards are a later rung. SM64 observations are 96x128 RGB, 4-frame stack; actions are the 25-cell stick plus binary A, B, Z and the four C buttons (a press is a one-tick hold, since a tri-state tap forces a second render per tick); START is never pressed; episodes are 2400-tick power cycles after a 30-100 tick random prefix. `dones()` is the player-visible episode boundary and is not telemetry.

**Done semantics differ between the adapters.** `AleVec` returns the terminal frame on a done step; `ShardedFleet` returns the first frame of the new episode and drops the episode's last action. The trainer zeroes history after a done either way.

**Long runs started 2026-09-19 (code 88c3da7).** `runs/r2/sm64_explore_a` (48 games, learner on PCI 2, rendering on adapters 1 and 2) and `runs/r2/mz_explore_a` (128 games, PCI 1), 600 minutes each. Stop with a `STOP` file in the run directory; resume with the same command plus `--resume`. Health reference for Montezuma pure exploration: first key typically between 5M and 20M decisions.

**Camera sink (R2-8) and the change for run B (2026-09-19, code at the commit after a39c62f).** With camera controls in the action set, RND novelty is earned by looking around instead of going anywhere. Run `runs/r2/sm64_explore_b` removes the controls the adapter already declares as camera controls (`ControlHints.camera_controls`) from the explorer's action set: stick plus binary A, B, Z (`--buttons A,B,Z`), everything else as run A, learner on PCI 1, rendering on adapters 1 and 2, the whole CPU. This is an adapter-level action subset, not a reward or a route. It does not transfer to first-person games, where the camera is the heading; a camera-invariant novelty signal is the general fix and is not built.

**Prior-led prefix and run C (2026-09-19, code a535e75).** R2-9 shows that RND alone has no gradient toward a door thousands of units away: the grounds look alike everywhere at 96x128. R0-9 showed that NitroGen, though blind to goals, travels (closest approaches of 488-828 units to the door). `train(prior=...)` therefore lets a prior policy drive each episode for a random number of ticks, uniform in `--prior-ticks` (0 to 600), before the learner takes over where the prior left Mario. Prior-led steps are excluded from the policy, entropy and value losses by a mask (`own` in the log is the learner-led fraction); the RND predictor and observation normaliser still see them. The prior is re-planned every 12 ticks for all led environments in one batch, one model step per tick, 8 flow steps. It is a live policy acting through the controller: no tape, no savestate, no telemetry. `runs/r2/sm64_explore_c` is run B plus `--prior nitrogen`. In a 3-minute, 8-game smoke test it reached 360 cells in 38k decisions. The test of the idea is whether the learner's own castle-entry rate and door distance improve over R2-9 in a prior-free rollout of its checkpoints.

**Shaping potential (R3c, in progress 2026-09-19).** R2-10 says view novelty has no gradient toward the castle even from varied starts; R3b says Qwen's per-frame P(yes) has one outdoors and nowhere else. `train(potential=...)` adds potential-based shaping from pixels only: `rext = gamma_ext * Phi(s') - Phi(s)`, zero across episode boundaries, with `Phi = potential_scale * sigmoid(model)` and scale 5. `couch/agent/phi.py` (being built) is a frozen DINOv3-B/16 plus a small MLP regressing the VLM's logit on about 5,000 frames chosen without telemetry. The VLM is absent at run time and the policy never consumes Phi, so nothing of the teacher is needed at evaluation. Run D will be run C plus `--potential`. Known limit before it starts: Phi carries no signal past the lobby.

**Owner decisions (2026-09-19).** (f) Evaluation-only camera telemetry: yes. TELEMv2 is being built into `binaries/v2/` with its own manifest so the live binary is never touched; it adds camera pose, facing, forward speed, health and action id after the unchanged TELEMv1 fields, and stays scorer-only. The 2080 Ti may be used for RENDERING ONLY (never learning or inference): `--adapters 0,1,2`. Run C was stopped cleanly at 3.75M decisions and resumed with all three adapters. `extern/sm64-port` is backed up as a git bundle at `C:/Users/Asav/sm64-port-backup-20260919.bundle` before the rebuild.

**Review of the explorer's new paths (2026-09-19, read-only, synthetic CPU checks).** No blocker in what run C runs: rollout indices, the handoff tick and the `own` mask are aligned, and perturbing prior-led samples changes the parameter gradient by exactly 0. Three major findings in the then-unlaunched shaping path, all fixed in bc126d2 before any run used it: (1) pure potential shaping under forced 2400-tick truncation gives an action-independent advantage spike at every power cycle and no asymptotic preference; (2) the shaped stream would exceed the intrinsic stream by one to two orders of magnitude under joint normalisation; (3) the potential on fade or black frames penalises entering a door. The shaping stream is now an EPISODIC NEW-BEST reward: `rext = max(ema, best) - best`, where `ema` is a 0.7/0.3 smoothed `potential_scale * Phi(frame)`, `best` is the episode's running maximum, both reset at episode boundaries (either adapter's done semantics), frames with mean brightness below 10 keep the previous value, and when an extrinsic stream exists each stream's advantage is divided by its own learner-weighted standard deviation before the 2:1 mix. This is no longer potential-based shaping; it is a once-per-episode progress reward in the sense of rule 3 of section 11, paid by a model distilled from the VLM, and it is farmable only up to the episode's maximum of Phi. The checkpoint now stores the run configuration and a resume with a different one is refused. Open minor items, not fixed: the non-episodic intrinsic carry across the power cycle into prior-led steps; `ShardedFleet`'s first observation of an episode still stacks three old frames. One reviewer hypothesis is queued as its own run: the RND predictor trains on prior-led frames, so novelty along the prior's routes may be spent before the learner can earn it (`mask = mask * w` is the one-line variant).

**Run D (2026-09-19, code 91e4f82): `runs/r2/sm64_explore_d`.** Run C plus `--potential`: learner, NitroGen and Phi on PCI 2, rendering on adapters 0, 1 and 2, NitroGen re-planned every 18 ticks, Phi evaluated every third tick. An 8-game smoke test showed the episode's running best already at 0.78 while Phi averaged 0.55, because the best was being set during the prior-led prefix and so the prior's travel consumed the reward; the running best now restarts at the handoff (prior-led steps set `best = ema`), and the smoothing is 0.85/0.15. Stream scales in the smoke test: `adv_ext_sd` 0.002-0.013 against `adv_int_sd` 0.011-0.016 before per-stream scaling. Known limits before launch: Phi is extrapolating inside 2,000 units of the door and has no signal past the lobby; the planned remedy is to relabel frames the shaped learner itself reaches and retrain Phi. The test is unchanged: prior-free, Phi-free rollouts of the learner's checkpoints against R2-10 and run C's final checkpoint.

**State at the end of the 2026-09-19 session.** Running: `runs/r2/sm64_explore_d` only (600 minutes from about 10:40 local; stop with its `STOP` file; resume needs the identical flags, which the checkpoint enforces). Stopped cleanly with checkpoints kept: `mz_explore_a` (23.66M), `sm64_explore_a` (4.82M, camera sink), `sm64_explore_b` (2.15M, no-prior baseline), `sm64_explore_c` (8.45M, NitroGen-prefix arm). Worktrees left in place: `C:/Users/Asav/couch_v7_wt` (v7 diagnosis), `C:/Users/Asav/couch_telemv2_wt` and `C:/Users/Asav/sm64_port_telemv2_wt` (TELEMv2 build; merged, removable). Decision rule for run D: judge it by prior-free rollouts every 2-4M decisions; a working signal shows first as mean Phi rising in the log, then as closest-approach distances falling below about 2,000 units, then as castle entries. If mean Phi rises but approach stalls near 2,000-3,000 units, relabel frames the learner reaches and retrain Phi (R3c's known gap). If mean Phi does not rise by about 10M decisions, the reward's signal-to-noise is the problem (turning to face the castle moves Phi about as much as 1,000 units of travel) and the next candidates are, one per run: the reviewer's variant that stops the RND predictor training on prior-led frames; a view-independent place novelty such as episodic reachability; a faster learner (more games per update is render-bound, so a higher learning rate or an off-policy learner).

## 13. Deletion of the COUCH implementation (2026-09-19, owner's instruction)

Tag `couch-final` (e5bab4c) holds the tree before deletion. Removed from main: `couch/{assessor,learn,manager,memory,runtime,student,teacher,verifier}`, everything in `couch/perception` except `encoder.py`, every test except `couch/tests/test_adapter_sm64.py`, `scripts/m4b.py`, `scripts/m5.py`, `couch/configs/{default,motor_learning}.yaml`: 14.8k lines of code and 17.9k lines of tests that no run since 2026-09-15 used. `couch/configs.load(game)` now reads the game's yaml only. About 3.1k lines of Python remain. After the deletion the adapter test passes (13) and a 4-game `ShardedFleet` steps the real game. Consequences: sections 2, 4 and 7-10 of this file describe deleted code and are history; the retained COUCH checkpoints in section 5 stay on disk untouched but load only with the code at the tag; `docs/COUCH_agent_architecture.md` is kept as a historical document and no script hashes it any more.

Run D was stopped at the owner's instruction at 2.98M decisions (checkpoint kept): castle entries 0.29% of 1,344 episodes, mean Phi 0.56, no travel in the prior-free rollout (R2-13). Nothing is running. The direction is under re-evaluation with the owner: the owner's position is that undirected exploration was never the approach he asked for, and the results table agrees that it does not travel in SM64.

## 14. The research question, and the coach channel (2026-09-19)

**The question (owner-confirmed).** A fast student plays in real time from pixels and a controller, and everything it can do ends in its weights; it needs 3D scene understanding, memory of what happened and of its plan, and learned physics. A slow coach (an open VLM with reasoning) never plays: it reviews recorded 10-30 s clips offline and must supply dense learning signals. The open problem is what the coach should produce from a clip and how that becomes a learning signal on the student's low-level controls fast enough to matter. The owner rejected both earlier directions of this session: undirected novelty exploration (it ignores priors) and a VLM inside the play loop (it cannot work in a boss fight or in online play). Sections 11-12 remain valid as measurements; the fork taken in section 12 is withdrawn.

**Working hypothesis (three independent answers agreed: Fable, GPT-6 Astra, GPT-5.6 Sol; none tested).** The coach describes observable effects with times and abstains when unsure, without being told the intended goal; the student's own logged actions then identify which controls produce those effects (an action- and effect-conditioned contrastive critic, not imitation). Language cannot carry the controls themselves: permuting the controller leaves every sentence unchanged. For a skill never performed, the coach supplies preconditions and the expected visible effect, and the student runs directed controller experiments there. A mistake explanation is a hypothesis with a scope and exceptions, applied only after replay corroborates it; a failure does not prove the preceding action was wrong. "Never repeats a mistake after one explanation" is not attainable as a guarantee.

**R4a, the coach channel measured (`scripts/r4_coach.py`, `runs/r4/report.txt`, examples with contact sheets in `runs/r4/examples/`).** Qwen3.8-27B, reasoning on (budget 2048, always exhausted), 150 stratified 20 s clips of babble and NitroGen play recorded with the TELEMv2 binary, frames at 2 fps with the time burned in and repeated as text before each frame, scored against Mario's true action states (evaluation only; regex scoring audited by hand, 22/30 before fixes). Pre-registered guess: coarse events about 75%, fine motor below 50%; kill line: coarse recall below 60% or median timing error above 3 s.

| What | Result |
|---|---|
| timing of matched events | median absolute error 0.0 s, IQR -0.23 to +0.47 s |
| visible state changes (water entry 0.96, water exit 0.95, door or level transition 6/6, dialog 0.80, idle over 3 s 0.80) | recall 0.89 [0.81, 0.94] within 2 s; shuffled-coach control 0.07 |
| all coarse events | 0.60 [0.52, 0.67], on the kill line, because HUD-only and absence-of-motion events are not seen: health drain 0.12, stuck 0.12 |
| per-second movement mode | 0.73 against 0.27 shuffled; swim 0.88 recall / 0.95 precision, walk 0.81 / 0.68, jump 0.79 / 0.44 |
| fine motor acts at 2 fps | jump 0.86, dive 0.63, crouch 0.50, punch 0.03, ground pound 0.04 |
| controller trace in the prompt | no effect except crouch (0.35 -> 0.50): the coach does not turn "B pressed" into "punched" |
| 1 fps instead of 2 fps | clearly worse (per-second 0.61) |
| hallucinations | invented water entries while fully submerged (water-entry precision 0.62); harmless sprites called enemies in 5% of clips; direction of travel relative to the castle at chance |
| mistake attribution, discrete visible mistakes (fell in the water) | named correctly 18/20, timed within 3 s before the event 12/20 |
| prescription field as prompted | generic ("go to the castle door") in 97% of clips; not in the description's vocabulary |
| throughput | 150 clips per hour per 4090, i.e. 50 minutes of play coached per GPU-hour |

A llama.cpp presentation bug was found: consecutive images are fused pairwise for Qwen-VL unless text separates them. Reading: the description channel is real for movement mode and scene-level effects with sub-second timing; it is blind to sub-half-second button acts at 2 fps, to the HUD unless told what it is, and to "nothing is happening"; the prescription prompt must be restructured.

**R4b, prior art.** No published system does this loop (no demonstrations, a VLM that writes timed description and prescription from clips, a low-level controller trained from it). Pieces with precedent: hindsight description as instruction labels (HIGhER, Sumers 2023, STEVE-1, LfH July 2026: 5x sample efficiency on pretrained VLAs), but every strong result inherits its verb grounding from human data; SIMA 2's offline VLM task-setter and scorer, on a human-pretrained policy, with low-level control its stated weakness; RECAP's advantage token as the proven cheap route from a judgement into weights; language feedback as an imitation filter (small gains). Negatives: VLM-annotated Trackmania (Aug 2026) shifted behaviour only weakly; TempGlitch 2026 puts VLMs at chance on "stuck in place", which R4a reproduces. Description alone selects among behaviours the student already produces; it does not create new ones. The cold-start experiment nobody has published: N coach-described segments of the student's own play -> effect-conditioned control -> success on command, including held-out combinations; reference scale from human-play work is 2-10k labelled windows.

## 15. Brief for the next session (written 2026-09-19 at the owner's request)

**The only job.** Build the bridge between a language model and a controller: extract the maximum control-relevant information from an LLM/VLM for the student, by a mechanism that is new if it has to be. Section 14 states the question and what is measured. The owner's judgement of the 2026-09-18/19 session: good measurement, no compelling path yet, 44% of a weekly Fable budget spent. Everything below exists to keep the next session on the core problem.

**The owner's lead, to be taken seriously.** Text is a narrow view of what the model computes. Look inside: token log-probabilities, hidden states, attention maps, embeddings, possibly a separate embedding model. Known so far: a per-frame P("yes") read from logits was the only judging signal that survived (R3b), and generated text about single frames was much worse than the same model's probabilities. Candidate channels, none tested, listed so they are evaluated and not forgotten: (1) the likelihood of a described effect given a clip prefix, log p(sentence | frames up to t), as a dense, timed, abstaining score for any effect the coach or the student can name; (2) the VLM's hidden state at a probe position as a semantic state embedding that the student is trained to predict from its own pixels, so that the student's latent space is born aligned with language and a sentence embedding is directly a goal in it; (3) attention or gradient saliency for the noun in a description as free object grounding; (4) the text channel of R4a with a restructured prescription (preconditions plus expected visible effect, per segment); (5) an advantage or quality token (RECAP) fed by any of the above. Whatever is chosen must turn into gradients on low-level controls through the student's own logged actions: language cannot carry the controls (section 14).

**The yardstick.** One number: how much a student's control improves per coach-GPU-hour on commanded or prescribed effects, scored by telemetry, against the SAME pipeline with coach outputs shuffled across clips, and against the unconditioned student. A channel that does not beat its shuffled control carries no information, however good it sounds. Report it per channel.

**Assets that make experiments cheap (do not rebuild any of it).** 792 recorded 20 s clips with frames, the student's actions and TELEMv2 answer keys (`runs/r4/clips`, `runs/r4/key.jsonl`), 150 of them coached (`runs/r4/coach_V*.jsonl`); `scripts/r4_coach.py` (clip presentation, llama-server recipe, scoring, the image-fusion workaround); Qwen3.8-27B and Gemma 4 GGUFs, DINOv3, NitroGen, CoTracker3, SAM2.1, Depth-Anything on disk; the fleet and TELEMv2 binary for fresh telemetry-scored rollouts in minutes (`couch/adapter/fleet.py`, `binaries/v2`); Montezuma through the same interface. Hidden states and logits need a framework that exposes them (transformers with a quantised Qwen-VL or a smaller sibling); llama-server gives log-probabilities only.

**Rules for the session.**
1. No new infrastructure, adapters, harnesses, refactors or documents unless a named experiment on the core question cannot run without it. No long runs. No VLM in the play loop. No undirected exploration.
2. Every experiment is written down before it runs: hypothesis, the channel tested, expected result, odds, time limit (hours, not days), kill criterion, and its shuffled control.
3. Collaboration with GPT-6 Astra through the `codex` skill is part of the method, not an afterthought: blind proposals from both models before either sees the other's, one cross-critique round, then agreement on the one or two smallest decisive experiments; Astra reviews every analysis for leakage and wrong controls before a result is believed; mechanical implementation can be delegated to Codex in a worktree to save Claude tokens. Disagreements are settled by an experiment, not by argument.
4. Budget: state the token plan at the start; default to solo thinking plus Astra consults; at most three Claude subagents alive at once, cheaper models for mechanical work; stop and summarise at 25% of the weekly Fable meter.
5. The session ends with rows in section 12's table for each channel tested and a plain statement of which channel, if any, carries information into control.

**Housekeeping.** The three worktrees (`couch_v7_wt`, `couch_telemv2_wt`, `sm64_port_telemv2_wt`) were removed on 2026-09-19 at the owner's request; the v7 diagnostic edits survive as `runs/r0/d/v7_worktree_diag.diff`, and the merged branch `telemv2` still exists. Keep `C:/Users/Asav/sm64-port-backup-20260919.bundle`. Nothing is running.
