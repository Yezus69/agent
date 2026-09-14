# COUCH: an agent that learns unfamiliar 3D games from pixels at 10 Hz, with a slow VLM cortex

Implementation specification. Target: two RTX 4090s, 10 Hz play, one codebase, per-game adapter only (frames in, pad out, text brief). No privileged state, no savestates inside the agent, no human gameplay data. Everything learned lives in one student network plus one small assessor network; the VLM is scaffolding whose judgments are distilled into those networks and whose absence is a tested condition, not an assumption.

This document is written for coding agents. Every module has inputs, outputs, shapes, parameters, training signal and owner process; every trainable parameter belongs to exactly one optimizer group and is reached by at least one named loss (Appendix D). Numbers are defaults; Appendix A is the single source of truth for them. Nothing in this document is a measured result: the milestones in Section 13 are the measurements.

---

## 0. Commitments, and why this will work

**What the system is.** A fast student (~160M trainable params; 100 ms tick, ~20 ms used) plays at 10 Hz from frozen DINOv3 features. Its core is a DreamerV3-style recurrent world model (discrete stochastic latent + GRU) trained in feature space (predict next DINOv3 patch features, never pixels), with a goal-conditioned actor-critic trained on real replay (V-trace) and, once a measured gate passes, on short imagined rollouts. Around it sit working-memory structures the network reads and is trained to internalize: a directed topological map (where it has been and which way passages go), an immutable event ledger (what verifiably happened), and the teacher's narrative (interpretation). Above the tick loop a manager chooses goals once per second from candidates (teacher proposal, the student's own proposal, unexplored places, places where progress happened) using a high-level critic trained on real goal attempts and root outcomes. A slow teacher (Gemma 4 26B-A4B-it, 4-bit, sharing the actor's GPU) watches clips and emits goal contracts with typed completion evidence, screen-space targets, control macros, HUD readings, and pairwise progress judgments. Every teacher output is a training target for a student or assessor head (grounder, contract fields, target place, next-goal intent, progress, completion, HUD reading, localization), so the student progressively reproduces the teacher's functions, and the teacher's duty cycle falls as agreement rises.

**Why it will work, decomposed.**

| Piece | Precedent | What we take from it |
|---|---|---|
| Frozen self-supervised ViT as the only vision | DINOv3 (2025); DINO-WM (ICML 2025); V-JEPA 2-AC (2025); SIMA (2024) | dense patch features good enough for dynamics, grounding and planning without any vision learning |
| World model that predicts features, not pixels | DINO-WM, V-JEPA 2-AC, TD-MPC2 | no pixel decoder; targets are frozen so latents cannot collapse |
| Discrete stochastic latent + GRU + KL balancing + free bits + symlog two-hot heads + return normalization | DreamerV3 | one set of hyperparameters across domains |
| High replay ratio with plasticity monitoring | BBF, SR-SPR, Sokar et al. 2023, Dohare et al. 2024 | learn from ~10^5 frames; detect plasticity loss instead of assuming it away |
| Gated transformer memory for RL | GTrXL | stable transformer memory via GRU-gated residuals |
| VLM pairwise preferences -> reward model -> RL | Motif (2023), ELLM, VLM-RM | dense progress signal from a slow oracle, distilled into a small net |
| Potential-based shaping with a fixed potential and terminal convention | Ng, Harada, Russell 1999 | shaping that cannot change the optimal policy within a goal |
| Options / semi-MDP credit assignment over goal attempts | Sutton, Precup, Singh 1999 | a late star propagates to the goal choices that led to it |
| Topological memory + graph search; directed transitions | SPTM (2018), SoRB (2019) | "where have I been / which way does it go" with no odometry, any camera |
| Hindsight relabeling for goal-conditioned control (with its known critic bias) | HER; USHER (2023) | every trajectory trains "go to place X"; hindsight goals never train the high-level critic |
| Self-imitation of verified successes; anchor checks before publishing | SIL (2018); DER (2020) | cheap, measurable anti-forgetting |
| Recurrent-depth (looped) transformer with input injection | Huginn (2025) | a planner whose compute depth is a runtime knob |
| Constrained JSON decoding, prefix caching, native boxes, low per-image token budgets | Gemma 4 + vLLM/llama.cpp | parseable teacher outputs at 2-4 s per query |
| Visual servoing from measured action effects in image space | classical image-based visual servoing; system identification | the teacher's box becomes actionable in seconds, with no geometry and no game knowledge |

The couplings that are new, and therefore the risk: (a) a DreamerV3 latent over frozen DINOv3 features instead of pixels; (b) teacher judgments as a versioned, sample-time reward and as goal relabeling; (c) a student grounder standing in for the teacher's boxes; (d) an option-level critic fed by verified events; (e) a student completion model standing in for the teacher's verification. Each is tested by an early gate (Section 13) with a defined fallback (Section 14).

**Non-negotiable design rules.**
1. No per-game code beyond the adapter (capture, pad, brief). No hand-written routes, rewards, detectors or predicate vocabularies per game.
2. The student and the teacher see pixels and the pad, nothing else.
3. The world model's dynamics are goal-free: `h_t` depends on `(h_{t-1}, z_{t-1}, a_{t-1})` only.
4. Two return scales. The root return contains only verified root events from the brief. The local return contains only verified completion of the active goal, potential-based shaping under one frozen assessor version per training epoch, a fixed death cost, and the root events themselves. **No per-tick bonuses of any kind exist anywhere.** Exploration is a matter of which goal is chosen, never of reward, and every place goal must start at least 2 directed hops from its target.
5. Shaping is never masked or clipped. A goal boundary is a segment boundary: terminal on verified completion, death and game reset (terminal potential 0), truncation otherwise (bootstrap under the same goal). Real and imagined segments use the same termination rule.
6. Every completion is typed evidence: code checks necessary conditions, a verifier (teacher, or a validated student completion model) confirms, and the ledger is immutable.
7. Every input the actor, the manager and the verifier consume in teacher mode has a student-side producer in teacher-off mode, and training mixes the two so the deployment distribution is covered (Section 11.2 lists them).
8. Every trainable parameter belongs to one optimizer group and is reached by a named loss (Appendix D). A module whose gradient path is only through a stop-gradient is a bug.
9. Every control loop has a timeout and an escape (Section 12). There are no absorbing states in the control logic.
10. The learner never blocks the actor. The actor never waits for the teacher.

---

## 1. Objective

### 1.1 Two returns

Biological agents hold vital variables near setpoints and expand competence; the niche decides what counts as success. RL needs scalars. Two are used, with disjoint jobs:

```
Root return (what the brief asks for):
  r_root_t = sum over root events verified at t                    # e.g. SM64: star counter +1 at tick t, persisting on two forced follow-up reads

Local return (how to achieve the currently active goal g, over its segment):
  r_L_t = 1.0 * [verified completion of g at t]
        + F_t                                                     # shaping
        + 5.0 * r_root_t                                          # the actor must also see the star it just got
        - 0.5 * [life lost at t]                                  # fixed cost; the segment ends as failed

  F_t = gamma_L * Phi_v(s_{t+1}, g) - Phi_v(s_t, g)                 # potential-based; Phi_v(terminal) = 0 on verified completion and on death;
                                                                  # on truncation both endpoints are evaluated normally and the critic bootstraps under g
```

`Phi_v` (Section 8) is exact for place goals (a function of directed hop distance on the map) and learned for text goals (an assessor on frozen features, trained on teacher pairwise/ordinal labels, mixed with a decaying screen-space bootstrap potential). Within a segment `F` telescopes to a boundary term, so it cannot change the optimal policy for the goal; between assessor versions the critic re-adapts, as with any learned reward model.

What is deliberately absent: novelty bonuses, learning-progress bonuses, HUD-delta rewards, curiosity. Coins matter in SM64 only through goals ("collect 8 coins" completes by a typed counter check) and through the teacher's knowledge that coins buy health and the 100-coin star. The manager (Section 11) decides between a teacher proposal, the student's own proposal, an unexplored place and a return to a productive place; its judgment is trained on root outcomes, and exploration enters its score as a bounded, decaying prior, not as reward.

### 1.2 Memory as reinterpreted evidence

From Levin's "My current understanding of deep and difficult terms" (Dec 2025): a Self "compresses and coarse-grains" into memories that let future selves "preserve salience via improvisation, not detail," and "interprets and reinterprets memory engrams as it does any input, not being tied to how the sender (including its own past self) meant it." Agents are perceptual control loops with setpoints; a cognitive light cone is the spatiotemporal size of goals a system can pursue; consciousness includes "propagating a story to your subsystems to keep them aligned."

| Idea | Mechanism | Section |
|---|---|---|
| Memory as a message reinterpreted by the present self | Evidence (ledger events, frozen features) is immutable; interpretation (potentials, goal relabels, narrative, node names) is recomputed at replay-sample time by the current heads and labels | 6.2, 8, 9.2 |
| Salience over fidelity | Map nodes keep a 256-d descriptor and a thumbnail; the ledger keeps typed events, not frames; the narrative is rewritten every 10 min | 6 |
| Setpoints at every scale | Per-subsystem control loops: node birth rate, teacher duty cycle vs. agreement, learner overfit ratio, plasticity metrics, imagination horizon vs. model error, teacher admission vs. measured service time | 6.1, 7.6, 9.5, 10.3 |
| Cognitive light cone grows | Tick-level control (seconds) -> goal segments (minutes, local critic) -> goal sequences (tens of minutes, high-level critic) -> narrative plan (hours, teacher) | 9.4, 9.6, 11 |
| Propagating a story to subsystems | The goal contract and narrative are the story; heads are trained to be consistent with it | 7 |
| Being its own observer | The intent head predicts the teacher's next contract from the student's own state and ledger; the manager scores it against the teacher's proposal; agreement retires the teacher | 5.6, 7.6, 11 |

---

## 2. System layout

### 2.1 Processes and GPUs

| Process | Device | Runs | Cadence |
|---|---|---|---|
| `adapter` | CPU; the game renders on GPU1 | capture with timestamps, virtual pad with apply/release acks, `reset()` | game-native fps; frame grab 10 Hz |
| `actor` | GPU0 | DINOv3-B/16 -> PCA -> student forward -> pad; map manager; tracker; grounder; assessor (inference); verifier; manager (1 Hz); replay writer; state rebuild on publish | 10 Hz hard |
| `teacher` | GPU0 | Gemma 4 26B-A4B-it Q4_0 via llama-server or vLLM; prompt builder; JSON guards; narrative; label writer; EmbeddingGemma-300m | LIVE 0.03-0.33 Hz, admission-controlled; reserved STRATEGY windows; idle time -> RETRO |
| `learner` | GPU1 | replay sampler, all losses, eight optimizer groups, critic EMAs, frozen assessor version, plasticity monitors, anchor checks, weight publisher | <= 3 updates/s (rate-limited) |
| `replay` | CPU/NVMe | memory-mapped stores, label tables, ledger, attempt table, map snapshots | append 10 Hz |

GPU0 memory: Gemma Q4_0 14.4 GB + vision tower ~0.7 GB + KV cache (16k ctx, fp8) ~1.5 GB + DINOv3-B 0.2 GB + student/assessor bf16 0.35 GB + actor activations/graphs/state-rebuild buffers < 1.2 GB = ~18.5 GB. Serve the teacher with an explicit cap (`--gpu-memory-utilization 0.75`; `-c 16384`). GPU1: game render (< 0.5 GB emulator; 2-6 GB PC game) + fp32 master + AdamW + copies (~2.8 GB) + activations (< 10 GB); the 20-update rollback snapshot lives in pinned host RAM. RAM >= 64 GB, NVMe >= 2 TB.

Actor and teacher share GPU0 because GPU time-slicing between processes is fair-share at ~1 ms granularity and the actor needs ~7 ms of GPU per 100 ms tick; the learner's 10-50 ms kernels and a game render context would be worse neighbors. This is a hypothesis measured at M0 with real 12-image prefill running. The fallbacks (lower image budgets; a third GPU for the actor) are listed in Section 14 as deviations from the stated two-GPU constraint, to be reported as such.

### 2.2 Timescales

```
10 Hz    actor tick: frame -> features -> student -> pad; localize; tracker; verifier checks; replay append
1 Hz     manager: candidate goals -> score -> keep/switch; attempt boundaries recorded
1 Hz max HUD change -> teacher micro-query (forced follow-ups for root/lives elements at +2 s, +6 s)
0.03-0.33 Hz teacher LIVE (interval by agreement and admission control); RETRO in idle time; STRATEGY in a reserved 30 s window every 10 min (+ the root-schema bootstrap at t~30 s)
<=3/s    learner update (first full update at ~194 s; the IDM stream from 75 s)
1/5 s    learner -> actor publish (bf16 blob; actor rebuilds its recurrent state under the new weights, then swaps weights+state atomically); actor -> learner map snapshot
1/2000 upd assessor version refresh; anchor check every 20 updates (full-parameter rollback snapshot in host RAM)
1/600 s  checkpoint
```

### 2.3 Data flow

```
 frame x_t, ack(a_{t-1}) --> DINOv3-B/16 (frozen) -> PCA-128 patches F_t [P,128], CLS c_t [192], desc_t [256]
        |                                  |                          |
        |                       +----------v----------+     +---------v-----------+
        |                       | directed topomap    |     | tracker (templates  |
        |                       | localize -> node_t  |     |  from teacher boxes |
        |                       | Dijkstra (directed) |     |  or the grounder)   |
        |                       +----------+----------+     +---------+-----------+
        |                                  |                          |
 goal contract g_t (teacher | self | frontier | return | recover) from the MANAGER (1 Hz, Q_H-scored, full-contract encoded)
        |                                  |                          |
        v                                  v                          v
   STUDENT: compressor -> q(z|h,E) -> GRU (hz) ; MEM ring on sg(hz) -> s' ; PLAN looped planner on sg(u) -> p
            ACTOR pi(sg(hz), s', p, gctx, flags) ; CRITIC V1,V2 ; WM heads: decoder, R_L, D_goal, C_phys, loc, IDM
            SEM: grounder, target-node, intent_next, contract heads, HUDCNN+HUD head ; MGR: ledger-token encoder, A_H, Q_H, P_succ
   ASSESSOR (frozen 0.8 s features): Psi (progress) and Kappa (completion: before/after/contract -> yes/no/unknown)
   VERIFIER (code): typed necessary conditions + confirmation (VERIFY or validated Kappa) -> ledger events -> r_L, r_root
   SERVO (code): effect table of each control's measured effect on the tracked target -> approach action while the actor is untrained
        |
        v  a_t -> pad (ack) ; replay append (features, exposure, behavior log-probs, goal instance, node, planner inputs seen)

 learner: main windows + labeled-clip stream + HUD-frame stream + skill stream + attempt batch (boundary latents rebuilt by burn-in)
          -> world-model losses -> frozen Phi_v rewards, HER relabel (actor/critic only) -> V-trace -> imagination (gated)
          -> actor/critic -> Q_H/P_succ -> semantic heads -> assessor -> anchor check -> publish
 teacher: LIVE (contract with typed success), RETRO (within/pairwise/ordinal, asked in both orders), HUD-SCHEMA, HUD-CHANGE/HUD-READ, CONTROLS,
          VERIFY (before/after), STRATEGY (root schema at bootstrap; narrative, plan every 10 min)
```

---

## 3. Adapter contract (with causal exposure)

```python
class ActionSpec:
    factors: list[tuple[str, str, int]]
    # default gamepad: [("stick_l","grid",25), ("stick_r","grid",25), ("btn","tap_hold",16), ("trig","tri",2)]
    # "grid": 5x5 stick positions incl. center; "tap_hold": per button {release, tap, hold}; "tri": per trigger {0, 0.5, 1}
    # Isaac Lab: [("joints","box",D)] with lo/hi -> tanh-Gaussian head; teacher macros are not used for box factors

class Frame: frame_id: int; capture_ns: int; rgb: np.ndarray  # [H,W,3] uint8, native res
class Ack: command_id: int; apply_ns: int; release_ns: int | None

class ControlHints:                      # optional, the mechanical form of the brief's control hints; a person on a couch is told which button pauses and which stick looks
    pause_controls: list[str] = []       # controls whose press opens a menu/pause; the actor never samples them (masked at sampling and in the learner; behavior log-prob 0 on that value)
    confirm_control: str | None = None   # the probe taps it after holding a pause control; the nocontrol reflex uses it until CONTROLS names one
    camera_controls: list[str] = []      # seed set of camera controls (e.g. C buttons, or stick_r); CONTROLS and the effect table extend it (4.7, 6.1)

class GameAdapter(Protocol):
    brief: str
    action_spec: ActionSpec               # may declare a subset of factors (an N64 pad has no right stick or triggers)
    control_hints: ControlHints
    native_fps: int
    realtime: bool                       # False => lockstep (3 game frames per tick at 30 fps): exposure is exact
    def get_frame(self) -> Frame         # latest, non-blocking
    def set_pad(self, pad, tap_frames: int = 2) -> int   # returns command_id; held until next call
    def acks(self) -> list[Ack]
    def reset(self) -> None              # hard restart; only the harness restart rule (12.3) calls it
```

Exposure record per tick: the command(s) whose `[apply_ns, release_ns)` overlap `[capture_ns(t-1), capture_ns(t))` with overlap fractions; `a_exposure_t` = the command covering >= 60% of the interval, else `ambiguous_t = 1` (excluded from inverse-dynamics and open-loop losses; still trains the recurrent model with the nominal action). Lockstep mode: `ambiguous` always 0. Mouse-look games map relative deltas to the right stick at a fixed sensitivity inside the adapter (one impulse per tick).

The `brief` and `control_hints` are the only game-specific human input; the brief is passed verbatim to the teacher and never to the student. The adapter maps grid cells to device values as the device needs (dead zones, walk/run magnitudes). Any raw telemetry the game process happens to emit is privileged state: the agent never unpacks it; owner-side milestone scorers may.

---

## 4. Perception (frozen)

### 4.1 Encoder

`facebook/dinov3-vitb16-pretrain-lvd1689m` (86M, patch 16, 768-d, 4 registers, RoPE). Frozen, bf16, `torch.compile` + CUDA graph. Frame: long side 320 px, both sides multiples of 16 (16:9 -> 320x176, P=220; 4:3 -> 320x240, P=300). Output: last-layer patch tokens `X_t [P,768]`, CLS `cls_t [768]`.

### 4.2 PCA (fixed per run)

Fitted once at t = 60 s on native-fps captures from t = 0-60 s (>= 1.8k frames at 30 fps; the encoder runs batched on GPU0 during calibration), then frozen and saved: patches 768->128 whitened (variance floor 1% of the top component) -> `F_t [P,128]` fp16; CLS 768->192 unwhitened -> `c_t [192]`; `desc_t = L2norm(concat(c_t, PCA64_unwhitened(mean_p X_t))) [256]`. Frames before t = 60 s are flagged `pre_pca` and excluded from training. The learner reads stored features only (JPEGs exist for the teacher).

### 4.3 HUD crops and HUD values

HUD-SCHEMA (7.2) returns <= 8 elements with boxes (`[y1,x1,y2,x2]` on a 1000-grid), types `counter | bar | timer(=counter) | text | icon` (`icon` = a static screen overlay such as a camera-mode indicator; never a target), polarity, a `progress` flag, at most one `lives` tag, and vital bars (polarity `+`). The adapter crops each from the full-resolution frame, letterboxes to 64x64. `HUDCNN` (4 x [conv3x3 s2, GroupNorm(8), SiLU], 32-64-128-128, mean-pool -> 128) runs in the actor every tick; `hud_feat [8,128]` fp16 + `hud_mask` are stored per step. Raw crops are stored only on HUD-labeled frames (<= 1/s); `HUDCNN` and the HUD head train only on that stream.

**Change detection:** during the first 300 ticks after HUD-SCHEMA each crop's glyph mask is the set of pixels that stayed near their reference while the scene moved; a crop "changes" when pixels inside that mask change for 2 consecutive ticks; after each confirmed read the reference is re-taken so fast counters (coins, timers) re-arm immediately. **HUD value source** (`hud_source`): while the teacher is on, values come **only from comparative reads** (HUD-READ: the full frame at the schema budget, 2 s before the change and after it; both the before- and the after-value are recorded as same-source readings, so the first delta of an epoch is not lost; the after-value is written only if the model says the number changed; the crop query at 70 tokens only detects change and never supplies a value, since small glyphs misread at that budget). At HUD-SCHEMA time one HUD-READ per counter seeds the values. LIVE `hud_reads` and the schema's `current value` are hints for the teacher's own context and never write `hud_labels`; when the teacher is off, or no label has arrived for an element in 30 s, values are the HUD head's readings, accepted only when confident (bin entropy < 2 nats) and stable for 2 consecutive reads. **Debounce:** any read (label or head) that reverts to the previous value within 2 s is discarded as flicker. **Counter epochs:** a counter that drops to 0 or by >= 50% starts a new epoch; deltas are never taken across epochs. Deltas are only computed between two readings of the same source.

### 4.4 Target tracker

A target box refers to the frame sent with the query, 2-4 s earlier. The actor keeps a ring of the last 100 ticks of `F` on GPU and initializes each template from the stored `F` of the sent frame (`tpl` = mean of `F` over box patches; from the grounder: mean over the 3x3 region around its argmax patch) **and the initial location from the box center**, then replays the tracker through the buffered ticks. Position, confidence and extent always describe the same local hypothesis:
- `sim_p = cos(F_t[p], tpl)` for all patches; `W` = the 7x7 patch window around the previous location.
- **confidence** `conf_t = max_{p in W} sim_p` (local, never the image-wide maximum); **location** = the `softmax(20 sim)`-weighted centroid over `W`; **area** = the size of the 4-connected component of `{p: sim_p > 0.6}` that contains the local argmax, divided by `P` (the extent of the tracked object, not a count of look-alike patches elsewhere).
- `lost = 1` after 20 consecutive ticks with `conf_t < 0.5`; `last_dir` = the frame edge nearest the last confident location (4-way) if that location was within 2 patches of an edge, else none. `changed = 1` if confidence dropped while the last confident location was interior and no reacquisition candidate exists (global `max sim_p < 0.6`, the reacquisition floor) for 20 ticks.
- **Reacquisition** is an explicit operation while `lost`: `g = argmax_p sim_p` over the whole image; accepted only if `sim_g >= 0.6` and the best patch outside the 5x5 neighbourhood of `g` is below `sim_g - 0.1` (a unique match); on acceptance the location jumps to `g`, `lost` clears and `reacquired = 1` is logged. Ambiguous global matches never move the tracker.
Per slot j (3 targets, 3 hazards): `tgt_feat[j]` (128, fp16) and `tfeats[j] = [cx, cy, area, lost, last_dir(4)]`; empty slots zero with `tgt_mask`. A teacher box overlapping any HUD or `icon` element by >= 50% is rejected (re-queried once with "not a screen overlay").

### 4.5 Controllability

The IDM (5.6) reads frozen features, so it learns from its first update (t = 75 s, its own stream) regardless of the compressor's state. `ctrl_t = EMA_0.9( p_IDM(a_{t-1}^{f*} | frozen inputs) )`, evaluated one tick late and only on ticks where `a_{t-1}` was non-neutral on factor `f*` (the sub-factor with the highest held-out accuracy measured on its non-neutral ticks, re-selected every 10 min). **Arming:** only after held-out accuracy on `f*` exceeds 2x chance over >= 200 held-out non-neutral ticks, re-checked every minute; it disarms when that drops below 1.5x chance. Before arming, menus/cutscenes are handled by the teacher's `menu` contracts and the `confirm_control` hint.

`nocontrol` requires two conditions for 30 evaluated ticks: `ctrl_t < 0.15` **and** the feature change is not action-correlated: over the last 60 ticks, `r = mean ||F_t - F_{t-1}||` on non-neutral ticks divided by the same mean on neutral ticks `< 1.2` (swimming, driving or any regime the IDM has not yet learned still moves the picture when the stick is pressed; a cutscene or a frozen menu does not). While `ctrl_t < 0.15` and no macro or servo hold is active, the actor inserts an all-neutral tick every 10 ticks so the ratio has both samples (stored `scripted=1, scripted_source=injected`, behavior log-prob 0). "Neutral" and "non-neutral" refer to `a_exposure_{t-1}` over all factors; `||F_t - F_{t-1}||` is attributed to that exposure. `nocontrol` clears at `ctrl_t > 0.3` or `r > 1.5`. While `nocontrol`: the confirm control is tapped every 2 s, actor/critic loss terms are masked (rewards are attached to the preceding decision, 8.4), world-model losses still apply, goal TTLs are frozen.

### 4.6 Death detection (`life_lost`)

`life_lost_t = 1` when any of: (a) the `lives` element decrements (debounced reads, either source); (b) a vital bar reads 0 and the raw `ctrl_t` falls below 0.15 within 5 s; (c) a teleport-class relocalization (6.1 rule 4) preceded by `nocontrol` >= 3 s, with no `menu` contract active and no verified `place_transition` completion within +-5 s. (a)/(b) are final. (c) is provisional: written with `provisional=1`; the attempt is closed as `death` only if the flag survives 10 s without a `place_transition` completion; the next LIVE/RETRO `damage == death` label confirms or clears it (training-time correction). `t` is the first tick of the triggering condition.

### 4.7 Effect table and approach servo (the control bootstrap)

The teacher's box is made actionable by measurement, not by the teacher's steering advice (a VLM's "forward 2 s" does not depend on where the box is) and not by waiting for RL. The servo contains no game knowledge: it measures what each control does to the tracked target in image space and picks the control predicted to raise the target potential; it depends on the tracker's local hypothesis being honest (4.4), which is why the tracker's confidence, extent and reacquisition are specified as they are.

**Measured quantity.** `y_t = [log(area_t + 1e-3), cx_t, cy_t]` of target slot 1. A sample for control `c` is `Delta y = y_t - y_{t-1}` on a tick where the target was tracked and not lost at both `t-1` and `t`, `c` was the executed stick cell (or button tap) on `a_exposure_{t-1}` with every other factor neutral, and the tick was not ambiguous.

**Two tables, both in y-space.** A **per-target** table: EMA mean (decay 0.99) and count of `Delta y` per control, reset when the target template changes. A **persistent per-control** table: EMA (decay 0.99) across targets, never reset, holding `E[Delta y]`. The persistent table is a prior, not a control law: the estimate used for a control with per-target count `n` is `(n E_target + 5 E_persist) / (n + 5)`. **Camera class** (used by 6.1 and by lost-handling): a control whose persistent `|E[Delta cx]| > 0.05` per tick and `|E[Delta log area]| < 0.02` per tick over >= 20 samples; this classifies a control's *image* effect and extends `control_hints.camera_controls`; it does not establish body motion. For box factors (Isaac Lab) the cells are 8 fixed random unit directions at magnitude 0.5.

**Trust gate.** Per control, a fast EMA (decay 0.9) and a slow EMA (decay 0.99) of the residual `|Delta y_observed - E[Delta y]|`. When the fast EMA exceeds 2x the slow one for 10 samples, the control is **distrusted**: its per-target entry and its fast EMA are reset, and it is excluded from the argmax (E = 0, no UCB bonus) until its fast residual falls below 1.5x the slow one again (the exclusion is what "never trusted while wrong" means; the persistent prior is not consulted for a distrusted control).

**Servo policy** (runs when a target is tracked and the active goal's type is `navigate`, `interact` or `collect`):
```
y_hat(c) = y_t + 5 E[Delta y](c)                                  # 5-tick hold, in y-space; a control with no estimate uses E = 0
gain(c)  = Phi_target(clip(exp(y_hat_0) - 1e-3, 0, 1), clip(y_hat_1, 0, 1), clip(y_hat_2, 0, 1)) - Phi_target(area_t, cx_t, cy_t)
score(c) = gain(c) + 0.2 std_gains / sqrt(n_target(c) + 1)            # n_target = the per-target count; UCB scaled to the EMA std of realized hold gains (init 0.01)
hold the argmax cell for 5 ticks, then re-evaluate; a macro's button taps are composed on top of the servo's stick
target lost: if a camera control is known (hint, CONTROLS or measured), apply the one whose E[Delta cx] brings content from last_dir into view, up to 20 s, then hand off;
             if none is known, or last_dir is none, hand off immediately; after a hand-off the servo stays off until the target is reacquired (4.4) or re-boxed by the LIVE `lost` trigger, which then restarts it
```
`eps_servo` is drawn once per 5-tick hold: 1.0 for the first tracked instance, decaying linearly to 0.2 over 60 min, and 0.0 once the actor's own `Phi_target` progress rate over its last 10 tracked instances is >= 0.8x the servo's; it returns to 1.0 for the rest of an instance whenever the actor makes no `Phi_target` progress for 20 s **while the target is tracked** (the lost rule takes precedence: a lost target never hands control back to the servo), and the servo hands off for the rest of an instance whenever *it* makes no progress for 20 s (whichever controller is active when progress stalls yields to the other once per instance).

**Authority logging.** Every tick stores an **override mask** over factors: the servo overrides the stick factor(s) it set, a macro overrides the factors it set, an injected neutral tick overrides all. `scripted = any(mask)`, `scripted_source in {probe, macro, servo, injected, mixed}`. Behavior log-prob per factor: 0 on overridden factors, the actor's post-unimix `log pi_f` on the others (the executed hybrid action's probability under the behavior process, conditioned on the logged mask). Filtered BC (9.4) trains the actor on the overridden factors of scripted ticks only; V-trace uses the per-factor log-probs as stored. Box factors: overridden factors are excluded from V-trace and used by BC only.

**Scaffolding rule.** Image-space improvement is a control proposal, not evidence of physical progress: whether the behavior achieved anything is decided only by completion evidence (8.3), and whether the actor has learned it is decided only with the servo off (13.2). The servo, like the teacher, enters weights only through the same losses as any other experience.

---

## 5. The student network

Notation: `d=512`; `P` patches; `N_q=16`; `z` = 64 categoricals x 32 classes (2048-d straight-through); `h` = 3072-d GRU state; `hz = [h;z]` (5120); `s'` = 512-d memory read; `u = [sg(hz); s']` (5632); `p` = 512-d plan token; `gctx` = 256-d goal context; `flags` = 32-d. RMSNorm pre-norm; SiLU MLPs; SwiGLU transformer MLPs (hidden 3d). Zero-init on each block's output projection; GRU orthogonal; two-hot logits layers N(0, 0.01). bf16 autocast, fp32 master, GRU state/gates fp32. `sg()` = stop-gradient.

**Optimizer groups** (Section 9.5; ownership table in Appendix D): `WM` (compressor, RSSM, aux trunk, decoder, `R_L`, `D_goal`, `C_phys`, loc, IDM), `MEM` (KV ring), `PLAN` (looped planner), `ACTOR` (actor trunk/heads, goal encoder), `CRITIC` (V1, V2), `SEM` (grounder, target-node head, intent_next, contract heads, HUDCNN + HUD head), `MGR` (ledger-token encoder, `A_H`, `Q_H1`, `Q_H2`, `P_succ`/duration), `ASSESSOR` (`Psi`, `Kappa`; separate module). No parameter belongs to two groups; a group may receive gradient from more than one loss.

### 5.1 Input tokens

```
tok_patch = Linear(128->512)(F_t) + RowEmb[r] + ColEmb[c]                      # [P,512]
tok_cls   = Linear(192->512)(c_t) + TypeEmb[cls]                                # [1,512]
tok_hud   = Linear(128->512)(hud_feat_k) + TypeEmb[hud] + ElemEmb[k]            # [8,512], key-masked by hud_mask
tok_tgt   = Linear(136->512)([tgt_feat_j; tfeats_j(8)]) + TypeEmb[target|hazard] + SlotEmb[j]   # [6,512], key-masked; hazard slots and target slots 2-3 dropped with p=0.5 per instance in teacher mode
tokens_in = concat(all)                                                        # [P+15, 512], fixed size per game
```

### 5.2 Compressor (Perceiver-style)

```
Q0 = learned queries [16,512]
for l in 1..2: Q += CrossAttn(RMSNorm(Q), RMSNorm(tokens_in)); Q += SelfAttn(RMSNorm(Q)); Q += SwiGLU(RMSNorm(Q))
E_t = Q [16,512];  E_pool = AttnPool(E_t) -> Linear(512->1024), SiLU, RMSNorm -> 1024
```
~10M params; ~0.7 GFLOPs/frame.

### 5.3 RSSM core (DreamerV3 form, feature-space grounded)

```
posterior q(z_t|h_t,E_t): MLP([h_t;E_pool_t] -> 1024 -> 2048) -> [64,32], unimix 1%
prior     p(z_t|h_t):     MLP(h_t -> 1024 -> 2048), unimix 1%
z_t = onehot(sample(q)) + probs - sg(probs)
a_emb = Linear(concat_f Emb_f[a_t^f] -> 128)         # 32-d per sub-factor (20 x 32); box factors Linear(dim->32)
gru_in = RMSNorm(Linear([z_t; a_emb] -> 3072)); h_{t+1} = LNGRU(h_t, gru_in)
```
Dynamics never see the goal. Ambiguous-exposure ticks are masked from IDM/open-loop losses only.

### 5.4 Long-range memory: KV ring with GTrXL gating (MEM group)

```
s_t = Linear(sg(hz_t) -> 512)
k_t, v_t = W_k s_t, W_v s_t ; push (k_t, v_t, t) into a ring of L=128 steps (12.8 s)
m_t = MHA(q = W_q s_t, K = ring keys, V = ring values, 8 heads, RoPE on relative time)
s'_t = GRUGate(s_t, RMSNorm(m_t))      # gate bias +2 (starts near identity)
u_t = [sg(hz_t); s'_t]                  # 5632
```
~4.5M params. **Gradient path:** the ring's inputs are stop-gradient copies of `hz`, so the world model never receives RL gradient; the ring's own parameters are trained by the actor and critic losses through `s'_t` (they consume `u_t`, not `sg(u_t)`). Rebuilt in burn-in; frozen in imagination.

### 5.5 Looped planner over the map neighborhood (PLAN group)

Node tokens `n_i = Linear(262->512)([desc_i; log1p(visits_i); hop_cur_i/10; hop_goal_i/10 or -1; death_i; achieved_i; log1p(age_i)/10]) + TypeEmb[node]` for K<=32 nodes (24 within 3 directed hops of the current node, 8 within 2 reverse hops of the goal node); specials `n_cur`, `n_goal` (`Linear_desc(desc_goal)` for place goals, `Linear_text(sg(gctx))` for text goals), `n_u = Linear(5632->512)(sg(u_t))`. Attention bias `A_ij = 0` if a directed traversable edge i->j exists else `-1e4`, on 4 of 8 heads (asymmetric). 2 layers per loop, weights shared, input injection each loop, `N_loop` = 4 at inference, `U{1..6}` at training. Outputs: `p_t = X^{(N)}[0]`; next-node logits over the K nodes; distance-to-goal (symlog). ~10M. Trained by `L_plan` (Dijkstra targets) and by the actor loss through `p_t` (both reach PLAN only; `n_u` sees `sg(u)`).

The planner's inputs at time t are stored (32 node ids, their 6 small features, the 32x32 adjacency bits) so the learner reconstructs what the actor saw. For HER-relabeled windows the inputs are rebuilt from the newest snapshot restricted to nodes with `created_t <= t` and edges with `first_t <= t`, with the relabeled goal; `visits`, `achieved` and `death` features are zeroed with a validity bit (no future information enters an input).

### 5.6 Goal encoder (ACTOR group) and heads

**Goal context** encodes the whole contract, not only its text, so two proposals that differ only in their bound target are distinguishable before commitment:
```
gctx = Linear(-> 256)([ e_g (256);  family one-hot (3: text/place/recover);  type one-hot (8);  success.type one-hot (6);
                        success elem one-hot (8 + none = 9);  symlog(k) (1) + valid;  target feature at grounding time tgt_feat (128) + [cx, cy, area] (3) + valid;
                        desc(target_node) (256) + valid;  precondition: desc(at_node) (256) + valid, counter elem one-hot (8) + symlog(min) + valid;
                        source one-hot (5: teacher/self/frontier/return/recover) ])            # 945 -> 256, SiLU, RMSNorm
```
`e_g` for text goals is the EmbeddingGemma projection; for place goals `L2norm(M_fixed desc_view0(goal_node))` with a fixed random orthogonal `M_fixed`; for `recover` the fixed embedding of "dismiss the menu or wait for the cutscene". The goal encoder is trained by the actor loss; every other consumer uses `sg(gctx)`.

Shared aux trunk `A(hz) = RMSNorm(SiLU(Linear(5120->1024))) -> RMSNorm(SiLU(Linear(1024->1024)))` (WM). **Ledger tokens** (MGR): the 8 most recent ledger events (completion, crossing, root_event, life_lost; 6.2), each `Linear(-> 256)([e_g of the event's schema or a fixed type embedding (256); event type one-hot (6); desc(node) (256); age/1800 (clip 2); outcome bit])`, attention-pooled by a learned query -> `lt (256)`; consumers outside MGR use `sg(lt)`.

| Head | Group | Input | Output | Loss |
|---|---|---|---|---|
| feature decoder | WM | `A(hz)` -> 16 tokens; queries RowEmb+ColEmb [P,512]; 2 cross-attn blocks; `Linear(512->128)`; `Linear(1024->192)` CLS | `F_hat [P,128]`, `c_hat [192]` | MSE vs whitened PCA features |
| local reward `R_L` | WM | `[A(hz); sg(gctx)]` | 255-bin two-hot symlog | CE vs sample-time `r_L` **excluding** the completion indicator (i.e. `F + 5 r_root - 0.5 death`, with the terminal potential convention at real completions, deaths and resets) |
| goal completion `D_goal` | WM | `[A(hz); sg(gctx)]` | Bernoulli | BCE vs `[verified completion of g at t]` |
| physical continuation `C_phys` | WM | `A(hz)` | Bernoulli | BCE vs `1 - [life_lost or reset at t]` |
| localization | WM | `A(hz)` | 256-d unit | `1 - cos` vs `desc(node_t)` |
| IDM | WM | frozen: `[mean_p F_t (128); mean_p(F_{t+1} - F_t) (128); 4x4 avg-pooled grid of (F_{t+1} - F_t) (16 x 128)]` (2304) -> 1024 -> logits | per-factor logits | CE vs `a_t` (unambiguous ticks); own high-rate stream during the cold start (9.1) |
| HUD head | SEM | `hud_feat_k` -> 128->256->out | counters: two-hot symlog; bars: sigmoid | CE/BCE on the HUD-labeled frame stream |
| grounder `G` | SEM | patch keys `Linear(128->256)(F_t)+pos`; query `Linear([e_g; type]->256)`; 2 cross-attn blocks; logits = `key_p . query'` | patch logits [P], `visible` | CE over teacher-box patches (soft) + BCE(visible); tracker-propagated positives for 3 s after each label |
| target-node | SEM | `[e_g; sg(A(hz)); sg(lt)]` | 256-d unit | `1 - cos` vs `desc(target_node)` on contracts that carried one |
| intent_next | SEM | `[sg(A(hz)); sg(lt); ledger_flags(16)]` | 256-d unit `e_g_hat` | `1 - cos` vs the next teacher contract's `e_g`, on the 30 steps before each teacher switch |
| contract heads | SEM | `[e_g_in; sg(A(hz)); sg(lt)]` where `e_g_in` is the teacher's `e_g` (teacher-forcing, p=0.5) or `sg(e_g_hat)` (student-forcing, p=0.5) | `type` (8), `success.type` (6), `elem` (8 + none), `symlog(k)` | CE / CE / CE / Huber vs the teacher's contract |
| actor `pi` | ACTOR | `[u; p; gctx; flags]` (6432) | sticks 25-way x2; buttons 16 x 3-way; triggers 2 x 3-way; box: tanh-Gaussian | 9.4 |
| critics `V1`, `V2` | CRITIC | `[u; sg(p); sg(gctx); flags]` (two trunks) | 255-bin two-hot symlog each | 9.4 (local return) |
| `A_H`, `Q_H1`, `Q_H2` | MGR | `x_H = [A_H(sg(hz)) (512); desc(node) (256); lt (256); ledger_flags (16); sg(gctx_candidate) (256)]`, `A_H = Linear(5120->512), SiLU, RMSNorm` | 255-bin two-hot symlog each | 9.6 (root return over attempts) |
| `P_succ` + duration | MGR | `x_H` | 6-way {success, timeout, death, superseded, reset, unconfirmed} + log-duration | CE + Huber on real attempts (duration censored unless success) |

**Action head initialization (neutral-biased):** button logits bias `[0, -4, -4]` for {release, tap, hold}; stick logits `+2` on the center cell; triggers `[0, -4, -4]`. Expected pressed buttons per policy tick at init ~0.5. Controls named in `control_hints.pause_controls` (and any control CONTROLS names as `pause`) are masked from sampling: their non-release values get probability 0 and the stored behavior log-prob on that factor is 0; they are pressed only by macros, by the `recover` escalation, and by `reset()`. The learner applies the same mask: `log pi`, the entropy term, imagination sampling, and BC/consolidation skip the masked values (a scripted tick that pressed a masked value contributes no BC term on that factor).

Categorical heads use 1% unimix; stored behavior log-probs are those of the distribution actually sampled from (post-unimix for `pi`; exactly 0 for macro-executed factors). Critic usage: `V = mean(V1,V2)` for advantages; `min(V1_ema, V2_ema)` for bootstraps; `|V1-V2|/max(1,S)` is the uncertainty signal for the teacher scheduler.

`flags` (32-d, exact): goal type one-hot (8) | target-slot-1 `tfeats` (8) | has_place_goal (1) | family one-hot (3) | self_generated (1) | age/ttl (1) | attempts/3 (1) | tracked_count/3 (1) | hazard_count/3 (1) | nocontrol (1) | lag (1) | target_source teacher/grounder (1) | zero padding (4). (No flag tells the actor that a scripted controller is active: it would be 1 on every imitated tick and 0 at deployment.)

`ledger_flags` (16-d; counts symlog-compressed, times clipped): completions (non-place) in the last 10 min | root events total | root events in the last 30 min | deaths in the last 10 min | map size/1000 | births/min | attempts in the last 10 min | success rate of the last 10 attempts | teacher_on | self_mode | time since last root event/1800 (clip 2) | time since last completion/600 (clip 2) | directed hops to the nearest root-event node/10 (or 2) | current node visits | shelved count | nocontrol.

### 5.7 Sizes and latency

| Module | Params | Actor cost/tick |
|---|---|---|
| DINOv3-B/16 (frozen) | 86M | ~2-3 ms |
| HUDCNN | 0.5M | 0.3 ms |
| compressor + pools | 10M | 0.5 ms |
| posterior, prior, gru_in, LNGRU | 6.3 + 5.2 + 6.7 + 56.6M | 0.4 ms |
| KV ring (MEM) | 4.5M | 0.2 ms |
| planner (PLAN, 4 loops) | 10M | 0.8 ms |
| aux trunk + decoder + WM heads (R_L, D_goal, C_phys, loc) | 6.3 + 10.5 + 3.3M | 0.3 ms |
| IDM (frozen-feature inputs) | 2.5M | 0.1 ms |
| SEM: grounder, target-node, intent_next, contract heads | 1.5 + 0.7 + 0.6 + 0.4M | 0.3 ms |
| goal encoder + actor trunk + heads | 0.3 + 8M | 0.2 ms |
| critics V1, V2 | 15.7M | 0.2 ms |
| MGR: ledger-token encoder + A_H + Q_H1, Q_H2 + P_succ | 0.4 + 2.6 + 3M | (1 Hz) |
| assessor Psi + Kappa (separate module) | 2 + 1.5M | 0.3 ms |
| map localize (GPU matmul over <= 4096 x 8 views, inside the graph) | - | 0.1 ms |
| **total trainable** | **~160M** (bf16 blob ~320 MB) | **~7 ms GPU; 15-25 ms end-to-end** |

---

## 6. Working memory

State, not knowledge: rebuilt from scratch in a fresh session by generic code; the student is trained to internalize it (localization head, planner, intent and contract heads, grounder, assessor, `Q_H`). Section 13.2 defines two teacher-off tests: one with retained working memory, one from a fresh start with weights and calibration artifacts only.

### 6.1 Directed topological map

```
Node: id (monotonic; next_id persisted), views [<=8 x desc 256], thumb (64x36 JPEG), visits (entries), ticks_here, created_t, last_t,
      hud_at_creation, flags{death_here, teleport_in, hazard (teacher-tagged)}, name (narrative, optional), root_events_here
Edge (directed a->b): count, mean_steps, first_t, last_t, traversable, teleport
```
Camera controls = `control_hints.camera_controls` (available from t = 0), extended by CONTROLS and by the effect table's camera class (4.7). A **camera-only tick** is one where only camera controls are active on `a_exposure` (a camera stick counts as a camera control, not as translation). A **translation tick** is one with a non-camera stick cell held. A tick with neither is a no-op for the map. Per tick with `desc_t`:
1. On a **camera-only tick**, compare against `cur`'s views and the views of `cur`'s directed out-neighbours only: localize to a neighbour only if its score is `>= tau_loc` and exceeds `cur`'s by >= 0.10 (momentum, a moving platform, being carried: the command type is a prior, the descriptor decides); otherwise stay at `cur`. If the winner's `max_view cos < tau_loc`, append `desc_t` as a view of it (replace the least-recently-matched view other than view 0 when 8 are stored; view 0 is the node's identity for planner and goal tokens and is never replaced). A camera-only tick never births a node and never adds an edge: this is what turns view clusters into places.
2. On a translation tick: `score_i = max_view cos(desc_t, view) + 0.05 [i in N_out(cur) or i == cur] + 0.10 cos(loc_head_t, desc_i)` (loc term after held-out cosine > 0.7). If `max score >= tau_loc`: localize to `i`; `ticks_here += 1`; if `i != cur`: `visits_i += 1`, add/update the directed edge `cur -> i`; append a view if all stored views are `< tau_merge` and views < 8. Reset `candidate_count` on any localization.
3. Else `candidate_count += 1`; at 5 consecutive translation ticks: birth node `j` with `desc_t`, directed edge `cur -> j`, `new_node = 1`.
4. Teleport edges (`traversable=False`): a `life_lost`, `nocontrol` or `reset` event between leaving `cur` and localizing at `i`, or `i` is an existing node whose undirected graph distance from `cur` (over all edges, teleport edges included) is > 5 reached in < 20 ticks (the directed distance is infinite for every first loop closure and is not used here). A teleport edge is provisional: a later ordinary traversal of the same pair heals it to `traversable=True`, so a repeated one-way drop becomes a normal directed edge on its second occurrence. Exception: a `nocontrol`-mediated transition coinciding with a verified `place_transition` completion (painting entry, level exit) is `traversable=True` with the observed duration.
5. Reverse traversal is planned only if the reverse edge has been observed. Dijkstra runs on the directed graph.

Calibration: `tau_loc = P25{cos(desc_t, desc_{t-10})}` over **translation ticks with no camera control pressed** at t=60-150 s (camera rotations are excluded: they dominate the low tail and would push the threshold to the floor), `tau_merge = P90{same}`; no node is born before calibration completes at t=150 s (the map starts with one root node then); the birth-rate controller keeps births in 1-4 per 600 translation ticks (`+-0.02` per minute, clip [0.5, 0.95]). Cap 4096 nodes: merge the most similar pair (survivor keeps the lower id; `merged_into`), then drop `visits==1` nodes older than 1 h.

Frontier candidates: nodes with `visits <= 2` AND (out-degree `< 2` OR age `< 10 min`), not hazard-tagged, not used as a frontier goal in the last 10 min, at directed hop distance >= 2 from `cur` and reachable; ranked by `(1/(1+visits)) exp(-hops/10)`. Return candidates: nodes with `root_events_here > 0` or a teacher/self (non-place) verified completion in the last hour, at hops >= 2, reachable, not used as a return goal in the last 10 min, ranked by recency. Place goals of any source are committed only with `hops_at_start >= 2` (stored on the instance); `node_reached` never completes an instance whose `hops_at_start < 2`.

Snapshot to the learner every 5 s: `views, view_count, visits, created_t, last_t, flags, root_events_here, directed edge list (a,b,mean_steps,first_t,traversable), merged_into, next_id`. Conventions: `desc_i` for planner/goal tokens = view 0; `desc(node_t)` for `L_loc` = the matched view (`view_idx_t` stored per step). Unknown ids (born after the snapshot, or merged away without a survivor) are masked from `L_loc`, `L_plan` and HER.

### 6.2 Event ledger (immutable evidence)

Append-only typed events with `t`, `frame_ids`, evidence fields and versions:
```
crossing(from_node, via_target_feat, to_node, pre_region)    # emitted ONLY by a verified place_transition completion; pre_region = node ids visited in the 5 min before it
completion(goal_instance_id, schema_id, args, type, evidence, confirmation in {code, teacher, kappa, none}, soft: bool)
root_event(kind, elem, value_before, value_after, confirmation)
life_lost(node, provisional) | reset(node) | nocontrol_start/end
hazard_tag(node, text) | place_name(node, text)               # from narrative_delta
attempt(instance_id, schema_id, args, source, t_start, t_end, outcome in {success, timeout, death, superseded, reset, unconfirmed}, node_start, node_end, ledger_flags_start/end,
        candidates_at_start [<=12 contract encodings], successor_instance_id)      # written by the manager; boundary latents are rebuilt at sample time
```
Historical facts (`crossing`, `completion`) stay true after leaving; current facts (`cur` node, HUD values) are separate. **Undone predicate** (governs re-proposal, 7.5): a completed `place_transition` is undone when `cur` is localized at a node of its crossing's `pre_region` (the agent is demonstrably back on the source side), or a `life_lost`/`reset` occurred since. A completed `node_reached` is undone when `hops(cur, node) >= 3` with a finite directed path (an unknown or infinite reverse distance is not evidence). `state_change` and `counter` completions are never undone (a new instance is always legitimate for counters; for `state_change` only if the teacher's contract names a different target track).

### 6.3 Goal-schema table (statistics and audit text)

Every teacher contract is canonicalized: `schema_id` = the cluster of its `e_g` at cosine > 0.8 (first-seen text is the label; a VLM rephrases the same goal freely, and 0.9 splits one goal into many). Per schema: type, success type, typical `elem`/`k`, attempts, successes, mean duration, mean `R_root` observed during and within 5 min after, last args. Max 512 (LRU). Used for: audit text of self proposals (the nearest schema's text is what the teacher sees), `p_intent`, the skill-library index, and per-schema retention probes. It is **not required** to generate self proposals (5.6 contract heads do that from weights); the fresh-start test (13.2) clears it.

### 6.4 Narrative (teacher's interpretation)

JSON, <= 600 tokens, rewritten by STRATEGY, patched by LIVE `narrative_delta`: `game, controls, hud, root_schema, places[{node, name, notes}], plan[], failed[{schema, reason, shelved_until}], hazards[], beliefs`. The `done` list is derived from the ledger at prompt-build time, never edited by the teacher.

### 6.5 Skill library and anchors

Skill library: segments (30 s ending at a confirmed completion: by code, by the teacher's VERIFY, or by validated `Kappa`; never `teacher_verify` or unconfirmed) indexed by `schema_id`; max 2000, 20 per schema. Anchor set: 4096 `(step, accepted action distribution, V, contract)` records from skill-library segments, stratified by schema (max 64 per schema), plus 512 held-out anchors. Used by consolidation (9.4) and the publish-time anchor check (9.7).

### 6.6 Replay

Per step: `t, jpeg(320 px, q80) ~15 KB, F [P,128] fp16, c [192], desc [256], hud_feat [8,128] + hud_mask, hud_vals [8] + hud_val_mask + hud_source (the values the actor used; the assessor's f_t is rebuilt from these, never from re-run heads), tgt_feat [6,128] + tgt_mask, tfeats [6,8], a, a_exposure, ambiguous, behavior_logprob (20) + logits (104), flags{scripted, scripted_source, override_mask (one bit per sub-factor: n_sub = 20 for the default pad, 15 for SM64), lag, nocontrol, pre_pca}, goal_instance_id, node_id, view_idx, new_node, visits, planner_inputs (~700 B), target_source`. Every 16 steps `(h,z)` fp16. HUD-labeled frames: raw crops `[8,64,64,3]`. Tables: `goals` (instance -> full contract incl. encoder inputs, sent_frame_t, issued_t, ttl, source, justification, hops_at_start, target_source, outcome, t_end), `hud_labels`, `clip_labels` (clip -> t_start, t_end, goal_instance, end_state, within, damage, caption), `pair_labels` (both orders; consistent flag), `verify_labels` (instance, before_t, after_t, answer), `ledger`, `attempts`, map snapshots. ~80-100 KB/step; 10 h = 29-36 GB (+ <= 3.5 GB crops).

---

## 7. The teacher

### 7.1 Model and serving

Primary: `google/gemma-4-26B-A4B-it` (25.2B total, 3.8B active; image budgets 70/140/280/560/1120 tokens; 256K context; native boxes `[y1,x1,y2,x2]` on a 1000-grid; OCR; thinking toggle; Apache 2.0), official QAT `q4_0` GGUF (14.4 GB), served with vLLM if a 4-bit format loads there, else `llama-server` (JSON-schema grammar, mmproj vision). OpenAI-compatible API only. Alternative: `Qwen/Qwen3.8-27B` int4. Goal text embedding: `google/embeddinggemma-300m` -> fixed random orthogonal 768->256 -> L2 = `e_g`.

Measured at M2 per query type: service times `s_LIVE`, `s_RETRO`, `s_HUD`, `s_VERIFY`, `s_STRATEGY` (p50/p90). Planning numbers: LIVE 2-4 s, HUD 0.3-0.5 s, VERIFY ~1.5 s, RETRO ~3 s, STRATEGY (thinking capped at 1024 tokens) ~15-30 s.

### 7.2 Query types

| Query | Trigger | Inputs (image tokens) | Output |
|---|---|---|---|
| CONTROLS | once after the second probe pass (~t=150 s); again if IDM held-out accuracy on `f*` drops below 50% | one query per control: 4 frames spanning the hold and release @140 plus 4 no-input reference frames from the gap between probe passes; then one text-only summary | `{control: effect}`; names the "confirm", "pause" and camera controls |
| HUD-SCHEMA | t~30 s; every 10 min; on `hud_changed` | current frame @560 | elements: name, box, type, polarity, progress flag, `lives` tag, current value |
| HUD-CHANGE | glyph-pixel change in a HUD crop (4.3); <= 1/s | crop @70 | `changed: bool` only (no value) -> schedules a comparative read |
| HUD-READ | after every HUD-CHANGE (coalesced to <= 1 per element per 3 s) and once per counter at HUD-SCHEMA time: a comparative read (frame 2 s before the change and the current frame, both @560: "did the number change, and to what?"); after an increment of a root-schema element or a decrement of `lives`, two more at +2 s and +6 s at the highest queue priority, exempt from the drop rule | 2 frames @560 | before- and after-values -> `hud_labels` (t = the change tick), the after-value only if the model says it changed; follow-ups confirm |
| STRATEGY-ROOT | **bootstrap dependency at t~30 s** (after HUD-SCHEMA at ~20 s), before the first scheduled LIVE; no thinking | brief + current frame @560 + HUD schema | `root_schema` (which HUD element(s) count as root progress, or a `root_verify` evidence text for objectives without a counter) |
| LIVE | `Delta_live` (7.6) or forced: stuck, goal timeout, life lost, `nocontrol` > 3 s, `Psi` crossing 0.8 upward (edge, once per instance), target `lost` on any goal with a tracked target, manager requests a proposal | narrative, brief, controls, HUD schema+reads, ledger-derived done list, active contract status, map context (5 thumbs @70), clip 6 frames/6 s @140, current @280, stats | JSON contract (Appendix B): `situation, progress, damage, contract{keep|new}, targets, hazards, macro, hud_reads, hud_changed, narrative_delta` |
| RETRO | idle time | two 8 s clips (8 frames @140 each) under the same schema; 80% last 10 min / 20% uniform; **asked twice with A/B swapped** | both orders are stored with a `consistent` flag per field; per clip: `within` {closer, same, farther} (the primary label; a clip whose two `within` answers disagree gets no `within` label), `end_state` (0-3), `damage`, `caption`; `preferred` {A, B, equal} is used only when both orders agree (an agreed `equal` trains the pairwise term toward 0.5) |
| VERIFY | the verifier's necessary conditions fired for `place_transition`/`state_change`; for `teacher_verify` goals, `Psi` crossed 0.8 upward or LIVE reported `achieved`; also 10% of code-verified `counter`/`node_reached` completions (as labeled positives for `Kappa`); <= 1 per 5 s | before frame (goal start) @280 + after frame (now) @280 + `completion_evidence`, framed as a fresh yes/no/unknown question; greedy decoding | `{achieved: yes|no|unknown}` -> `verify_labels` |
| STRATEGY | reserved 30 s window every 10 min (preempts a *scheduled* LIVE, never a forced one); on `stuck_long` | narrative, brief, ledger summary, 8 landmark thumbs @70, 3 failure clips if stuck | rewritten narrative, `plan[3]`, `shelve[]`, `restart: bool` |

Every request is tagged with `(instance_id, decision_epoch, source_frame_ids)`. A LIVE response is committed only if its source instance is still active or ended less than 5 s ago; otherwise its labels attach to the source context and the contract enters the manager as a candidate with `stale=1` (which forfeits `lambda_prior`). Stats passed as text: HUD values, `Psi`, ledger counts, map size and births/min, `ctrl`, agreement, macro executed?, critic disagreement, the active attempt's `P_succ`.

### 7.3 Pointing

Boxes in Gemma's native format on the sent frame. Pointing probe at startup (20 frames): a box passes if it contains >= 2 patches, the mean `cos(F_p, template)` inside exceeds the mean outside by >= 0.15, and it overlaps no HUD or `icon` element by >= 50% (VLMs readily box overlay icons as objects); pass rate >= 70%, else Set-of-Mark grid mode (8x5 labeled cells). Boxes feed the tracker and are labels for the grounder.

### 7.4 Goal contract (teacher -> manager; also produced by the student in self mode)

```
GoalContract:
  instance_id, schema_id, text, e_g[256], family in {text, place, recover}, type (8),
  targets[<=3]{box, sent_frame_t, tgt_feat, cx, cy, area}, hazards[<=3], target_node or -1, parent_instance_id or -1,
  preconditions: [{at_node: id} | {counter_at_least: (elem, k)} | none],
  success: {type: counter(elem,k) | node_reached(id) | place_transition | state_change | menu_cleared | teacher_verify, completion_evidence: text},
  macro or None, ttl_s in [20,180], justification (set by the guard from the ledger predicate), source in {teacher, self, frontier, return, recover},
  hops_at_start (place goals), target_source in {teacher, grounder}, stale (0/1), encoder_inputs (the 945-d gctx input vector, 5.6)
```
`family` derives from `success.type` (`node_reached` -> place; else text); frontier/return are place goals; `recover` is its own family. The teacher chooses `success.type` from the fixed list; the verifier is generic code per type. A contract without a checkable `success` is rejected and re-queried once, then downgraded to `teacher_verify` (soft).

The `recover` contract is fixed code: armed when `nocontrol` has lasted >= 3 s with no `menu` contract active; `family = recover`, `type = menu`, `success = menu_cleared`, `ttl = 60 s` **of wall-clock time (the one TTL that is not frozen during `nocontrol`, because it exists to escape it)**. It clears when `menu_cleared` fires or `nocontrol` drops. On expiry it re-arms as a new instance one escalation step further (the 2 s confirm reflex keeps running throughout): step 1 taps each `pause_controls` entry once (a paused game unpauses); step 2 taps the control CONTROLS named as `back`/cancel, if any; step 3 forces a LIVE with `stuck=true`; three expiries in 10 min feed `stuck_long`. `recover` is exempt from guard 2 and from the age invariant (12.3 #5): its age is wall clock. Re-arming has a 30 s cooldown.

Macro: `(control, value, ms)` list, total <= 5 s (guard-enforced), categorical factors only, executed open-loop with probability `eps_macro` when the contract is fresh. Decode table: stick `forward/back/left/right/<diag>` -> outer grid cells, `half-<dir>` -> middle ring, `center`; buttons `tap/hold/release`; triggers `pull/half/release`. A macro sets only the sub-factors it names, composed on top of the actor's (or servo's) action; unnamed sub-factors keep the composed action. Behavior log-prob is exactly 0 on the named sub-factors (they are in the override mask, 4.7) and the actor's `log pi_f` on the rest (V-trace evaluates `mu` only at the executed action; a deterministic override has no support elsewhere, which only means those state-action pairs never appear, as in any off-policy method).

### 7.5 Guards (code, not prompt)

1. **Ledger dedup (teacher and self contracts; frontier/return goals use their 10-min per-node cooldowns).** A contract whose `(schema_id, args)` has a non-soft `completion` in the ledger is rejected unless its success type is `counter`, or the undone predicate (6.2) holds, in which case the guard sets `justification` itself. Soft completions also record `pre_region` and are deduped by the same predicate. **Completion cap:** any `(schema_id, args)` can be completed at most 3 times per hour at any confirmation level, unconfirmed endings included; beyond that its completions pay no `+1` and the pair is shelved for 1 h (legitimate backtracking never needs more; this closes the walk-out-walk-in loop in every mode). The teacher's justification field never bypasses the check. Rejection re-queries with the ledger line ("completed at t=..., node ...; you are still there").
2. **Attempts/TTL.** TTL expiry or an `unconfirmed` ending -> `attempts += 1`; at 3, the schema+args pair is shelved 15 min; the next LIVE must return a different schema. `recover` is exempt (its expiries escalate, 7.4).
3. **Stuck.** `stuck = no new node for 90 s AND |Psi_t - Psi_{t-90 s}| < 0.1 AND no non-place completion/root/crossing event for 90 s`. Forces LIVE with `stuck=true` and 3 failure clips; the manager adds frontier candidates.
4. **Verification** is typed and code-owned (8.3); the teacher's `progress: achieved` only triggers a check.
5. **Unreachable place goals** fall back to frontier candidates; the teacher is told.
6. **Preconditions** are checked at commit; a failing precondition queues the contract behind one that establishes it (one level), else rejects.
7. **Schema** decoding is constrained; on failure retry once, then keep the previous contract.
8. **Admission control** (10.3).
9. **Menu guard** (active only while the controllability detector is armed, 4.5). A `menu` contract is rejected while `nocontrol == 0` and `ctrl_t > 0.3`, unless a pause control was pressed in the last 5 s (a VLM keeps believing in a menu it saw minutes ago).
10. **Same-goal rule.** A `new` contract with the same `success.type` as the active teacher contract and the same `target_node`, the same `(elem, k)`, or a target box with IoU >= 0.3 against the active target is treated as `keep` regardless of text (its macro, if any, runs once at `eps_macro`); a different `k` on the same `elem` is a replacement. Teacher-forced replacement (11.1) is exactly the complement of this rule.
11. **No steering macros.** A macro consisting only of stick holds is dropped while a target is tracked (the servo steers, 4.7); macros are for buttons (jump, confirm, attack) and for untracked situations.

### 7.6 Duty-cycle controller

```
agreement  = EMA_0.9 over LIVE queries that returned a NEW contract of cos(intent_next(at query), e_g_new)
Delta_live = clip(3 s + 27 s * agreement^2, 3 s, 30 s), then max(Delta_live, 1.5 * s_LIVE_p90)      # admission
forced triggers bypass Delta_live but not admission (they preempt RETRO/STRATEGY)
self mode entry: agreement > 0.8 over the last 10 new-contract queries AND grounder held-out IoU > 0.3 AND critic disagreement < 0.2 S
self mode: the manager may commit student proposals without waiting for the teacher; the next LIVE audits them; two consecutive "regressed" audits exit self mode for 30 min
```
Idle teacher time goes to RETRO (~240 clips/h at the expected duty cycle), so the assessor gets more labels exactly as guidance is needed less.

---

## 8. Progress assessment, completion model, potentials, verification, rewards

### 8.1 Assessor module (separate; frozen inputs; own optimizer)

Shared frozen input per tick: `f_t = [c_t (192); tgt_feat[0] (128); tfeats[0] (8); hud values (8, symlog, masked); hops_to_goal_node/10 or -1; new_node_recent; ticks_since_entry/100]` (~340-d). Window encoder `W(t)`: the last 8 ticks of `f_t` -> `Linear(340->256)` + time embedding -> 2 transformer blocks (d=256, 4 heads) -> mean pool -> 256. Contract encoder `Gc`: `Linear(gctx encoder inputs (945) -> 256)` (its own parameters; the same inputs as 5.6).

**Progress `Psi`** = `sigmoid(MLP([W(t); Gc] -> 512 -> 1))`.
**Completion `Kappa`** = `softmax(MLP([W(t_start); W(t); Gc; symlog(t - t_start)] -> 512 -> 3))` over {yes, no, unknown}: a predicate-completion classifier on before/after evidence, distinct from progress ranking.

Training (labeled-clip stream, 9.1; no student forward needed):
```
L_Psi   = 1.0 BT(s (Psi(end) - Psi(start)) | within)   s = +1 closer, -1 farther; "same" -> BCE(sigma(.), 0.5)        # primary: the label a VLM answers consistently
        + 0.5 [order-consistent] BT(Psi(end_A) - Psi(end_B) | preferred)   agreed "equal" -> BCE(sigma(.), 0.5)             # pairwise only when both A/B orders agreed
        + 0.25 BCE(Psi(end), end_state/3)                                                                                # absolute ratings are noisy; low weight
        + 0.2 [tracked, first hour] BCE(Psi(t), Phi_target(t))
L_Kappa = CE over: VERIFY answers (yes/no/unknown) on their (before, after) pairs; code-verified counter/node_reached completions as yes;
          hard negatives as no: timeouts with Psi > 0.7 at expiry, clips labeled within == same under a navigate goal, (before, after) pairs from different instances, and "after" taken 2 s before a verified completion
```
LIVE's `progress` field is stored as a clip label on the preceding 6 s with `end_state` = achieved 3 / partial 2 / none 1 / regressed 0 at weight 0.5 (config `live_progress_label_weight`). Held-out metrics: `acc_pair` (Psi); for `Kappa`, the false-positive rate `FPR_K(tau)` = fraction of held-out negatives (teacher-labeled no + hard negatives) with `P(yes) >= tau`, and recall at that `tau`. **Threshold selection:** `tau_K` = the smallest threshold with `FPR_K <= 0.05` on >= 100 held-out negatives with recall >= 0.5; until such a threshold exists, `Kappa` is *not validated*. No actor gradient reaches this module.

### 8.2 Potential `Phi_v`

A **version** `v` = (frozen `Psi_v` parameters, bootstrap weight `w_v`), refreshed every 2000 updates.
```
place / frontier goals:   Phi(s,g) = exp(-hops(node_s, goal_node)/5)   on the newest map snapshot at the time of the update (both endpoints of every transition in an update use the same snapshot, so F telescopes within the update; hops of old nodes can only shrink as edges are added, so the target drifts slowly and monotonically); unreachable/unresolvable -> Phi = 0 for the whole segment
text goals:               Phi_v(s,g) = w_v Phi_target(s) + (1 - w_v) Psi_v(s,g)
Phi_target(s) = [tracked(s)] Phi_target(area, cx, cy),  Phi_target(area, cx, cy) = 0.5 sqrt(area) + 0.5 (1 - |(cx,cy)-(0.5,0.5)|/0.71)     # 0 when not tracked: losing the target costs what centering it earned; the 3-argument form is what the servo evaluates on predicted values
w_v: 1.0 until acc_pair >= 0.70 on >= 100 held-out pairs; then -0.1 per refresh down to 0.0
terminal: Phi(terminal) = 0 at verified completion and at death; truncation evaluates Phi(s_{t+1}) normally
```
`tracked(s)` is part of the state, so `Phi_target` is one fixed function within a version; nothing is masked or clipped. Camera-only gaming of `Phi_target` is bounded to a one-time gain <= `w_v` per segment, pushed down by the `within == same` labels on camera-only clips as `w_v -> 0`, and cannot confirm a completion.

### 8.3 Verifier (code): necessary conditions, then confirmation

```
counter(elem, k):      sum of debounced positive deltas of elem within the current counter epoch since goal start >= k; confirmation: none (code)
node_reached(id):      directed hops(cur, id) == 0 for 10 consecutive localized ticks AND hops_at_start >= 2; confirmation: none (code)
place_transition:      necessary: target slot 1 had area >= 0.15 within the last 5 s AND (a new node was born, or cur changed to a node >= 3 directed hops from the goal-start node)
                       confirmation: teacher on -> VERIFY; teacher off -> Kappa if validated (P(yes) >= tau_K)
                       outcomes: yes -> confirmed completion (+1, crossing(from, via, to, pre_region) emitted, skill segment eligible)
                                 no / unknown -> the instance stays active (the necessary conditions may fire again later)
                                 no confirmer available (teacher off and Kappa not validated) -> the instance ends with outcome `unconfirmed`: r_L = 0, no +1, no skill segment;
                                 the ledger records completion(soft=1) with pre_region so that dedup and the undone predicate still apply. Unconfirmed never pays.
state_change:          necessary: target slot 1 'changed' == 1 for 20 ticks; confirmation as for place_transition
menu_cleared:          nocontrol 1 -> 0 and ctrl > 0.3 for 20 ticks; confirmation: none (code)
teacher_verify:        VERIFY == yes with >= 2 s between before/after -> +1 (no skill segment: the criterion is free text); no/unknown -> stays active; unavailable when the teacher is off
root(elem):            increment of a root-schema element at change tick t_inc, confirmed by the forced follow-up reads at +2 s and +6 s (labels when the teacher is on; two stable confident HUD-head reads otherwise); emits root_event with t = t_inc
root_verify:           for root schemas without a counter (mission-passed screens): VERIFY with the root evidence text on before/after frames when the teacher is on; when off, Kappa validated at the stricter FPR_K <= 0.02 threshold; otherwise the event is soft and does not enter r_root
```
A `VERIFY == unknown` leaves the goal active. A completion is written once per `instance_id`; re-proposal is governed by the undone predicate (6.2). The teacher's own "achieved" claim is never evidence. Necessary conditions are necessary, not sufficient: the confirmation step exists because a large tracked region followed by a new node does not by itself establish crossing the intended doorway.

### 8.4 Rewards at sample time (learner) and online (actor, for triggers and the manager)

```
r_root_t = number of root_event ledger entries with t_inc == t (exact, from labels)
r_L_t    = [completion(g, t)] + F_t + 5 r_root_t - 0.5 [life_lost_t]
masks:   nocontrol/lag ticks are removed from the V-trace sequence and excluded from actor/critic loss terms; their rewards are NOT deleted:
         r_L accumulated over a masked run is attached to the **last unmasked tick preceding the run** (the decision that led into the cutscene: touching the star): a reward at masked tick k is added as gamma_L^(k - t_prev) r_k, and the next unmasked tick's bootstrap is discounted by gamma_L^(run length + 1);
         a run that begins a segment (no preceding tick in it) attaches to the first unmasked tick after it; a segment that terminates inside a run terminates at that preceding tick
```
Segment rules (V-trace and imagination): a segment is the run of ticks with the same `instance_id`. Terminal at verified completion, death, or a game `reset` (continuation 0, terminal potential 0; the death cost applies to death only). Truncation at timeout, supersede, an `unconfirmed` ending, or a window edge (bootstrap `min(V1_ema, V2_ema)(s_{t+1}, g)` under the same `g`).

HER (probability 0.3 per sampled window; actor and low-level critics only; never `Q_H`, `P_succ`, the assessor, or intent): with 0.5 a place goal from the future node stream (`k ~ U[64, 3000]` ahead, up to 3 draws of `k`, requiring directed `hops >= 2` at window start; `e_g` per 5.6; `Phi` exact; completion when `hops == 0` for 10 consecutive localized ticks, the same rule as real `node_reached`; steps unknown to the snapshot masked; skip if > 50% unknown); with 0.5 a caption goal from a labeled clip ending in the window (family text, type other, success `teacher_verify`, all other contract fields absent with valid bits 0, `e_g` from EmbeddingGemma, `Phi = Psi_v` with zero target inputs, completion at the clip end). `L_RL` and `L_D` are computed under the window's resolved goal (HER or original), so relabeled windows also supply completion positives to `D_goal`. The relabel is one pseudo-instance ending at its completion; later steps are dropped from that window's actor/critic losses. Hindsight-selected goals bias the low-level critic optimistically (USHER); the relabeled critic loss is down-weighted 0.5 and the high-level critic never sees them.

---

## 9. Learning

### 9.1 Streams per update, and the cold start

1. **Main:** `B=16` windows, `T=64` (+1) with 64 burn-in, 50/50 last-30-min / uniform; no `pre_pca`; the newest 2 min are held out. Goals are resolved **before** the goal-conditioned forward pass (instance ids per step, or the HER relabel).
2. **Labeled-clip stream:** `B_l=8` clips (60% recent): each clip's 80 ticks of frozen assessor inputs (60 for LIVE-derived, padded+masked) plus the 8 ticks before its start; plus `B_k=16` `(before, after)` pairs for `Kappa` (verify labels, code-verified positives, hard negatives). Feeds the ASSESSOR group only.
3. **HUD-frame stream:** `B_h=32` labeled frames -> HUDCNN -> HUD head.
4. **Skill stream:** `B_s=8` windows (T=32) from the skill library for consolidation.
5. **Attempt batch:** `B_a=16` attempt records (uniform over the run, 30% most recent hour); boundary latents `hz_start`, `hz_end` are **reconstructed under the current model** by a 64-step no-grad burn-in ending at `t_start` / `t_end` (stored latents are never used, so the attempt dataset stays in one coordinate system); `R_root` recomputed from root-event increment times; attempts spanning a crash restart are censored.
6. **IDM stream:** `B_i=256` transition pairs of frozen features (uniform over the run) per update; during the cold start (t < 10 min) the IDM alone trains at up to 10 updates/s from t = 75 s in addition to the rate-capped full updates (2.5M params on frozen inputs; this is what makes `f*` and arming available in minutes).
7. **Anchor check:** every 20 updates, 256 anchors (9.7).

**Cold start.** PCA freezes at t=60 s. The probe (11.3) runs at 0-75 s and again at 75-150 s so the IDM sees post-PCA probe data. The first full learner update runs at the first 16-aligned, `pre_pca`-free window that has left the 2-min recency holdout (~t=194 s); rate cap 1/s until t=10 min, then 3/s; the IDM stream starts at t=75 s. `L_open` rolls out from 4 starts per window (config `open_loop.starts_per_window`). The sequential core must be compiled (CUDA graphs or a fused scan); fall back to `T=48`, then `B=12`, before accepting a lower cap. Overfit monitor: holdout `L_pred` vs training windows from the same 30-min slice; ratio > 1.5 for 5 min halves the cap (min 0.5/s), recovers 25%/10 min below 1.2.

### 9.2 Forward and sample-time targets

Compressor on all steps; posterior/prior/GRU sequentially; decoder and WM heads. Then the goal-dependent path with the resolved goals: goal encoder -> `gctx`; ring on `sg(hz)` -> `s'`; planner with the stored (or causally rebuilt) inputs -> `p`; actor; critics; `R_L`, `D_goal`. Rewards from `Phi_v` (assessor copy) and the ledger; Dijkstra targets, place potentials and HER potentials from the newest map snapshot (one per update).

### 9.3 World-model and auxiliary losses

```
WM:   L_pred = mean_p ||F_hat - F||^2 + ||c_hat - c||^2                                      1.0
      L_open = sum_{k=1..5} 0.5^k mean_p ||Dec(open-loop k) - F_{t+k}||^2  (unambiguous ticks)   0.2
      L_dyn  = max(1, KL[sg(q) || p]) ;  L_rep = max(1, KL[q || sg(p)])                        0.5 / 0.1
      L_RL   = CE_twohot(R_L(hz, sg(gctx)), symlog(r_L - [completion]))                        1.0
      L_D    = BCE(D_goal(hz, sg(gctx)), [completion of g at t])                               1.0
      L_cont = BCE(C_phys, 1 - [life_lost or reset])                                           1.0
      L_loc  = 1 - cos(Loc, desc(node_t))  (masked if unknown)                                 0.5
      L_idm  = sum_f CE(IDM_f, a_t^f)      (unambiguous ticks)                                 0.5
PLAN: L_plan = CE(next_node, dijkstra_next) + ||symlog(dist_hat) - symlog(dijkstra_dist)||^2   0.5
SEM:  L_hud 1.0;  L_ground = CE(patch) + BCE(visible) 1.0;  L_tnode = 1 - cos 0.5;
      L_intent = [teacher switch within 30 steps] (1 - cos(intent_next, e_g_next)) 0.5;
      L_contract = CE(type) + CE(success.type) + CE(elem) + Huber(symlog k)  on teacher contracts (teacher-/student-forced inputs, 5.6)  0.5
```
Two-hot symlog: 255 bins over [-20, 20]. Unimix 1% on `z` and actions. KL forms exactly as DreamerV3.

### 9.4 Actor-critic (local return)

`gamma_L = 0.997`, `lambda = 0.95`. Gradient boundaries: the actor loss reaches ACTOR, MEM (through `s'`), PLAN (through `p`); the critic loss reaches CRITIC and MEM; nothing from these reaches WM or SEM (`sg(hz)`, `sg(gctx)` for critics, `sg(u)` into the planner's `n_u`).

**Real data (V-trace).** Stored per-sub-factor behavior log-probs (post-unimix for `pi`; 0 on overridden sub-factors, 4.7):
```
log_ratio_t = sum_f [log pi_f(a_t^f) - log mu_f(a_t^f)];  rho_t = c_t = min(1, exp(log_ratio_t))
segments per 8.4; V-trace never crosses an instance boundary; masked ticks removed, their rewards attached to the preceding decision
interior values in the V-trace recursion: sg(mean(V1,V2)(s_t)); bootstrap at the segment end: v_boot = min(V1_ema, V2_ema)
L_critic_real = mean_t sum_k [CE_twohot(V_k, symlog(vtrace_t)) + CE_twohot(V_k, symlog(V_k,ema))]
A_t = rho_t (r_L,t + gamma_L vtrace_{t+1} - mean(V1,V2)(s_t));  L_actor_real = -mean_t [sg(A_t / max(1,S)) log pi(a_t|s_t)] - eta H[pi]
```
`S` = EMA(0.99) of the 5-95 percentile range of targets; `eta = 3e-4`. Relabeled (HER) windows: critic loss weight 0.5. V-trace's fixed point depends on the behavior policy's support; uniform-over-run data with tiny ratios collapses toward one-step targets, which is the intended behavior.

**Imagined (only while the gate is open).** From every main-batch `(h,z)` (1024 starts), `H_eff` steps: `a ~ pi`, `h' = GRU(h,z,a)`, `z' ~ prior`; per imagined step `k`:
```
r_hat_k  = symexp(R_L(hz_k, gctx)) + 1.0 * d_k              # d_k = D_goal(hz_k, gctx): the completion reward is credited once in expectation
c_k      = C_phys(hz_k) * (1 - d_k)                          # local continuation: physical continuation AND goal not yet completed
```
Imagined policy inputs: `u_k = [sg(hz_k); sg(s'_0)]` (the memory read of the start state, held constant), `p = sg(p_0)`, `gctx` of the window's goal (not detached), `flags_0`. Lambda-returns with continuation products of `c_k` and `min(V1_ema, V2_ema)` bootstrap; `L_critic_im`, `L_actor_im` as DreamerV3 (REINFORCE for categorical factors; reparameterized for box factors with detached model). Imagined losses reach ACTOR (trunk, heads, goal encoder) and CRITIC only; MEM and PLAN are trained by real-data losses. Starts exclude masked (nocontrol/lag) steps, terminal steps, and steps dropped by a HER pseudo-instance. This matches the real segment rule: the +1 arrives at completion, the segment ends there, and `R_L` was trained on the real reward with the terminal-potential convention.

**Imagination gate** (every 500 updates on 64 holdout windows; all three must pass, else `w_im = 0`):
1. Feature horizon: `H_eff = max{h <= 12: ell_open(h) < 0.7 ell_copy(h)}` where `ell_copy(h)` is the error of the copy baseline `F_hat_{t+h} = F_t`; require `H_eff >= 4`; `w_im = min(1, H_eff/4)`.
2. Action sensitivity: open-loop error with the real actions divided by the error with actions shuffled from other windows `< 0.8` at `h = 4` (the model actually uses actions).
3. Event prediction: held-out log-loss of `D_goal` and of `R_L` (two-hot) beats the base-rate/marginal predictor by >= 10%.

**Filtered BC of scripted actions (teacher macros, servo, probe):** on `scripted=1` steps inside windows where `Phi_v` rose by > 0.2 or a completion occurred: `L_bc = -mean[ sg(min(3, exp(beta A_t / max(1,S)))) sum_{f in mask} log pi_f(a_f|s) ]` over the overridden factors only, `beta = 1`, weight 0.3 (the weight is stop-gradient, so BC reaches ACTOR only).

**Consolidation (self-imitation):** skill stream, `L_cons = -mean log pi(a_t|s_t)`, 0.1, doubled per schema whose hourly probe (log-likelihood of stored actions) fell > 50%.

```
L_total = L_WM + L_PLAN + L_SEM + w_im (L_actor_im + L_critic_im) + 0.5 (L_actor_real + L_critic_real) + 0.3 L_bc + 0.1 L_cons + L_MGR + L_ASSESSOR
```
(each term reaches only the groups named in Appendix D).

### 9.5 Optimization and plasticity

- AdamW, betas (0.9, 0.999), eps 1e-8, wd 0.01 (not norms/biases/embeddings). Groups and lr: WM 1e-4; MEM 3e-5; PLAN 1e-4; ACTOR 3e-5; CRITIC 3e-5; SEM 1e-4; MGR 1e-4; ASSESSOR 5e-5. Warmup 1000. Clip: WM 1000, others 100. bf16 autocast, fp32 master, GRU state fp32. Critic EMA 0.98/update; `Q_H` EMA 0.98/update. Assessor version refresh every 2000 updates.
- **Plasticity monitors** (logged every 500 updates): dormant fraction (units with mean |activation| over 512 sampled steps < 0.01 x layer mean) and effective rank of actor-trunk activations, relative to their values at 10k updates.
- **Interventions are off by default.** Dormant-unit recycling (ReDo) and the head reset are enabled only when a monitor trips (dormant fraction > 20%, or effective rank < 40% of its 10k-update value) and only through the gated procedure: apply to ACTOR/CRITIC only; run 2000 recovery updates distilling `KL(pi_old || pi_new) + MSE(V_old, V_new)` on replay while the actor keeps playing `pi_old`; publish only if held-out anchor action-KL rose < 2%; else restore. Low sampled activity does not prove a unit is functionless, so recycling is treated as a destructive update that must pass the same retention check as any other.

### 9.6 High-level critic and manager heads (MGR group)

Attempt records (6.2) give, per attempt `n`: reconstructed `hz_n`, `hz_{n+1}`, nodes, ledger flags/tokens at both boundaries, the committed contract `g_n`, the candidate set `C_{n+1}` stored at the successor boundary, `t_start`, `t_end`, `outcome`. At sample time `R_root,n = sum_{root events with t_inc in [t_start, t_end]} exp(-(t_inc - t_start)/1800 s)`, `tau_n = t_end - t_start`.
```
y_H,n = R_root,n + exp(-tau_n / 1800 s) * c_n * max_{g' in C_{n+1}} min_k Q_H,k,ema(x_{n+1}, g')       # C_{n+1} = the successor attempt's candidates_at_start (minus keep); only attempts with a closed successor boundary are sampled; min-twin against overestimation
c_n = 0 only on a game reset; deaths are not terminal for the root task
L_QH  = sum_k CE_twohot(Q_H,k(x_n, g_n), symlog(y_H,n)) ;  L_succ = CE(P_succ, outcome_n) + Huber(log dur_hat, log tau_n) (success only)
```
A star 8 attempts (~16 min) after a choice reaches that choice's `Q_H` scaled by `exp(-16/30) ~ 0.6` through repeated backups (the table is replayed many times per hour). Hindsight goals never enter this table. **Calibration gate** for `lambda_prior` (11.1): on held-out attempts, the log-loss of `P(root event within 30 min | Q_H decile)` beats the base rate by >= 10% and the run contains >= 3 root events; before that the manager follows the teacher's plan and local completions still teach control.

### 9.7 Forgetting, anchors, publish, rollback

1. Whole-run replay, 50% uniform. 2. Sample-time recomputation of potentials and relabels. 3. Skill library + `L_cons` + hourly per-schema probe. 4. **Anchor check (last-good semantics):** every 20 updates the learner evaluates 256 anchors. If held-out anchor action-KL has risen < 2% relative to the last accepted publish, the check passes and the learner refreshes its **last-good copy** (all groups' parameters, optimizer states, critic and `Q_H` EMAs, `S`, `S_H`) in pinned host RAM (~2.8 GB, ~0.2 s). If it fails, **all groups are restored from the last-good copy** (undoing up to 20 updates; a regression caused by a representation change is undone with its cause), publishes stay blocked until a later check passes, and the event is logged. 5. No group is ever reset outside the gated procedure in 9.5.

**Publish with state rebuild.** Every 5 s the learner writes **the last-good copy** (the parameters approved by the most recent passed anchor check, never the live mutable weights) as a bf16 blob (~320 MB) plus a JSON sidecar of the scalars that were current at that check (`tau_K` and `kappa_validated`, `S`, `S_H`, `lambda_prior` (from the calibration gate, evaluated in the learner's 500-update pass), `w_im`, `H_eff`, `w_v`, assessor version id) to `/dev/shm` (atomic rename); the actor's verifier, manager and rollback rule read these from the sidecar. The actor stages it on GPU0, then on a side stream re-runs the last 128 ticks of stored inputs (`input_ring`, length 128: features, actions, goals, planner inputs, ledger tokens) through the **new** weights to rebuild `(h, z, ring)` (the KV ring is fully refilled), catches up the ticks that elapsed during the rebuild (~4), and swaps weights and state together at a tick boundary by in-place `copy_` into the CUDA graph's static tensors (< 1 ms on the tick thread). An old hidden state is never paired with new weights. The assessor copy and its version id are published the same way.

**Rollback.** Learner snapshots (all groups + optimizers + EMAs + assessor version) every 5 min for 30 min on NVMe; actor keeps matching blobs. Every 15 min the actor computes `rate` = non-soft, non-place completions of teacher/self contracts + 5 x root events per 15 min. If `rate_prev >= 3` and `rate < 0.5 rate_prev`, with no reset, same top-2 goal types, `w_im` unchanged: both roll back to the best-rate snapshot in the last 30 min, publishes frozen 15 min, `ROLLBACK` logged.

---

## 10. Real-time runtime

### 10.1 Actor tick (100 ms)

```
frame, acks = adapter.get_frame(), adapter.acks(); expo = causal_exposure(acks, ...)
X, cls = dinov3(prep(frame)); F, c, desc = pca(X, cls); F_ring.push(F)           ~3 ms
hud_feat, hud_mask = hudcnn(crops(frame, schema)); hud_vals = hud_source.current(labels, hud_head(hud_feat))
tgt_feat, tfeats, tgt_mask = tracker.update(F)
node, new_node = topomap.localize(desc, loc_pred_prev)
g = manager.active()                                                            # contract instance (1 Hz decisions, 11.1)
ntok, adj, nmask = topomap.neighborhood(node, g.target_node)                    # stored
flags = pack_flags(g, tfeats[0], nocontrol, lag, g.target_source)
out, st = student.step(F, c, hud_feat, hud_mask, tgt_feat, tfeats, tgt_mask, g.encoder_inputs, flags, ntok, adj, nmask, ledger_tokens, st)   ~4 ms
psi = assessor.psi(window_f(c, tgt_feat[0], tfeats[0], hud_vals, hops(node, g.target_node), new_node), g.encoder_inputs)
effect_table.update(tfeats[0], expo_prev)                                       # needs a_exposure and ambiguous of the previous tick
servo_on = servo.takes_control(g, tfeats[0], eps_servo)                        # drawn once per 5-tick hold
a = sample(out.pi_dist)
if servo_on: a.stick = servo.action(effect_table, tfeats[0])
if macro.active: a = macro.compose(a)                                          # button taps on top of the stick; stick-only macros were dropped by guard 11 while tracked
if nocontrol_suspect and inject_due: a = neutral()                             # 4.5 neutral injection (never during a macro or servo hold)
mask = override_mask(servo_on, macro, injected)                                  # per factor: which controller set it
scripted = mask.any(); cmd_id = adapter.set_pad(decode(a))
mu_logprob = where(mask, 0, out.pi_dist.logprob_per_factor(a))                # 0 only on overridden factors
verifier.check(g, ledger, hud_vals, topomap, tracker, nocontrol, assessor.kappa, teacher_verify_queue)   # necessary conditions -> confirmation -> ledger
replay.append(...); input_ring.push(inputs for the state rebuild)
manager.observe(psi, out.V_disagree, out.intent_next, out.contract_heads, ledger, node, t); teacher_queue.triggers(...)
if lag: repeat previous pad next tick
```
`lag_t = 1` when the tick's end-to-end time exceeds `lag_budget_ms` or no new frame arrived since the previous tick. Fixed shapes per game; **everything from the encoder to the action logits (DINOv3, PCA, HUDCNN, tracker, localization as one matmul over the node views on GPU, student, assessor, effect-table update) runs inside one CUDA graph with one host synchronization per tick (the action read)**; the planner neighbourhood and `hops` use the previous tick's node (one-tick lag), so no mid-tick host read is needed; eager per-module launches and per-module `.item()` calls queue behind the teacher's prefill kernels on the shared GPU and are what turns a 20 ms tick into a 150 ms one. Target p99 < 40 ms with real 12-image teacher prefill running, measured on the **full** loop (M0 and M3).

### 10.2 Learner loop

`sample (main, labeled, HUD, skill, attempts, IDM pairs) -> resolve goals (HER) -> burn-in (windows; attempt boundaries) -> WM forward -> goal path (encoder, ring, planner, actor, critics, R_L, D_goal) -> Phi_v rewards -> V-trace -> imagination if gated on -> group losses -> group steps -> EMAs -> (every 20) snapshot + anchor check -> (every 500) gates + plasticity monitors -> (every 2000) assessor version -> (every 5 s) publish + read map snapshot -> (every 5 min) rollback snapshot -> (every 600 s) checkpoint`.

### 10.3 Teacher loop with admission control

Priority: forced follow-up HUD reads > forced LIVE > bootstrap queries (HUD-SCHEMA, STRATEGY-ROOT, CONTROLS, pointing probe) > HUD-CHANGE > HUD-READ > VERIFY > STRATEGY (in its reserved window) > scheduled LIVE > RETRO. One request in flight; a forced LIVE aborts an in-flight RETRO/STRATEGY (re-queued). Admission: `Delta_live >= max(3 s, 1.5 s_LIVE_p90)`; HUD-CHANGE <= 1/s and dropped if queue depth > 2 (forced follow-ups exempt); VERIFY <= 1 per 5 s; STRATEGY runs in a reserved 30 s window every 10 min during which the next scheduled LIVE is skipped (forced LIVEs still preempt it); STRATEGY-ROOT at t~30 s runs before the first scheduled LIVE. Utilization target `s_LIVE/Delta_live + s_HUD f_HUD + s_HUDREAD f_HUDREAD + s_VERIFY f_VERIFY + s_STRATEGY/600 < 0.8` (`s_HUDREAD` is measured at M2; HUD-READ is coalesced per element to keep `f_HUDREAD` below 0.3/s); if exceeded for 60 s, `Delta_live` rises 25% and the event is logged. Static prefix cached; narrative first among dynamic blocks.

### 10.4 Failure handling

Crash -> restart from checkpoint; actor rebuilds state from the input ring if available, else zero state; re-localizes; ledger and map persistent (monotonic ids; ids above the restored `next_id` masked); teacher restarts with the narrative; game not reset. Publishes and snapshots are atomic renames.

---

## 11. The manager, parity, bootstrapping, autonomy

### 11.1 Manager (1 Hz and at instance boundaries)

Candidates `C` (<= 12): (a) the teacher's current contract if not shelved/rejected; (b) the student's proposal, **eligible only when** intent_next's held-out cosine to the teacher's next contract is >= 0.5 over >= 50 teacher switches and the contract heads' held-out accuracy on type and success type is >= 0.7; a target-bearing proposal additionally requires grounder held-out IoU > 0.3 (place-only proposals do not); before that the student candidate set is empty (a zero `lambda_self` does not gate eligibility): `e_g_hat = intent_next`, fields from the contract heads (type, success type, elem, k), target from the grounder on `e_g_hat` (template = 3x3 region around the argmax if `visible >= 0.5`), place from the target-node head (if cos >= 0.8 and hops >= 2), no preconditions; if the success type needs a target and none is visible, downgrade to `node_reached` on the place if available, else drop; `teacher_verify` types are dropped when the teacher is off; plus up to 2 nearest schemas from the table (if present) instantiated the same way; (c) up to 3 frontier place goals; (d) up to 2 return goals; (e) `recover` when armed (scores +2.0 and wins); (f) `keep`.

Every candidate is encoded through the goal encoder (its `encoder_inputs` include the bound target feature and place, so two proposals differing only in their target are distinguishable) and scored:
```
score(g) = Qn_H(x_H, g) + lambda_prior [source==teacher and not stale] + lambda_self p_intent(g) + lambda_front frontier_rank(g) clip(births_per_min/2, 0, 1)
           + 0.2 log(P_succ(g) + 0.05) - 1.0 [shelved(g)] + 0.3 [g == keep]
Qn_H = (Q_H - median_C Q_H) / max(1, S_H);  S_H = EMA range of y_H (init 1)
lambda_prior: 1.0 until the Q_H calibration gate passes (9.6), then 0.5;  lambda_self: 0 until self-mode conditions (7.6), then 0.7;  lambda_front: 0.5
p_intent(g) = softmax over candidate contracts of cos(e_g_hat, e_g(g))/0.1;  births_factor = clip(births_per_min / 2, 0, 1)
```
While an instance with a tracked target is active, the servo (4.7) may take the action instead of the actor; this does not change the instance or the manager's bookkeeping. Boundary events: completion, timeout, death, precondition failure, `recover` arming/clearing, and teacher-forced replacement (a `new` teacher contract that guard 10 does not fold into `keep`; the old instance closes as `superseded`). At a boundary: with probability 0.1 pick uniformly among the top 3, else argmax. On the 1 Hz path while an instance is active: switch only if `best > score(keep) + 0.5` and the instance is older than 10 s. `score(keep) = Qn_H(x_H, active) + lambda_prior [active.source == teacher and not stale] + lambda_self p_intent(active) + lambda_front frontier_rank(active) births_factor + 0.2 log(P_succ(active) + 0.05) + 0.3`. Every committed instance gets `ttl` (contract's; self proposals: `clip(2 x schema mean duration, 20, 180)` or 60 s; 60 s for frontier/return), `justification` (ledger predicate), `hops_at_start`, `target_source`, and a fresh `instance_id`; place goals with `hops_at_start < 2` are never committed. Attempt records are written at every boundary with the candidate set of the successor boundary.

### 11.2 Training/deployment parity (every consumed input and its teacher-off producer)

| Input | Teacher mode producer | Teacher-off producer | Mixing during teacher mode |
|---|---|---|---|
| target slot 1 template | teacher box | grounder on `e_g` (visible >= 0.5) | `p_self`: 0 until grounder IoU > 0.3, then 0.5 per instance; `target_source` flag |
| target slots 2-3, hazard slots | teacher boxes | absent | dropped with p = 0.5 per instance |
| contract fields (type, success, elem, k) | teacher | contract heads on `e_g_hat` | contract heads trained with teacher-forced and student-forced inputs |
| target place | teacher `target_node` | target-node head | - |
| `e_g` | EmbeddingGemma(teacher text) | `intent_next` | student-forced training of downstream heads |
| HUD values (verifier, assessor, ledger flags) | OCR labels | HUD head (confident, stable, debounced) | labels train the head; head readings are used whenever labels are stale > 30 s |
| completion confirmation (place_transition, state_change, root_verify) | VERIFY | `Kappa` at `tau_K` once validated; soft otherwise | 10% of code-verified completions are also sent to VERIFY to label `Kappa` positives |
| progress labels for `Psi` | RETRO/LIVE | frozen `Psi_v` (no new labels) | - |
| goal candidates | teacher + student + map | student + map | student candidates enter once eligible (11.1) and are scored alongside the teacher's from then on |
| macros | teacher | none | `eps_macro` -> 0.1; filtered BC keeps successful macro behavior in `pi` |
| approach steering | servo on a teacher-boxed target | servo on a grounder-boxed target (the servo needs no teacher) | `eps_servo` decays as the actor matches it; filtered BC imitates servo ticks |

### 11.3 Timeline from cold start

| Time | What happens |
|---|---|
| 0-75 s | probe: each control 800 ms held / 400 ms released (34 controls ~41 s) + 30 s random 2-control combos; bootstrap queries in order: forced LIVE at 5 s (menus; narrative/ledger blocks empty), HUD-SCHEMA at ~20 s, STRATEGY-ROOT at ~30 s (compiles the root schema); the first *scheduled* LIVE runs only after STRATEGY-ROOT returns |
| 60 s | PCA frozen (from native-fps frames 0-60 s); map threshold calibration runs 60-150 s; first node at 150 s |
| 75-150 s | probe repeated (post-PCA data for the IDM; the IDM stream trains at up to 10/s from 75 s); CONTROLS at ~150 s; pointing probe |
| ~194 s | first full learner update (1/s until 10 min) |
| 3-15 min | teacher-driven: LIVE at the admission floor (~4-6 s); first contract (e.g. `place_transition` through the pointed door); the **servo** measures the effect table on the tracked door and steers toward it (time to first approach is an M3 measurement); button macros (jump, confirm) at `eps_macro` 0.6 -> 0.1 over 30 min; `Phi_target` (w=1) shapes the actor, which imitates the servo through filtered BC; verifier logs the first crossing |
| 15-60 min | the actor takes over walking/camera as `eps_servo` decays; map 50-150 nodes; RETRO ~240 clips/h; assessor accuracy rises; frontier goals fill gaps; attempts table grows; grounder IoU rises -> `p_self` = 0.5 |
| 1-6 h | `w_v -> 0`; `Delta_live` stretches; imagination gate may open; `Q_H` calibration may pass -> `lambda_prior` 0.5; `Kappa` accumulates negatives toward validation; self mode for routine goals |
| 6 h+ | teacher-off windows and the fresh-start test (13.2) |

### 11.4 Autonomy ladder

L0: teacher proposes, verifier confirms, student executes. L1: student proposes (intent + contract heads + grounder + target-node head), manager scores with `Q_H`, teacher audits at low rate. L2 (teacher-off): candidates from the student and the map only; HUD values from the HUD head; transitions confirmed by validated `Kappa` (unconfirmed and unpaid until then); `teacher_verify` schemas excluded; root events from the root schema. In weights at L2: control, dynamics, memory read, localization, planning, grounding, contract generation, next-goal intent, goal value (`Q_H`), feasibility (`P_succ`), progress (`Psi`), completion (`Kappa`), HUD reading. Working state rebuilt in a fresh session: map, ledger, narrative, recurrent state. Per-game calibration artifacts kept with the checkpoint: PCA basis, HUD schema boxes, CONTROLS vocabulary, root schema.

---

## 12. Scenario coverage

### 12.1 Can the policy farm anything?

| Term / goal type | Farmable? | Why not |
|---|---|---|
| `[completion]` +1 | no | once per instance; a completed `(schema, args)` is re-proposed only when the ledger predicate shows it undone (back on the source side, or died/reset); counters need real, debounced, same-epoch increments |
| `F` (shaping) | no | telescopes within a segment to `gamma^T Phi(s_T) - Phi(s_0)`, bounded by 1; never masked; camera-only gains bounded by `w_v` and pushed to 0 by `within == same` labels |
| `5 r_root` | no | HUD increment + two forced follow-up reads (or two stable head reads); dedup by element value and epoch |
| `-0.5 death` | avoidance only | fixed cost; `+5` root dominates when risk is necessary |
| frontier goals | bounded | `hops_at_start >= 2`; each node once per 10 min; `visits <= 2` and (young or dead-end); supply dries up; `Q_H` learns they yield no root return; `lambda_front` decays with births |
| return goals | bounded | only places with root events or non-place completions; `hops_at_start >= 2`; 10-min cooldown per node |
| unconfirmed completions (no confirmer available) | nothing | pay 0; they only end the instance and feed dedup |
| `teacher_verify` goals | bounded | +1 only on a VERIFY yes; no skill segment; rate-limited VERIFY; excluded when the teacher is off |
| standing still | nothing | no per-tick reward; a static trajectory yields only the `(1-gamma)Phi` drain |
| imagined completions | no | `D_goal` credits +1 once in expectation and ends the branch; predictions never enter the ledger |

### 12.2 Traps and mechanisms

| Scenario | Mechanism |
|---|---|
| Water / particles look novel | no novelty reward; water nodes get at most one frontier goal each and are teacher-taggable as hazard; `Q_H` learns they produce nothing; teacher contracts outrank frontier goals |
| "Approach the door" re-issued after entering | `completion` present and not undone (`cur` not in the crossing's `pre_region`) -> rejected; only being localized back on the source side, or death/reset, makes a re-proposal legitimate; three hops inside the castle do not |
| Camera zoom/rotate to "grow" the target | bounded by `w_v`; `within == same` labels on camera clips teach `Psi`; the servo's effect table sees a zoom as a one-time effect; completion needs a transition and a confirmation |
| One-way drop | directed edge with no reverse; no `crossing` (only verified place transitions emit one) |
| Cutscene / loading / dialog | `nocontrol` (armed only when the IDM is informative; teacher `menu` goals before) -> confirm taps, losses masked, rewards attached to the preceding decision, TTL frozen |
| Star collected during its cutscene | `r_root` at the increment tick; attached to the last unmasked decision before the cutscene (touching the star); the attempt active at the increment is credited |
| Target lost | `tfeats.lost`, `last_dir`; `Phi_target` drops symmetrically; the ring recalls |
| Two doors, same instruction | the goal encoder sees the bound target feature; `Q_H`/`P_succ` differ per candidate |
| "I have the key" vs "I did something" | ledger tokens carry the completed schema's embedding and node; intent_next and `Q_H` read them |
| Repeated death at a ledge | -0.5 and segment failure; `P_succ` and `Q_H` learn; shelving; LIVE with failure clips |
| Unrelated coin during "enter the castle" | not evidence: `place_transition` needs the target-area + transition chain and a confirmation |
| Teacher hallucinated target | grounder/tracker `area == 0` -> no bootstrap shaping; TTL; attempts; `P_succ` |
| Teacher's steering advice is uninformative ("forward" whatever the box position) | the servo steers from the measured effect table; stick-only macros are dropped while a target is tracked |
| Map nodes are view clusters, not places (rotating third-person camera) | camera-only ticks append views to the current node and never birth; calibration over translation ticks only |
| Controllability misfires in water, vehicles, new regimes | `nocontrol` needs both low IDM confidence and no action-correlated picture change |
| VLM believes a menu is open minutes after it closed | menu guard: no `menu` contract while `ctrl > 0.3` and no pause press in 5 s |
| VLM boxes a HUD overlay icon as an object | boxes overlapping HUD/`icon` elements are rejected; `icon` elements come from HUD-SCHEMA |
| VLM misreads small glyphs (a red "0" as 1) | values only from comparative reads at 560; increments need two confirming reads |
| Teacher claims achieved | never evidence; verifier decides |
| Verifier's necessary conditions true for the wrong reason | confirmation (VERIFY / validated `Kappa` with measured FPR) required for transitions and state changes |
| Impossible goal (star door) | shelved after 3 attempts; `Q_H`/`P_succ` low; STRATEGY re-plans in its reserved window |
| Look-alike corridors | multi-view nodes, transition prior, loc head; a degenerate map still leaves GRU + ring + assessor working |
| Multiplayer humans | imagination gate stays closed; V-trace continues; `Q_H` attempts weighted 30% recent |
| Loss of plasticity | monitors; gated interventions with retention checks |
| Forgetting early skills | replay; consolidation; anchor check with full-parameter restore |
| Representation drift vs stored data | attempt latents rebuilt by burn-in; recurrent state rebuilt on publish; features frozen |
| Publish divergence | rollback rule |
| Teacher down | self proposals + frontier; verifier still works for code-confirmed types |
| Late teacher answer | tagged with instance/epoch; stale contracts lose `lambda_prior`, labels attach to their source |
| Frame lag | lag ticks masked; pad repeated; watchdog pauses the teacher queue |

### 12.3 Anti-stuck invariants (`manager/`)

1. Every instance has a TTL in [20,180] s; expiry always changes the instance (attempt++, shelve, or another candidate).
2. A shelved `(schema,args)` cannot return for 15 min; a frontier or return node cannot be chosen twice within 10 min.
3. `stuck` (90 s) forces LIVE with failure clips and adds frontier candidates; `stuck_long` (30 min without a non-soft, non-place completion or root event) forces STRATEGY whose first plan item must differ from the last 3 schemas.
4. `restart` honored only after 60 min of `stuck_long`, at most once per 2 h; the map records a teleport edge; weights untouched.
5. The manager asserts each second that the active instance's age < TTL, where age counts only ticks outside `nocontrol` (TTLs are frozen during `nocontrol`); `recover` alone uses wall-clock age (7.4).

---

## 13. Build plan, milestones, gates

### 13.1 Repository layout and Build 1 flags

```
couch/
  adapter/      base.py, sm64.py (any lockstep-capable SM64 build), pc_pad.py, isaaclab.py   # capture with timestamps, pad with acks, brief, control hints
  perception/   encoder.py (DINOv3+PCA+desc), hud.py (crops, change detector, hud_source), tracker.py, exposure.py, servo.py (effect table + approach servo)
  memory/       topomap.py (directed), ledger.py (events, undone predicate, ledger tokens), schemas.py, skills.py (library + anchors), replay.py
  student/      compressor.py, rssm.py, kvring.py, planner.py, goal_encoder.py, heads.py, grounder.py, hudcnn.py, model.py (one nn.Module)
  assessor/     psi_kappa.py (separate nn.Module + optimizer), versions.py, thresholds.py (FPR-based tau_K)
  verifier/     typed.py (necessary conditions), confirm.py (VERIFY | Kappa), root.py
  teacher/      client.py, prompts/, schema.py, guards.py, admission.py, embed.py
  manager/      candidates.py, scoring.py, attempts.py
  learn/        rewards.py, her.py, losses.py, vtrace.py, imagination.py (gate), qh.py, plasticity.py (monitors, gated interventions), anchors.py, trainer.py
  runtime/      actor.py, learner.py, teacher_loop.py, probe.py, calib.py, publish.py (state rebuild), checkpoint.py
  configs/      default.yaml, sm64.yaml, shooter.yaml, isaaclab.yaml
  tests/
```
**Build 1** (the first live build) runs with `imagination.enabled: gate` (off until the three gate checks pass), `plasticity.interventions: gated` (off until a monitor trips), and everything else on. Nothing is removed from the graph; the flags only defer the two components whose prerequisites are measured. No pixel decoder, no LLM fine-tuning, no per-game logic outside `adapter/`.

**Completeness before any live gate is run** (each item has a test in 13.3 and a telemetry counter in 13.4): tracker with local confidence and explicit reacquisition; servo in y-space with the trust gate; per-factor override-mask logging; the strict LIVE grammar; unconfirmed completions paying 0; carried rewards to the preceding decision; the labeled-clip stream and the IDM stream actually fed by the runtime (nonzero batch counters); the student-candidate eligibility gate; the single-graph tick; comparative HUD reads; the camera-only map rule; the approved-snapshot publish. A gate run on a build missing any of these is not a measurement of the spec. Scripted M1/M2 routes are evaluation fixtures and are never imported into a live run's replay.

### 13.2 Milestones (SM64 in lockstep, any build that satisfies Section 3; pre-registered; one pinned version per gate; every start runs to completion regardless of earlier failures; report numerator/denominator; time limits are **wall clock**, with game time recorded alongside)

| # | Deliverable | Gate |
|---|---|---|
| M0 | adapter with causal acks, actor loop (random policy), replay writer, learner throughput, publish with state rebuild | p99 tick < 40 ms with real 12-image teacher prefill running; lockstep exposure exact; 3 updates/s on synthetic replay; publish swap < 1 ms on the tick thread |
| M1 | probe, calibration, IDM, directed map | IDM held-out accuracy on `f*` > 70% on >= 200 held-out non-neutral ticks at 10 min (IDM stream running); births 1-4 per 600 translation ticks; revisit consistency > 80% on a hand-checked loop with 2-4 nodes per lap and camera-only ticks appending views (no births); a hand-checked one-way drop yields no reverse edge |
| M2 | teacher loop on 30 min of recorded footage | JSON validity >= 99%; CONTROLS names confirm, pause and at least one camera control correctly; pointing >= 70% on world objects (overlay boxes count as failures); RETRO order-swap agreement on `within` >= 70%; `within == same` on 20 hand-made camera-only clips >= 80% and `within == closer` on 20 walking-toward clips >= 80%; comparative HUD reads of a static counter agree with the schema read >= 95%; measured service times; admission utilization < 0.8 with the STRATEGY window; STRATEGY-ROOT compiles the star counter as root |
| M3 | full live loop (teacher + servo) | full-loop p99 tick < 40 ms with the teacher running; castle entry (verified `place_transition` with `crossing`) within 30 min wall clock in 4/5 cold starts on one pinned version; no re-proposal of that schema without the undone predicate during a 15-min interior stay; no `menu` contract accepted while `ctrl > 0.3`; labeled-clip and IDM stream batch counters nonzero throughout |
| M4 | learned components | `H_eff >= 4` and action-sensitivity < 0.8 within 3 h (gate may open); HUD head coin accuracy >= 95% after 2 h; `acc_pair >= 0.75` after 4 h; grounder IoU > 0.3 after 2 h; `Kappa` validated (`FPR_K <= 0.05` at recall >= 0.5 on >= 100 held-out negatives) within 8 h |
| M4b | actual learning (control) | after 3 h of training, with teacher macros and the servo disabled (the code-level nocontrol confirm reflex and `recover` stay on: they are not learned), the actor enters the castle from a fresh game start within 15 min in 4/5 starts; and over 30-min matched windows with the teacher's guidance it produces >= 1.5x the verified non-place completions of the same process with the actor frozen at its 15-min weights |
| M5 | first course and first root event | painting entry (verified) within 3 h in 3/5 runs; first star within 12 h in 2/3 runs (fail -> 14.1 diagnosis) |
| M6a | teacher-off, retained working memory | after 6 h: three 30-min windows with the teacher off (map, ledger, schema table kept) keep >= 50% of the teacher-on rate of root events + painting entries and >= 60% of non-soft completions, scored offline by the teacher on recorded clips (no leakage) |
| M6b | fresh start, weights + calibration only | map, ledger, narrative, schema table, recurrent state cleared; teacher off; teacher macros and the servo off; the nocontrol confirm reflex and `recover` on; no updates: castle entry within 15 min in 4/5 starts (a `place_transition` confirmed by validated `Kappa`, audited offline) |
| M7 | retention | after 12 h, hard `reset()`: castle entry >= 90% (5 attempts) with teacher macros and the servo off; per-schema anchor KL drift < 10% |
| M8 | second game, same code | open-source shooter with bots: M1-M3 analogs with only `adapter/pc_pad.py` and a brief |

### 13.3 Tests that must exist

`test_twohot_roundtrip`, `test_vtrace_reference`, `test_kl_balancing_freebits`, `test_rssm_shapes_st`, `test_kvring_rope_mask`, `test_kvring_receives_gradient` (a synthetic actor loss produces nonzero grads on MEM parameters and zero on WM parameters), `test_every_group_has_gradient` (one synthetic update: every parameter in every group receives a nonzero gradient from at least one loss; Appendix D is the oracle), `test_planner_anytime`, `test_topomap_directed_no_reverse`, `test_topomap_birth_controller`, `test_ledger_undone_predicate` (three hops inside the destination do not undo; being back in `pre_region` does), `test_ttl_invariants`, `test_shaping_telescopes` (random potentials and segment cuts: `sum_t gamma^t F_t = gamma^T Phi(s_T) - Phi(s_0)`, terminal 0 on completion and death; lose-and-regain sums to the boundary term), `test_static_trajectory_drains_only_boundary`, `test_verifier_typed_evidence` (an unrelated coin never verifies a `place_transition`; necessary conditions without confirmation record soft), `test_kappa_threshold_from_fpr`, `test_place_goal_requires_hops_ge_2`, `test_root_event_time_is_increment_tick`, `test_counter_debounce_and_epochs` (7,8,7,8 counts once; a reset starts an epoch), `test_her_uses_future_node_and_exact_potential`, `test_her_planner_inputs_causal`, `test_qh_backup_propagates_star` (a chain of 8 attempts then a root event: `Q_H` of the first attempt rises by ~exp(-tau/1800)), `test_goal_encoder_distinguishes_targets` (two contracts differing only in target feature give different `gctx`), `test_imagined_termination_matches_real` (an imagined branch with `d_k = 1` credits exactly one completion and zero continuation after it), `test_gate_action_sensitivity`, `test_grounder_parity_flag`, `test_macro_behavior_logprob_zero`, `test_exposure_ambiguity_mask`, `test_publish_state_rebuild` (new weights + rebuilt state equals a fresh forward over the ring), `test_tracker_local_confidence` (a matching object elsewhere in the image never keeps the tracker confident once the target left its window; the checked-in tracker's global-max bug is the regression), `test_tracker_reacquisition_unique_only`, `test_tracker_area_is_component`, `test_servo_units` (log-area prediction: area 0.02 with +0.02 log-area per tick over 5 ticks predicts ~0.0222, not 0.12), `test_servo_picks_approaching_cell` (synthetic per-cell target motion: the servo's argmax raises `Phi_target`; a one-time zoom cell's effect decays to 0), `test_servo_trust_gate_resets_stale_control`, `test_behavior_logprob_override_mask` (servo stick + sampled jump: log mu = log pi_jump only), `test_live_schema_rejects_incomplete_contract`, `test_unconfirmed_completion_pays_zero`, `test_masked_reward_to_preceding_decision`, `test_publish_is_approved_snapshot`, `test_student_candidates_gated`, `test_recover_ttl_wall_clock`, `test_camera_only_ticks_append_views_never_birth`, `test_calibration_excludes_camera_ticks`, `test_nocontrol_requires_feature_ratio` (pressed-vs-neutral motion ratio 3.0 never yields nocontrol however low `ctrl`), `test_pause_controls_masked`, `test_hud_values_only_from_comparative_reads`, `test_retro_order_swap_consistency`, `test_same_goal_is_keep`, `test_menu_guard`, `test_anchor_gate_restores_all_groups` (a failed check restores every group to the last-good copy, up to 20 updates back), `test_completion_cap` (a fourth completion of the same schema+args within an hour pays 0 and shelves it), `test_reset_is_terminal`, `test_admission_control_with_strategy_window`, `test_late_live_tagging`, `test_actor_latency_budget`, `test_action_init_neutral`.

### 13.4 Telemetry

tick p50/p99; tracker lost/reacquired/changed rates; servo `eps_servo`, hand-offs, trust resets, per-sub-factor override fractions; carried-reward count; labeled-clip, HUD-frame and IDM stream batch counters; student-candidate eligibility flag; `L_pred` train/holdout; KL; `H_eff`, action-sensitivity ratio, event log-loss margin, `w_im`; map size, births/min, loc confidence; `Psi` per instance, `acc_pair`, `within == same` accuracy on held-out camera-only clips, `w_v`; `Kappa` FPR/recall, `tau_K`, validated flag; grounder IoU, `p_self`; completions/h by type and confirmation (soft separately); root events/h; attempts/h and outcome mix; `Q_H` calibration; `lambda_prior`; teacher `Delta_live`, agreement, utilization, JSON failures, stale contracts; `ctrl`; dormant fraction, effective rank; anchor KL, restores; entropy per factor; rollbacks; blocked publishes.

---

## 14. Risks, fallbacks, honest expectations

### 14.1 Risk register

| Risk | Likelihood | Detection | Fallback |
|---|---|---|---|
| RSSM over frozen DINO features learns poorly | medium | M4 | continuous or deterministic latent + SPR; the model-free path is always live; imagination simply never opens |
| Assessor noisy early / never reaches `acc_pair` 0.7 | medium in hour 1; low after | `acc_pair` | `w_v` stays 1 (bootstrap potential); place potentials exact; completions typed |
| `Kappa` never validates (too few negatives or poor FPR) | medium | `FPR_K` curve | teacher-off transitions stay unconfirmed and unpaid; teacher-off competence is reported as navigation/counter competence only |
| Grounder too weak for self mode | medium | IoU | `p_self` stays 0; self proposals restricted to place goals |
| Tracker loses the door under occlusion or a camera swing | medium | `lost` rate on tracked instances | servo lost-handling (measured camera control toward `last_dir`); the grounder re-grounds on `visible` when it is trained; the teacher re-boxes on the `lost` trigger |
| `Q_H` uninformative for hours (no root events yet) | certain early | calibration gate | `lambda_prior = 1` keeps the teacher's plan in charge |
| Localization aliasing (rotating camera) | medium | M1 | multi-view nodes; GRU + ring + assessor unaffected |
| 10 Hz too coarse for precise platforming | medium for stars | M5 | `tap_frames`; **20 Hz is a deviation from the stated constraint**, reported as such |
| GPU0 contention | low-medium | M0 p99 | image budgets 70; **a third GPU is a deviation from the stated constraint**, reported as such |
| Teacher server overloaded | low with admission control | utilization | `Delta_live` raised; RETRO starved first; STRATEGY window preserved |
| Continual-learning instability | medium | rollbacks, blocked publishes, `S` blow-ups | full-parameter anchor restore; rollback; rate cap; free bits; two-hot |
| Engineering complexity | high | milestones slip | M0-M3 isolate each new coupling on recorded data first; Build 1 flags defer imagination and interventions |

### 14.2 What to expect (calibrated)

SM64: castle entry within 30 min is the M3 gate, not a prediction (the first live runs without the servo did not achieve it); painting entry in a few hours and a first star within a day are the M5 gates, plausible, not certain (King Bob-omb's throw is the hard case: `state_change` on the boss track plus a `counter` on stars; many attempts; `P_succ` and `Q_H` decide whether to keep trying or switch course). Continued progress with time is the design intent (more labels, more attempts in `Q_H`, a fuller map, an imagination horizon that may open) and is established only by M5's curve and M7's retention, not assumed. PC shooter vs bots: aiming/movement in 1-2 h, kills within a session; human-competitive play is not an hours-scale outcome. GTA-class worlds: driving and navigation to grounded/mapped targets in hours; missions in days, and mission-style root events need the teacher or a validated `Kappa`. Fortnite vs humans: architecture applies; competence in hours is "survives longer"; anti-cheat is a ToS/legal problem outside this design. The LOOK-vs-APPROACH distinction is learned (`within == same` labels on camera clips, `Kappa`, typed transitions), not measured: the servo's effect table classifies controls by their image effect only, and image-space improvement is treated as a proposal, never as evidence of physical progress; M2's zoom-clip check and `Kappa`'s FPR are its evidence.

### 14.3 Deliberately not built

Metric geometry / SLAM / avatar footpoint tracking as a dependency; typed predicate logic and schema decoders; test-time-trained neural memory; a neuralese student->teacher channel; opponent modeling; pixel reconstruction; LLM fine-tuning; savestate exploration; per-game reward code.

---

## Appendix A. Config defaults (`configs/default.yaml`)

```yaml
runtime:
  tick_hz: 10
  tap_frames: 2
  actor_device: cuda:0
  learner_device: cuda:1
  game_device: cuda:1
  publish: {interval_s: 5, source: last_good_approved_snapshot, format: bf16_blob, state_rebuild_ticks: 128, sidecar_scalars: [tau_K, kappa_validated, S, S_H, lambda_prior, w_im, H_eff, w_v, assessor_version], swap: inplace_copy_weights_and_state}
  checkpoint_interval_s: 600
  lag_budget_ms: 100
  rollback: {window_min: 15, min_rate_prev: 3, drop_frac: 0.5, freeze_min: 15, snapshot_every_min: 5, keep_min: 30}
  probe: {hold_ms: 800, release_ms: 400, random_s: 30, repeat_at_s: 75}
  controllability: {ema: 0.9, factor_reselect_min: 10, arm_recheck_s: 60, confirm_tap_period_s: 2}   # thresholds live under perception.idm / perception.nocontrol
  exposure: {dominant_frac: 0.6}
  watchdog: {consecutive_lag_alert: 3, lag_frac_pause: 0.05, pause_s: 30}
  first_learner_update: first_16_aligned_pre_pca_free_window_after_holdout
  tick_graph: {single_cuda_graph: true, max_host_syncs: 1}
  control_hints: {pause_mask: true, probe_confirm_tap_after_pause_hold: true}

perception:
  encoder: facebook/dinov3-vitb16-pretrain-lvd1689m
  long_side: 320
  pca: {patch_dim: 128, cls_dim: 192, desc_cls_dim: 192, desc_mean_dim: 64, fit_at_s: 60, whiten_patches: true, whiten_floor: 0.01, whiten_cls: false, whiten_desc: false, calib_native_fps: true}
  hud: {max_elements: 8, crop_px: 64, feat_dim: 128, store_crops_labeled_only: true,
        change_detector: {mask_ticks: 300, confirm_ticks: 2, rereference_after_read: true}, values_from: comparative_reads_when_teacher_on_else_head, read_before_s: 2, read_coalesce_s: 3,
        source: {label_stale_s: 30, head_entropy_max: 2.0, head_stable_reads: 2, debounce_s: 2, epoch_drop_frac: 0.5}}
  tracker: {softmax_temp: 20, window: 7, area_thresh: 0.6, lost_thresh: 0.5, lost_ticks: 20, changed_ticks: 20, max_targets: 3, max_hazards: 3, F_ring: 100, reject_overlay_frac: 0.5,
            confidence: local_window_max, area: connected_component_of_local_argmax, edge_patches: 2, reacquire: {min_sim: 0.6, margin: 0.1, neighbourhood: 5}, changed_global_max_below: 0.6}
  idm: {input: frozen_delta_grid_4x4, hidden: 1024, stream_B: 256, cold_start_rate_per_s: 10, cold_start_until_s: 600, arm_min_holdout_ticks: 200, arm_x_chance: 2.0, disarm_x_chance: 1.5}
  nocontrol: {ctrl_thresh: 0.15, feature_ratio_max: 1.2, feature_ratio_clear: 1.5, window_ticks: 60, neutral_injection_every: 10, ticks: 30, clear_ctrl: 0.3}
  servo: {space: log_area_cx_cy, area_eps: 1.0e-3, ema: 0.99, persistent_ema: 0.99, persistent_prior_count: 5, hold_ticks: 5, ucb_std_frac: 0.2, std_gains_init: 0.01, eps_start: 1.0, eps_end: 0.2, anneal_min: 60, handoff_rate_ratio: 0.8, handoff_instances: 10, no_progress_s: 20,
          trust: {residual_ema_fast: 0.9, residual_ema_slow: 0.99, distrust_factor: 2.0, distrust_samples: 10, retrust_factor: 1.5},
          lost_camera_s: 20, box_factor_directions: 8, box_factor_magnitude: 0.5, goal_types: [navigate, interact, collect], authority_log: per_factor_override_mask,
          camera_class: {min_abs_dcx_per_tick: 0.05, max_abs_dlogarea_per_tick: 0.02, min_samples: 20}}
  life_lost: {sources: [lives_decrement, vital_zero_then_ctrl_drop_5s, teleport_after_nocontrol_3s], provisional_confirm_s: 10, label_correction: true}

student:
  d: 512
  n_queries: 16
  compressor_blocks: 2
  heads: 8
  z: {groups: 64, classes: 32, unimix: 0.01}
  h: 3072
  action_emb: {per_subfactor: 32, out: 128}
  action_init: {button_bias: [0, -4, -4], stick_center_bias: 2.0, trigger_bias: [0, -4, -4]}
  kv_ring: {len: 128, heads: 8, input: sg_hz, group: MEM}
  planner: {layers_per_loop: 2, loops_infer: 4, loops_train_max: 6, max_nodes: 32, nodes_near_cur: 24, nodes_near_goal: 8, hops_cur: 3, hops_goal: 2, store_inputs: true, her_rebuild_causal: true, group: PLAN}
  goal_encoder: {in_dim: 945, out: 256, group: ACTOR}
  ledger_tokens: {n: 8, d: 256, group: MGR}
  trunk: {width: 1024, depth: 2, shared_aux: true, twin_critics: true}
  grounder: {d: 256, blocks: 2, propagate_labels_s: 3}
  contract_heads: {student_forcing_p: 0.5}
  twohot: {bins: 255, lo: -20, hi: 20}
  flags_dim: 32
  ledger_flags_dim: 16
  groups: [WM, MEM, PLAN, ACTOR, CRITIC, SEM, MGR, ASSESSOR]
  parity_dropout: {hazard_slots: 0.5, extra_target_slots: 0.5}

assessor:
  window_ticks: 8
  d: 256
  blocks: 2
  heads: 4
  lr: 5.0e-5
  bootstrap_prior: {w: 0.2, first_hour_only: true}
  acc_pair_holdout_frac: 0.2
  kappa: {fpr_target: 0.05, fpr_target_root: 0.02, min_holdout_negatives: 100, min_recall: 0.5, positive_verify_sample_frac: 0.10,
          hard_negatives: [timeout_psi_gt_0.7, within_same_under_navigate, cross_instance_pairs, pre_completion_2s]}

potential:
  version_refresh_updates: 2000
  hop_scale: 5
  w_schedule: {start: 1.0, acc_pair_gate: 0.70, min_pairs: 100, step: 0.1, end: 0.0}
  terminal_potential: {completion: 0.0, death: 0.0}
  place_potential_snapshot: newest_per_update

map:
  desc_dim: 256
  directed: true
  max_views: 8
  candidate_ticks: 5
  tau_init_percentiles: {loc: 25, merge: 90}
  calibration_ticks: translation_without_camera
  calibration_window_s: [60, 150]
  camera_only_ticks: {never_birth: true, neighbour_switch_margin: 0.10}
  birth_rate_target_per_600_translation_ticks: [1, 4]
  tau_step: 0.02
  tau_clip: [0.5, 0.95]
  prior_weight: 0.05
  lochead_weight: 0.10
  lochead_enable_cos: 0.7
  visits_count: entries
  teleport: {on_events: [life_lost, nocontrol, reset], jump_min_hops: 6, jump_distance: undirected, jump_max_ticks: 20, provisional_heal_on_traversal: true, verified_transition_traversable: true}
  max_nodes: 4096
  drop_unvisited_after_h: 1
  frontier: {max_visits: 2, dead_end_out_degree_below: 2, young_min: 10, hop_scale: 10, ttl_s: 60, cooldown_min: 10, exclude_hazard: true, min_hops_at_start: 2}
  return_goals: {max: 2, recent_h: 1, ttl_s: 60, min_hops_at_start: 2, cooldown_min: 10, refresh_sources: [root_event, teacher_completion, self_completion]}
  snapshot_interval_s: 5
  landmarks: {live: 4, strategy: 8, include_named: true}

ledger:
  place_transition: {target_area_min: 0.15, lookback_s: 5, min_hops_from_start: 3}
  node_reached_ticks: 10
  node_reached_min_hops_at_start: 2
  node_reached_undone_min_hops: 3
  state_change_ticks: 20
  menu_cleared_ticks: 20
  root: {persist_reads: 2, followup_reads_s: [2, 6], event_time: increment_tick}
  crossing: {only_from_verified_place_transition: true, pre_region_min: 5}
  undone: {place_transition: back_in_pre_region_or_death_or_reset, node_reached: hops_ge_3_finite, counter: never, state_change: never}
  unconfirmed_completion: {reward: 0.0, ends_instance: true, skill_segment: false, records_pre_region: true}
  teacher_verify: {reward_on_yes: 1.0, skill_segment: false}

schemas: {max: 512, merge_cos: 0.8, required_for_self_proposals: false}
skills: {max_segments: 2000, per_schema: 20, segment_s: 30}
anchors: {n: 4096, per_schema_max: 64, holdout: 512, check_every_updates: 20, sample: 256, max_kl_rise: 0.02, restore: all_groups}

teacher:
  model: google/gemma-4-26B-A4B-it
  weights: qat-q4_0
  server: vllm | llama-server
  memory_cap: {vllm_gpu_memory_utilization: 0.75, llama_ctx: 16384}
  image_tokens: {thumb: 70, clip: 140, current: 280, schema: 560, controls: 140, hud_read: 560}
  hud_read: {coalesce_per_elem_s: 3, max_rate_per_s: 0.3}
  live: {interval_min_s: 3, interval_max_s: 30, clip_frames: 6, clip_span_s: 6, stale_commit_window_s: 5}
  retro: {clip_s: 8, frames: 8, recent_frac: 0.8, order_swap: true, primary_label: within}
  verify: {max_per_s: 0.2, min_gap_s: 2, decoding: greedy, sample_code_verified_frac: 0.10}
  strategy: {window_s: 30, every_s: 600, thinking: server_permitting, thinking_max_tokens: 1024, root_bootstrap_at_s: 30}
  hud_change_max_hz: 1
  admission: {live_service_factor: 1.5, util_target: 0.8, util_window_s: 60, raise_frac: 0.25, hud_queue_drop_depth: 2, followup_reads_exempt: true, util_terms: [LIVE, HUD_CHANGE, HUD_READ, VERIFY, STRATEGY]}
  embed_model: google/embeddinggemma-300m
  guards: {max_attempts: 3, shelve_min: 15, ttl_s: [20, 180], stuck_s: 90, stuck_dphi: 0.1, stuck_long_min: 30,
           restart_after_min: 60, restart_cooldown_h: 2, macro_total_ms: 5000, idm_requery_acc: 0.5, phi_trigger: 0.8,
           menu_reject_ctrl_above: 0.3, menu_guard_only_when_armed: true, menu_pause_grace_s: 5, same_goal_keep_iou: 0.3, drop_stick_only_macros_when_tracked: true}
  pointing_probe: {frames: 20, pass_rate: 0.7, som_grid: [8, 5]}
  self_mode: {agreement: 0.8, agreement_ema: 0.9, n_queries: 10, grounder_iou_min: 0.3, critic_disagreement: 0.2, exit_on_regressed: 2, exit_min: 30}
  eps_macro: {start: 0.6, end: 0.1, anneal_min: 30}
  live_progress_label_weight: 0.5

manager:
  hz: 1
  max_candidates: 12
  self_proposals: {raw_intent: 1, nearest_schemas: 2, decode_cos: 0.8}
  student_eligibility: {intent_cos_min: 0.5, min_switches: 50, contract_heads_acc_min: 0.7, grounder_iou_min: 0.3}
  frontier: 3
  return: 2
  epsilon_top3_at_boundaries: 0.1
  switch_hysteresis: 0.5
  min_age_before_switch_s: 10
  keep_bonus: 0.3
  p_intent_temperature: 0.1
  S_H_init: 1.0
  lambda_prior: {start: 1.0, after_calibration: 0.5, calibration: {metric: logloss_root_within_30min_vs_base, min_improvement: 0.10, min_root_events: 3}}
  lambda_self: {before: 0.0, after: 0.7}
  lambda_front: 0.5
  births_factor_div: 2
  succ_weight: 0.2
  shelved_penalty: 1.0
  recover_score: 2.0
  recover: {arm_after_nocontrol_s: 3, ttl_s: 60, ttl_wall_clock: true, escalation: [tap_pause_controls, tap_back_control, forced_live_stuck], expiries_to_stuck_long: 3, expiries_window_min: 10, rearm_cooldown_s: 30, exempt_from_attempt_guard: true}
  gamma_H_seconds: 1800
  backup: max_over_stored_candidates_min_twin
  self_ttl: {factor: 2.0, clip: [20, 180], default_s: 60}
  parity: {p_self_teacher_mode: 0.5, iou_gate: 0.3}
  self_proposal_no_target: downgrade_to_node_reached_or_drop

rewards:
  completion: 1.0
  root_in_local: 5.0
  death: 0.5
  gamma_L: 0.997
  her: {p: 0.3, node_frac: 0.5, k_range: [64, 3000], k_draws: 3, min_hops: 2, critic_weight: 0.5, max_unknown_frac: 0.5, node_completion_ticks: 10}
  masked_ticks: carry_reward_to_preceding_decision

learn:
  B: 16
  T: 64
  T_extra: 1
  burnin: 64
  labeled_stream: {B: 8, clip_steps: 80, pre_ticks: 8, recent_frac: 0.6, kappa_pairs: 16}
  hud_stream: {B: 32}
  skill_batch: {B: 8, T: 32, burnin: 32}
  attempt_batch: {B: 16, recent_frac: 0.3, boundary_latents: rebuild_by_burnin_64}
  mixture_recent_min: 30
  holdout_recent_min: 2
  rate_cap_per_s: {first10min: 1, after: 3, min: 0.5}
  compile_sequential_core: required
  overfit: {ratio_halve: 1.5, ratio_recover: 1.2, compare_same_slice: true}
  lambda: 0.95
  H_max: 12
  imagination: {enabled: gate, every: 500, holdout_windows: 64, copy_ratio: 0.7, min_H: 4, action_sensitivity_max: 0.8, event_logloss_margin: 0.10}
  open_loop: {K: 5, decay: 0.5, starts_per_window: 4}
  entropy: 3.0e-4
  return_norm: {p_lo: 5, p_hi: 95, ema: 0.99}
  loss_w: {pred: 1.0, open: 0.2, dyn: 0.5, rep: 0.1, RL: 1.0, D: 1.0, cont: 1.0, loc: 0.5, idm: 0.5, plan: 0.5,
           hud: 1.0, ground: 1.0, tnode: 0.5, intent: 0.5, contract: 0.5,
           real_ac: 0.5, bc: 0.3, cons: 0.1, qh: 1.0, succ: 0.5,
           psi_within: 1.0, psi_pair_consistent: 0.5, psi_ordinal: 0.25, kappa: 1.0}
  free_bits: 1.0
  vtrace: {rho_bar: 1.0, c_bar: 1.0, segment_boundaries: instance, bootstrap: min_twin_ema}
  bc: {phi_rise: 0.2, beta: 1.0, clip: 3.0}
  opt: {lr_wm: 1.0e-4, lr_mem: 3.0e-5, lr_plan: 1.0e-4, lr_actor: 3.0e-5, lr_critic: 3.0e-5, lr_sem: 1.0e-4, lr_mgr: 1.0e-4, lr_assessor: 5.0e-5,
        wd: 0.01, betas: [0.9, 0.999], eps: 1.0e-8, warmup: 1000, clip_wm: 1000, clip_other: 100, critic_ema: 0.98, qh_ema: 0.98}
  plasticity: {interventions: gated, monitor_every: 500, baseline_updates: 10000, dormant_thresh: 0.01, dormant_sample_steps: 512, dormant_trigger: 0.20,
               rank_trigger_frac: 0.4, targets: [ACTOR, CRITIC], reset_last_layers: 2, recovery_updates: 2000, anchor_gate: 0.02}
```

## Appendix B. Teacher I/O

### B.1 Briefs (examples)

SM64: "Super Mario 64 (N64, lockstep build). Third-person platformer. Objective: collect Power Stars. Start outside Peach's castle; enter through the front door, then enter paintings inside to reach courses; each course has stars. The camera is controlled by the C buttons. Coins restore health; falling in water is safe but wastes time; losing all health loses a life. Menus/dialogs advance with A."

Shooter: "Xonotic (PC, arena shooter) vs. bots, deathmatch. Objective: maximize frags, avoid dying. Mouse look is the right stick; WASD the left stick; RT fires; A jumps. HUD shows health, armor, ammo and score."

### B.2 LIVE output schema (constrained)

```json
{"type":"object","required":["situation","progress","damage","contract","targets","macro","hud_changed","narrative_delta"],
 "properties":{
  "situation":{"type":"string","maxLength":300},
  "progress":{"enum":["regressed","none","partial","achieved"]},
  "damage":{"enum":["none","damage","death"]},
  "stuck_diagnosis":{"type":"string","maxLength":200},
  "contract":{"anyOf":[
     {"type":"object","required":["action"],"properties":{"action":{"const":"keep"}},"additionalProperties":false},
     {"type":"object","required":["action","text","type","success","timeout_s"],"properties":{
        "action":{"const":"new"},
        "text":{"type":"string","minLength":8,"maxLength":120},
        "type":{"enum":["navigate","interact","collect","avoid","survive","menu","explore","other"]},
        "success":{"type":"object","required":["type","completion_evidence"],"properties":{
           "type":{"enum":["counter","node_reached","place_transition","state_change","menu_cleared","teacher_verify"]},
           "elem":{"type":["string","null"]},"k":{"type":["integer","null"]},"node":{"type":["integer","null"]},
           "completion_evidence":{"type":"string","minLength":8,"maxLength":160}}},
        "preconditions":{"type":"array","maxItems":2,"items":{"type":"object","properties":{"at_node":{"type":["integer","null"]},"counter_elem":{"type":["string","null"]},"counter_min":{"type":["integer","null"]}}}},
        "parent":{"type":["integer","null"]},
        "timeout_s":{"type":"integer","minimum":20,"maximum":180},
        "target_node":{"type":["integer","null"]}}}]},
  "targets":{"type":"array","maxItems":3,"items":{"type":"object","properties":{"label":{"type":"string"},"box_2d":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4}}}},
  "hazards":{"type":"array","maxItems":3,"items":{"type":"object","properties":{"label":{"type":"string"},"box_2d":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4}}}},
  "macro":{"type":["array","null"],"maxItems":8,"items":{"type":"object","required":["control","value","ms"],
     "properties":{"control":{"type":"string"},"value":{"type":"string"},"ms":{"type":"integer","minimum":50,"maximum":3000}}}},
  "hud_reads":{"type":"object","additionalProperties":{"type":["number","null"]}},
  "hud_changed":{"type":"boolean"},
  "narrative_delta":{"type":"object","properties":{
     "places_add":{"type":"array","items":{"type":"object","properties":{"node":{"type":"integer"},"name":{"type":"string"},"notes":{"type":"string"}}}},
     "hazards_add":{"type":"array","items":{"type":"object","properties":{"node":{"type":["integer","null"]},"text":{"type":"string"}}}},
     "beliefs":{"type":"string","maxLength":600}}}}}
```
The grammar is deliberately strict: `keep` and `new` are separate branches, a `new` contract must carry text, type, success (with its evidence text) and a timeout, and `targets` and `macro` are required keys (empty list / null allowed). Without this the model answers `menu`/`menu_cleared` with no text, no box and no macro for every goal; `test_live_schema_rejects_incomplete_contract` must keep a `{"action":"new"}` response rejected. Guards enforce: macro total <= 5000 ms; `success.type` consistent with `type` (`collect` -> `counter`; `navigate` -> `node_reached` or `place_transition`); `elem` must exist in the HUD schema; a `place_transition`/`state_change` contract without a target box is re-queried; `justification` and `family` are computed by the guard, never taken from the teacher.

### B.3 System prompt (static, cached)

```
You are the slow planner for an agent playing a video game from the screen with a gamepad. You see short clips, the current frame,
thumbnails of remembered places (with node ids), a narrative you wrote earlier, a list of verified completed goals (from the agent's
ledger; you cannot edit it), HUD readings, and statistics from the fast policy.
Rules:
1. Propose ONE concrete goal achievable in under 3 minutes as an observable outcome, with a checkable success type:
   counter (a HUD number increases), node_reached (a remembered place id), place_transition (crossing into a new area through the
   pointed target), state_change (the pointed object visibly changes), menu_cleared, or teacher_verify (only if none of the others apply).
2. Never re-propose a goal in the completed list unless the agent is demonstrably back where it started (the list says so) or died/reset.
   If the current frame already satisfies the goal, report "achieved" and propose the next.
3. Give a bounding box for the target ([y1,x1,y2,x2], 0-1000) whenever it is visible. Never box HUD elements or screen overlays (icons, counters); box things in the world. Mark dangers as hazards.
4. Do not give steering advice: the agent steers itself toward the box you give. A macro is for button presses (jump, confirm, attack) in control names, open-loop, max 5 s; use one when the policy is stuck.
5. Menus, dialogs, cutscenes: goal type "menu", success menu_cleared, macro with the confirm control.
6. Report hud_changed if the HUD layout changed; the HUD reads you give in LIVE are for your own reasoning (values are taken from dedicated comparative reads). Report damage or death seen in the clip.
7. narrative_delta: short, factual, places by node id. Output only JSON matching the schema.
```

### B.4 STRATEGY-ROOT prompt (t~30 s, no thinking)

"From the brief and this frame's HUD elements, state the root schema: which HUD element(s), if any, increase exactly when the objective progresses (e.g. the star counter), and whether progress can instead only be seen as an event (describe the evidence text). Output `{"root_elems": [...], "root_verify_text": "..." | null}`."

### B.5 RETRO prompt

"Goal: {G}. Clip A then clip B (8 frames each, 1 s apart). For each clip: (1) `within`: comparing the last frame to the first, did the character itself get closer to the goal, stay the same, or get farther (the camera turning or zooming is 'same'); (2) `end_state`: how close the agent is to the goal in the LAST frame: 0 far/not started, 1 some progress, 2 nearly there, 3 achieved; (3) damage or death; (4) a one-line caption. Then `preferred`: which clip ENDS closer to the goal: A, B, or equal." The query is issued twice with the clips swapped; `preferred` is kept only if both answers agree.

### B.6 VERIFY prompt

"Goal: {G}. Success criterion: {completion_evidence}. Image 1 is the moment the goal started; image 2 is now. Has the criterion been met? Answer yes, no, or unknown, with one sentence of evidence."

### B.7 STRATEGY prompt

"Rewrite the narrative (<= 600 tokens) keeping every named place, merging duplicates, dropping stale beliefs. Then: the next 3 goals in order (with success types); goals to shelve with reasons; whether the agent has made no real progress for 30+ minutes and a different approach; whether a full restart is warranted (only if hopelessly stuck for an hour)."

## Appendix C. Pseudocode

### C.1 Actor tick

```python
def tick():
    frame, acks = adapter.get_frame(), adapter.acks(); expo = exposure.resolve(acks, prev_capture_ns, frame.capture_ns)
    X, cls = enc(prep(frame)); F, c, desc = pca(X, cls); F_ring.push(F)
    hud_feat, hud_mask = hudcnn(crops(frame, schema))
    tgt_feat, tfeats, tgt_mask = tracker.update(F)
    node, new_node = topomap.localize(desc, prev_loc_pred)
    g = manager.active()
    ntok, adj, nmask = topomap.neighborhood(node, g.target_node)
    lt_in = ledger.recent_tokens(8)
    flags = pack_flags(g, tfeats[0], nocontrol, lag, g.target_source)
    out, st = student.step(F, c, hud_feat, hud_mask, tgt_feat, tfeats, tgt_mask, g.encoder_inputs, flags, ntok, adj, nmask, lt_in, st)
    hud_vals = hud_source.current(hud_labels, out.hud_head_reads)
    psi = assessor.psi(window_f(c, tgt_feat[0], tfeats[0], hud_vals, hops(node, g.target_node), new_node), g.encoder_inputs)
    effect_table.update(tfeats[0], expo_prev); servo_on = servo.takes_control(g, tfeats[0], eps_servo)
    a = sample(out.pi_dist)
    if servo_on: a.stick = servo.action(effect_table, tfeats[0])
    if macro.active: a = macro.compose(a)
    if nocontrol_suspect and inject_due and not (servo_on or macro.active): a = neutral(); injected = True
    mask = override_mask(servo_on, macro, injected); scripted = mask.any(); cmd_id = adapter.set_pad(decode(a))
    mu_lp = where(mask, 0, out.pi_dist.logprob_per_factor(a))
    verifier.check(g, ledger, hud_vals, topomap, tracker, nocontrol, assessor.kappa, verify_queue)
    replay.append(t, frame, F, c, desc, hud_feat, hud_mask, hud_vals, tgt_feat, tfeats, tgt_mask, a, expo, mu_lp, out.pi_dist.logits, flags, mask, scripted, scripted_source,
                  g.instance_id, node, topomap.view_idx, new_node, topomap.visits[node], (ntok.ids, ntok.feats, adj.bits), g.target_source, cmd_id)
    input_ring.push(F, c, hud_feat, hud_mask, tgt_feat, tfeats, tgt_mask, g.encoder_inputs, flags, ntok, adj, nmask, lt_in, a)   # for the state rebuild on publish
    if hud_label_due: replay.append_crops(t, crops)
    manager.observe(psi, out.V_disagree, out.intent_next, out.contract_heads, ledger, node, t)
    teacher_queue.triggers(psi, ledger, tracker, nocontrol, manager)
    prev_loc_pred = out.loc; ctrl.update(out.idm_logprob_of(a_prev), a_prev)
```

### C.2 Manager (1 Hz)

```python
def decide(t, at_boundary):
    C = candidates(teacher.current(), student_proposal(intent_next, contract_heads, grounder, tnode_head, schemas), topomap.frontier(), topomap.returns(), recover_if_armed(), keep())
    C = [g for g in C if not (g.is_place and hops(cur, g.node) < 2)]
    for g in C: g.gctx = goal_encoder(g.encoder_inputs); g.score = Qn_H(x_H, g) + lambda_prior*(g.source=="teacher" and not g.stale) + lambda_self*p_intent(g) \
                          + lambda_front*g.frontier_rank*births_factor + 0.2*log(P_succ(g)+0.05) - 1.0*shelved(g) + 0.3*(g is keep) + 2.0*(g is recover)
    g_new = eps_greedy_top3(C, 0.1) if at_boundary else (argmax(C) if max_score(C) > score(keep) + 0.5 and active.age > 10 s else keep)
    if g_new is not keep:
        if active: attempts.close(active, "superseded", t_end=t, node_end=cur, ledger_flags_end=flags)
        active = instantiate(g_new, ttl, justification=ledger.justification(g_new), hops_at_start=hops(cur, g_new.node),
                             target_source=grounder if (p_self_draw or self_mode) else teacher)
        attempts.open(active, t_start=t, node_start=cur, ledger_flags=flags, candidates_at_start=C); attempts.link_successor(previous_attempt, active)
    if active.age > active.ttl: attempts.close(active, "timeout"); shelve_or_retry(active); active = None; boundary
    on ledger completion(active, soft=0): attempts.close(active, "success"); boundary
    on ledger completion(active, soft=1): attempts.close(active, "unconfirmed"); attempts_counter += 1 (guard 2); boundary
    on life_lost (final, or provisional surviving 10 s): attempts.close(active, "death", t_end=death_tick); boundary
    on reset: attempts.close(active, "reset"); boundary
```

### C.3 Learner update

```python
def update():
    snap = map_snapshot.latest(); v = assessor_version.current()               # v = (Psi_v params, w_v)
    W = replay.sample(B=16, T=65, burnin=64, mix=(0.5, 0.5), exclude=holdout)
    goals_W = her.resolve(W, snap, p=0.3)                                        # BEFORE any goal-conditioned pass
    Cl = replay.sample_labeled(B=8, clip=80, pre=8, kappa_pairs=16); Hb = replay.sample_hud(B=32); K = replay.sample_skills(B=8, T=32, burnin=32)
    At = attempts.sample(B=16, recent=0.3); Id = replay.sample_idm_pairs(B=256)     # during the cold start idm_only_step(Id) also runs at up to 10/s
    with no_grad():
        st = burn_in(W.burnin, W.snapshot); stK = burn_in(K.burnin, K.snapshot)
        hzA = {n: (burn_in_to(n.t_start), burn_in_to(n.t_end)) for n in At}       # boundary latents rebuilt under the current model
    wm = student.wm_forward(W.train, st)                                         # goal-free: compressor, q/p, GRU, decoder, C_phys, loc, IDM
    pin = W.planner_inputs if not her else planner_inputs_causal(snap, goals_W, W.t)
    gc = student.goal_path(wm.hz, goals_W, pin, snap, ledger.tokens_at(W.t))     # goal encoder -> gctx; ring on sg(hz) -> s'; planner -> p; actor; critics; R_L; D_goal
    with no_grad(): r_L, r_root, segs = rewards.compose(W, goals_W, v, snap, ledger)
    L = wm_losses(wm, gc, W, r_L, segs, snap) + idm_loss(student, Id) + plan_loss(gc, snap) + sem_losses(student, W, Hb) \        # L_RL and L_D use gc.R_L / gc.D_goal under the window's resolved goal
      + 0.5*vtrace_actor_critic(gc, W, r_L, segs, critic_ema) \
      + (w_im*imagine(student, critic_ema, wm.hz.detach(), goals_W, H_eff) if w_im > 0 else 0) \
      + 0.3*filtered_bc(gc, W, r_L) + 0.1*self_imitation(student, K) \
      + mgr_losses(student, At, hzA, ledger, qh_ema) + assessor_losses(assessor, Cl)
    L.backward(); clip_by_group(); step_all_groups(); critic_ema.update(0.98); qh_ema.update(0.98)
    if step % 20 == 0:
        if anchors.check(student): last_good.copy_all(student, assessor, optimizers, critic_ema, qh_ema, sidecar=(tau_K, kappa_validated, lambda_prior, w_im, H_eff, w_v, v.id, S, S_H)); anchors.mark_ok()
        else:                      last_good.restore_all(...); anchors.mark_blocked()          # undoes up to 20 updates in every group
    if step % 500 == 0: w_im, H_eff = gate.measure(student, holdout); plasticity.monitor(student)   # interventions only via the gated procedure
    if step % 2000 == 0: assessor_version.refresh(assessor, acc_pair); thresholds.update_tau_K(assessor, holdout_negatives)
    if time_since_publish > 5 and anchors.last_ok: publish_bf16_blob(last_good.student, last_good.assessor, last_good.sidecar)   # the approved snapshot, never live weights
```

### C.4 Teacher loop

```python
while True:
    job = queue.pop_by_priority(admission)   # followup HUD > forced LIVE > bootstrap (HUD-SCHEMA, STRATEGY-ROOT, CONTROLS) > HUD-CHANGE > VERIFY > STRATEGY(window) > LIVE > RETRO
    msg = build(job, narrative, ledger.done_list(), replay, topomap, stats); tag = (job.instance_id, job.epoch, job.frames)
    js = llm.chat(msg, schema=SCHEMA[job.kind], thinking=(job.kind=="STRATEGY"), max_tokens=budget[job.kind])
    if job.kind == "LIVE":
        contract = guards.apply(js, ledger, topomap, schemas, tag)          # dedup/undone predicate, TTL, preconditions, consistency; may re-query once
        labels.add_live(js["progress"], js["damage"], tag); narrative.patch(js["narrative_delta"])
        if manager.source_still_valid(tag, window_s=5): teacher.set_current(contract) else: manager.add_candidate(contract, stale=True)
        scheduler.update(agreement)
    elif job.kind == "RETRO": labels.add_clips(js); labels.add_pair(js)
    elif job.kind == "VERIFY": verifier.resolve(job.instance_id, js["achieved"]); labels.add_verify(tag, js["achieved"])
    elif job.kind == "HUD-CHANGE": queue.push(HUD_READ(elem, t)) if js["changed"] else None
    elif job.kind == "HUD-READ": labels.add_hud(t, js["before"], js["after"], js["changed"]); maybe_schedule_followups(js)
    elif job.kind in ("HUD-SCHEMA", "CONTROLS"): schema_or_controls.set(js); (queue.push(HUD_READ(e, t)) for e in counters) if job.kind == "HUD-SCHEMA" else None
    elif job.kind == "STRATEGY-ROOT": root_schema.set(js)
    elif job.kind == "STRATEGY": narrative.replace(js); plan.set(js["plan"]); shelve(js["shelve"]); maybe_restart(js["restart"])
    admission.record(job.kind, service_time)
```

## Appendix D. Gradient ownership (every trainable parameter, its group, and the losses that reach it)

| Module | Group | Losses reaching it | Inputs it sees as stop-gradient |
|---|---|---|---|
| compressor, posterior, prior, gru_in, LNGRU | WM | `L_pred, L_open, L_dyn, L_rep, L_RL, L_D, L_cont, L_loc` (through `hz`/`E`) | - |
| aux trunk `A`, decoder, `R_L`, `D_goal`, `C_phys`, loc head | WM | as above (each head its own loss) | `gctx` (for `R_L`, `D_goal`) |
| IDM | WM | `L_idm` (own stream; frozen inputs, so it trains independently of the compressor) | frozen features only |
| KV ring (`s`, `W_k`, `W_v`, `W_q`, gate) | MEM | real-data actor loss and critic loss (through `s'` in `u`; imagined losses see `sg(s'_0)`) | `hz` |
| looped planner (node/special projections, blocks, injection, heads) | PLAN | `L_plan`; real-data actor loss (through `p`; imagined losses see `sg(p_0)`) | `u`, `gctx` |
| goal encoder | ACTOR | actor loss (real, imagined, BC, consolidation) | - |
| actor trunk + action heads | ACTOR | actor loss (real, imagined, BC, consolidation) | `hz` (inside `u`) |
| critics V1, V2 | CRITIC | critic loss (real, imagined) | `hz`, `p`, `gctx` |
| grounder | SEM | `L_ground` | `F` (frozen) |
| target-node head | SEM | `L_tnode` | `A(hz)`, `lt` |
| intent_next | SEM | `L_intent` | `A(hz)`, `lt` |
| contract heads | SEM | `L_contract` | `A(hz)`, `lt`, `e_g_hat` (student-forced) |
| HUDCNN + HUD head | SEM | `L_hud` | - |
| ledger-token encoder, `A_H`, `Q_H1`, `Q_H2`, `P_succ`/duration | MGR | `L_QH`, `L_succ` | `hz` (rebuilt), `gctx` |
| `Psi`, `Kappa`, window encoder `W`, contract encoder `Gc` | ASSESSOR | `L_Psi`, `L_Kappa` | frozen features and contract inputs only |

`test_every_group_has_gradient` runs one synthetic update and asserts a nonzero gradient on every parameter listed here, and zero gradient on WM parameters from the actor and critic losses.

*End of specification.*
