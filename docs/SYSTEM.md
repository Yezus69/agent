# How Squirrel learns: the system map for agents

Snapshot of commit 68586e07 on 31 Oct 2026. Command of record: `lab/cards/L3-upgrade.md`. Numbers come from
`runs/lab/L3-upgrade/20261031-185642` (15 live minutes and its end surgery `surgery/up_end.json`) unless a line says otherwise.

- **Figures:** one image per section in `docs/system/figures/` (`00-overview.png` … `11-reading.png`). Read them to see the charts.
- **Human page:** https://claude.ai/artifact/SeP1ttpnSqkVVWm3TgSdrM (private to the owner). Its source is `docs/system/how-squirrel-learns.html`.
- **Before trusting a number, check what changed since the snapshot:**
  `git log --oneline 68586e07..HEAD -- couch/agent/squirrel.py scripts/squirrel.py couch/agent/judge.py couch/agent/hud.py lab/cards/L3-upgrade.md`
- Zones and distances below use telemetry for evaluation only (charter H1).

## Code map

| Piece | Where |
|---|---|
| Player loop: act, sense, write replay, load weights | `scripts/squirrel.py:883` `loop()` |
| Learner process | `scripts/squirrel.py:784` `learner()` |
| Every flag with its meaning | `scripts/squirrel.py:1024` `main()` |
| Eyes, tokens, lives, counters | `scripts/squirrel.py:44` `Senses`; `couch/perception/encoder.py:51` `Eyes`; `couch/agent/replay.py:21` `Tokens`; `couch/agent/hud.py:120` `Reader`, `:287` `Ledger` |
| Death sense (fade + lives drop) | `couch/agent/climb.py:28` `Sense` |
| Progress pay (records, deaths) | `scripts/squirrel.py:164` `Progress` (`:206` step, `:198` death); start-of-run repay `:323` `repay_records` |
| Pain | `scripts/squirrel.py:252` `Hurt`; `couch/agent/squirrel.py:171` `Health`, `:192` `Pain` |
| Terra, the thinker | `scripts/squirrel.py:422` `Thinker` (`:491` reviews, `:524` star list, `:579` collect, `:649` hindsight); `:357` `relabel`; prompts `couch/agent/judge.py:73` `game_rubric_prompt`, `:81` `game_review_prompt`, `:176` `review_pairs` |
| Network | `couch/agent/squirrel.py:538` `Squirrel`; `:89` `Encoder`; `:113` `RSSM`; `:37` `TwoHot`; optimisers `:589` `make_opt` |
| Replay and exact returns | `couch/agent/squirrel.py:285` `Replay`; `:327` `reward` (writes a reward and adds it, discounted, to G of earlier rows); `:264` `mc_returns` |
| One learner update | `couch/agent/squirrel.py:883` `train_step`; `:961` `ac_step`; `:739` `pawr_targets` (3-s credit); `:815` `contrast`; `:838` `reach_loss`; `:772` `batch` |
| Progress-sense training | `couch/agent/squirrel.py:676` `ps_step`; `:1142` `Judged` |
| Measuring the pull | `scripts/surgery.py` (zones at `:87` `zones_of`) |
| Stick layout | `couch/adapter/base.py:27` `stick_dir` |

## 01 The loop (`figures/01-loop.png`)

- **GPU 2, RTX PRO 5000:** 32 SM64 games in lock-step, ≈26 decisions/s each (2.6× real time, ≈830 frames/s in total). A game restarts every 6 game-minutes and keeps its save.
- **GPU 0, 4090 (player process):** per tick, frames → DINOv3 → tokens → world-model posterior step → actor → pads. Senses write rewards into past replay rows. It loads the learner's weights (`pub.pt`) every 15 s.
- **Replay (shared memory):** 900,000 frames = 28,125 ticks × 32 bodies, about 47 game-minutes per body. Columns: `x` int8 tokens, `a` previous pad, `r` reward, `f` first, `G` exact return, `dead`, `h` held, `pain`, `cnt` counters.
- **GPU 1, 4090 (learner process):** samples the replay, trains, publishes weights every 15 s (≈75 updates).
- **Terra (gpt-6.1-terra via Codex):** reviews rounds of finished lives.
  - Every 120 s, up to 20 lives of at least 60 s: half with the highest sense peak, half at random.
  - Each life goes as 96 frames on 4×3 contact sheets, with the brief and its own star list (`<run>/rubrics/stars<k>.json`).
  - It rates every frame 0–100 toward the nearest star.
  - Each review yields 24 anchor windows and 64 same-life pairs (`judged/c*.npz`) for the progress sense.
  - Lives that began at a restart or a star are relabelled.

## 02 Clocks (`figures/02-clocks.png`)

| Clock | Period or duration |
|---|---|
| Game frame | 33 ms |
| One decision (pad held 3 frames; the hold gate repeats the last pad with p 0.75) | 0.1 s |
| One learner update | ≈0.19 s |
| Pain counts ×10 in the decision credit | first 1 s |
| Imagination horizon (15 steps) | 1.5 s |
| Decision credit window | 3 s |
| Spacing between Terra's rated frames | 1–3.75 s |
| One training window (64 ticks) | 6.4 s |
| New weights reach the players | 15 s |
| Median that sets the paid progress level | 20 s |
| Return horizon (γ 0.997) | 33 s |
| Terra round | 2 min |
| Game restart; records reset | 6 game-min |
| Replay fully replaced | ≈18 min |

## 03 One decision (`figures/03-tick.png`)

- **Perception:** a 320×240 frame goes through DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, 85.7 M weights, frozen, bf16, CUDA graph) → 15×20×768. PCA reduces that to 64 whitened components in int8 (19,200 bytes per frame).
- **World model:** the encoder (3 convs → 3,072) feeds the RSSM: h is a 512-unit GRU memory, z is 32×32 categorical. The state is 1,536 numbers.
- **Actor:** a 25-way stick (5×5: centre, 8 directions at half tilt, 16 at full tilt) plus 7 Bernoulli buttons (A B Z C◀ C▶ C▲ C▼; START is never pressed). The hold gate keeps the last pad with p 0.75; the pad is held for 3 game frames.
- **Paid progress:** the same state feeds the progress sense φ, then a 1-s EMA (α 0.9), then a 20-s median. A payment is written when the median is ≥ 0.5 above the session record.
- **GPU 0 cost per tick for 32 frames:** DINOv3 18.1 ms, everything else 1.2 ms.

## 04 What pays it (`figures/04-pay.png`)

| Signal | Sensed by | Size | L3 15 min | Read by |
|---|---|---|---|---|
| Progress records | progress sense on the state, Terra-taught | rise above the session best, steps ≥ 0.5 (1 unit ≈ 5 Terra points) | 2,599 writes, +1,335 | reward head, G, self-imitation; the 3-s credit reads the raw sense change |
| Terra relabel | Terra's whole-life ratings | replaces the life's progress pay with records of rating ÷ 5 | 84 lives, 570 → 619 | reward head, G, self-imitation |
| Death | lives counter + fade | −1; cuts the return | 61 | reward head, G, self-imitation, 3-s credit |
| Coin | counter reader v2 | +0.1 per new coin per course visit | 123 | reward head, G, self-imitation |
| Star | counter reader v2 | +20 per new star; ends the life | 0 | reward head, G, self-imitation |
| Pain | health head (POWER meter) | −0.125 per wedge; ×10 in the credit's first second | 661 hits, 1,144 wedges | 3-s credit and danger head only (`--pain-out 1`) |
| Curiosity | 8-net ensemble disagreement | normalised, ×0.01 | imagination only | imagined returns |
| Hindsight goals | reach head | a state 0.4–4.8 s later | 25% of imagined starts | imagined returns |

- **Per body per 6-minute session (207 sessions in L3):** progress +6.45, coins +0.06, stars 0, deaths −0.29. Pain is 5.5 wedges per session and is not paid.
- **Worked example:** body 25, review `v004_00_b25`.
  - Terra rated the life 0 on the castle grounds, 24 at the painting jump (45 s), 42 at the foot of the white slope (113 s) and 55 beside Chain Chomp (231 s), then 50 at the gate.
  - The relabel wrote 29 record steps worth 10.6, against 7.2 paid live.
  - Telemetry puts Mario 313 units from the post at frame 62.

## 05 Networks and losses (`figures/05-losses.png`)

**Gradient boundary.** Only rec, rew, the dyn/rep KL and contrast reach the encoder and RSSM. Everything else reads a detached state: actor, critic, outcome, progress sense, pot, danger, reach and the ensemble. In code, `train_step` calls `feat.detach()`, and `ps_pairs` runs `observe_seq` under `no_grad`.

- **World model** (Adam 1e-4, clip 1000):
  - `L = mean_t[‖x̂−x‖²/64 + twohot(r̂, r) + 0.5·max(1, KL[sg(q)‖p]) + 0.1·max(1, KL[q‖sg(p)])] + 1.0·L_contrast + L_reach`
  - Contrast: from a state, an 8-step prior rollout under the real pads must explain the posterior better than 4 shuffled pad sequences.
  - Reach: cross-entropy over 8 classes of time gap.
- **Actor** (Adam 1e-4, clip 100):
  - `L = −mean_{k<15} γ^k[log π·Â + 3e-4·H] + 0.05·L_SIL + 0.05·L_credit`
  - `Â = (R^λ_ext − v_ext)/S_ext + 0.01·(R^λ_int − v_int)/S_int + goal·(R^λ_goal − v_goal)/S_goal`, where each S is the 5–95% range of that return (EMA).
- **Self-imitation:**
  - `L_SIL = −Σ w log π(a) / Σ w`, with `w = clip(G − V_slow, 0, 2)·[G > 0]`.
  - Applies only to fresh decisions, never to held ones.
- **3-s credit:**
  - `y_t = Σ_{k=1..30} γ^{k−1}[death + 10·[k≤10]·pain + γφ_{t+k} − φ_{t+k−1}]`, stopping at a death or restart.
  - `Â = clip((y − pot(s) − μ)/σ, ±3)`; `L = −mean Â log π(a)`.
- **Critic** (Adam 1e-4):
  - Three streams (ext, int, goal), each fitted with `twohot(v, R^λ) + twohot(v, v_slow)` over imagined steps.
  - Plus `1.0·[twohot(v_ext, G) + twohot(outcome, G)]` on real ticks.
  - The slow critic is an EMA (0.98 per update); the slow actor is an EMA (0.99).
- **Progress sense** (AdamW 3e-4, wd 0.05, every 4th update, 64 pairs):
  - `Huber_δ=2(φ(a) − φ(b), (rating_a − rating_b)/5) + 1e-3·φ²`, on pairs at least 5 s apart in one reviewed life.
  - A quarter of each batch comes from the frontier reserve: 32 reviews, kept forever.
- **Side heads:**
  - pot: `twohot(pot(s), y)`, Adam 1e-4.
  - danger: MSE to discounted pain over the next 3 s (3e-4). It steers nothing.
  - ensemble: 8 MLPs, MSE to the next posterior (1e-4).
- **Shared conventions:** two-hot uses 255 bins of symlog over [−20, 20]; γ = 0.997 per tick. The exact return is `G_t = r_{t+1} + γG_{t+1}`, cut at a death or restart, and recomputed whenever a reward is written or rewritten.
- **End-of-L3 values:**

  | Quantity | Value |
  |---|---|
  | rec | 5.03 |
  | rew | 0.026 |
  | KL | 7.47 |
  | contrast accuracy | 0.71 |
  | reach accuracy | 0.84 |
  | entropy | 4.24 of 8.07 nats |
  | critic | 6.03 |
  | exact-return term | 1.34 |
  | sense held-out accuracy | 95.8% |
  | pairs in memory | 13,143 |
  | pot | 1.91 |
  | danger AUC before real hits | 0.89 |

## 06 How the actor changes (`figures/06-improve.png`)

| Path | What it does | Weight | Share of actor step |
|---|---|---|---|
| Self-imitation | raises real presses whose exact return beat the slow critic | 0.05 | 69% |
| 3-s credit | moves real presses up or down by the sense change over 3 s, deaths and pain | 0.05 | 26% |
| Imagination | REINFORCE over 15 imagined steps | 1 | 5% |

- **How a payment reaches presses:**
  - The payment is written about 10 s after the progress that earned it, because of the 20-s median.
  - G then carries it back through earlier ticks at 0.997 per tick (0.55 at 20 s, 0.41 at 30 s) until a death or restart cuts it.
- **What stops repetition:** once the critic expects a payment, `G − V` falls to zero and imitation stops.

## 07 The pull, measured (`figures/07-pull.png`)

Shares of each optimiser's Adam step, by projection (`grads.groups.*.adam_proj` in the surgery JSON):

| Network part | Shares of its step |
|---|---|
| Actor | self-imitation 0.687 · 3-s credit 0.261 · imagination 0.052 · goals 0.0003 · curiosity 0.0000 · entropy −0.0005 |
| Critic | exact returns, outcome head 0.424 · exact returns, critic 0.358 · imagined returns 0.130 · slow anchor 0.089 |
| World model | rebuild tokens 0.534 · dynamics KL 0.231 · reach head 0.129 · reward 0.069 · contrast 0.041 · rep KL −0.004 |

**Surgery flags:**
1. Imagination moves the actor little.
2. The reward head is silent in imagination (max 0.013).
3. Before payments the outcome head does not rise over the 15-step horizon (mean change −0.015 from 6 to 1.5 s before).

**Credit curves** (6,133 payments and 68 deaths in Q4-pay's replay, read with L3 weights):
- **Before a death:** the critic's value falls from 0 at −5.5 s to about −0.8 by −3 s. This is the fall or death animation plus the fade; the death row is written when the screen returns.
- **Before payments:** flat, 1.19 → 1.04.
- **Self-imitation weight:** ≈0.4 before payments, 0 before deaths.

**Zones**, in route order. Share is the share of play; pay is per 1,000 ticks, deaths excluded; value is the critic's value; φ is the progress sense.

| Zone | Share | Pay | Value | φ |
|---|---|---|---|---|
| Castle grounds | 13.5% | 1.98 | 1.04 | −4.96 |
| Inside the castle | 8.2% | 6.77 | 1.64 | −2.72 |
| Fades, painting jump, star select | 0.8% | 8.79 | 1.21 | −1.73 |
| Dropping into Bob-omb Battlefield | 0.3% | 7.48 | 1.17 | −1.13 |
| Battlefield, over 5,000 from the summit | 71.1% | 1.43 | 0.21 | +1.51 |
| Mountain base, height under 1,000 | 5.7% | 0.43 | 0.12 | +1.93 |
| Mountain foot, 1,000–1,450 | 0.3% | 0.88 | 0.12 | +1.95 |
| White slope, 1,450–1,600 | 0.01% | 0.00 | 0.23 | +3.00 |
| Climbing, above 1,600 | 0.2% | 0.65 | 0.15 | +2.72 |

The mountain zones earn 1.5% of the pay.

## 08 Priors (`figures/08-priors.png`)

- **DINOv3 (frozen eyes).** One frame's tokens hold the health display 99.3% of the time; the world-model state keeps it 73.6% (R281).
- **Terra.**
  - Writes the star list. At 0 stars: King Bob-omb, Behind Chain Chomp's Gate, 8 red coins, 100 coins.
  - Rates lives; the ratings train the sense, and its records become pay.
  - Taught the health head.
  - Whole-life reviews gave 130 of 192 course entries against 78 of 192 with the two-moment judge (R237). The sense's rank correlation with Terra is 0.88.
  - **Limits:** about one frame per 1–3.75 s, so it rates places, not presses. Its knowledge reaches the actor only as pay for places already reached. It rates the post 49.5 against 37.1 for the white slope (R301), but the agent had about 30 s within 300 units of the post in 58 Bob-omb body-hours (R300).
- **The brief.** Read only by Terra.
- **Fitted senses (frozen in play).** Lives head; counter reader v2 (96.6% on coins, R297); health head (86% of real hits caught live, R289).

## 09 Compute (`figures/09-compute.png`)

- **Learner bottleneck:** GPU 1 runs flat out at ≈5 updates/s and delivers 11.8 replays per new frame against the 16 asked (`--ratio 16`).
- **One update (186 ms):** world model forward 29, action contrast 14, world model backward 66, imagination and head forwards 44, actor and critic backward 12, small heads 6, unsplit 15 (decoder forward, loss arithmetic, upload, EMA). The progress sense adds 32 ms every 4th update, 21 ms of which re-run the world model without gradient.
- **Backward passes:** six per update, one per optimiser: world model, ensemble, pot, danger, actor, critic.
- **Batches:** each update draws 32 windows of 64 ticks uniformly from the replay. `--focus 0.5` applies only when old stores are mixed in (`--old` > 0), so it has no effect in L3.
- **Per wall-clock hour:**

  | What | Per hour |
  |---|---|
  | Frames played | 3.0 M (≈83 body-hours) |
  | Updates | ≈18,000 |
  | Frames through backprop | ≈37 M |
  | Imagined states | ≈550 M |
  | Sense updates | ≈4,500 (≈290,000 pairs) |
  | Terra reviews | ≈420–500 (≈25,000 tokens each, 17 s median, weekly meter 58 of 80) |
  | Replay turnover | ≈3.3× |

- **Weights:** 39.1 M in total. Curiosity ensemble 12.7, decoder 5.7, RSSM 5.3, critic 2.0 (+2.0 slow copy), reach 1.8, actor 1.6 (+1.6 slow copy), health 1.2 (frozen), reward, outcome and pot 1.2 each, encoder 1.0, sense, danger and keep 0.2 each. DINOv3 adds 85.7 M, frozen.
- **Timing method:** `docs/system/time_update.py`, fake frames with the live shapes. Run it only when no run is live.

## 10 Lineage (`figures/10-history.png`)

- **Birth:** the weights were born offline on 27 Oct (Q3-squirrel-sleep → exact → optimism, 10,000 updates on 740 body-hours of older agents' stored play) and have never been re-initialised.
- **Runs since:**

  | Run | Updates gained | Live body-hours |
  |---|---|---|
  | Q3-squirrel-clone (4,000 offline) | 7,597 | 14.6 |
  | practice3 | 17,791 | 75.2 |
  | practice4 | 19,854 | 86.8 |
  | practice5 ★ R177 | 23,091 | 102.4 |
  | Q3-onelearner | 22,023 | 89.3 |
  | Q3-upgrade | 13,206 | 53.1 |
  | Q3-review2 ★ R237 | 13,312 | 52.9 |
  | Q4-C1 ★ R241 | 40,383 | 155.7 |
  | Q4-pay ★ R262 | 13,530 | 51.4 |
  | L3-upgrade (R300) | 4,606 | 20.7 |

- **Totals:** 185,393 updates and ≈700 live body-hours.
- **Batch mix:** half of each batch came from the old store until practice5 (`--old 0.5`); from Q3-onelearner on, batches are own replay only.
- **Siblings:** L4 and L5 (R301, R302) branch from Q4-pay, like L3.

## 11 What it adds up to (`figures/11-reading.png`)

- The pull points where the pay is: re-running the commute after each restart, which improved (R237).
- Little pull reaches the mountain: 1.5% of the pay, and climbs in about 1.3% of Bob-omb visits, in training and frozen play alike (R302).
- Imagination is nearly idle: it looks 1.5 s ahead, while payments land about 10 s after the progress that earned them.
- The world-model state is shaped by rebuilding DINOv3 tokens and predicting its own dynamics. Terra's distinctions reach only heads that cannot reshape it.
- The learner GPU is saturated.
- `docs/STATE.md` lists the open holes: exploration toward valued places not yet visited, act-level credit, a critic blind to the session record, imagination wrong-signed at the frontier, and the fixed 0.75 hold.

## Proposing an upgrade from this map

- **What to name:** the number on this page the change should move (for example the imagination share of the actor's step, the mountain's share of pay, or the replay ratio), the code it touches (code map above), and the measurement that would show it: the next surgery (`scripts/surgery.py`), frozen reads (`scripts/squirrel_watch.py`), or the zones table.
- **The charter still applies:** `scripts/lab.py prior <terms>`, `docs/FAILED.md` and `lab/ideas.md` first; a card for any run.
- **To refresh the page after a change:**
  1. Edit `docs/system/template.html`. Its text holds L3's typed-in numbers; `build.py` draws the charts from the run directory and the surgery JSON.
  2. Run `~/venvs/gpu/bin/python docs/system/build.py --png` (it rewrites the HTML and the figures; it renders with headless Firefox).
  3. Publish `docs/system/how-squirrel-learns.html` to the artifact URL above.
