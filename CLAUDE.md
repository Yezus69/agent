# SM64 agent — session bootstrap (GOAL-CONDITIONED; A LONG A/B IS IN FLIGHT)

## Read first
1. `docs/architecture-v3-2026-08-11.md` — the single source of truth:
   mission, rings, the learner-in-the-loop design, milestones M0-M5,
   and the complete 10-rule process. When this file and the
   architecture disagree, the architecture wins.
2. `docs/findings.md` — validated empirical facts and operational
   traps. Binding. Do not re-run experiments it already answers.

## Mission (one line)
A general agent that LEARNS to play games from pixels and beats them:
learned policy trained by RL on ring-2 telemetry reward in savestate
practice, claims earned on fresh boots acting from pixels only.
Priors allowed: DINO, Gemma. No hand-written routes or per-star
rewards. Game-specific code lives only in the per-game adapter.

## STATE 2026-08-15: THE ARCHIVE EXPLORER ENTERED THE CASTLE

**Owner directive mid-session (2026-08-14/15): abandon the old stack's
bet, build a NEW solution.** Built and run in one night:
`scripts/core/ge/` — the first Go-Explore-family agent in this repo.
Pixel-only tolerant cells, savestate anchors carrying their discovery
action segments, teleport-restore selection with elite/bias draws,
sticky babble with traversal priors, Gemma yes/no binding as frontier
bias (prompts are data: `ge/prompts/sm64.json`), BC distillation into a
pixels-only policy, fresh-boot evaluation with per-decision film.

**THE RESULT: at 08:03 the agent OPENED THE CASTLE DOOR AND ENTERED THE
LOBBY** — first scene advance by any non-scripted system in this repo's
history — after 3,166,802 decisions of its own exploration from
power-on. Archive: 270,532 cells, 7,067 anchors, deepest lineage 2,859
decisions, every lineage replayable as footage. Fresh-boot cloned
policy: babble 3,226 → BC-t3 8,731 median displacement (2.7x control).
Full record, laws, and generality ledger: findings.md "THE ARCHIVE
EXPLORER". Evidence: `runs/ge/main/` (videos/, report/, eval/).

The new commands:
```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/Scripts/python.exe scripts/core/ge/explore.py --out runs/ge/<name> \
  [--resume] --envs 10 --minutes N --rollout 320 --hold-max 26 \
  --bias-weight 5.0 --recency-pool 400 \
  --bias-prompts scripts/core/ge/prompts/sm64.json
.venv/Scripts/python.exe scripts/core/ge/bc.py --run runs/ge/<name> --steps N \
  --out runs/ge/<name>/bc/<tag>.pt
.venv/Scripts/python.exe scripts/core/ge/eval_policy.py --run runs/ge/<name> \
  --checkpoint <bc.pt>|--arm babble --out runs/ge/<name>/eval/<tag> \
  --envs 6 --ticks 2000 [--video]
.venv/Scripts/python.exe scripts/core/ge/lineage_video.py --run runs/ge/<name> \
  [--anchor N|--deepest|--deepest-scene 9]
.venv/Scripts/python.exe scripts/core/ge/report.py --run runs/ge/<name>
```
Stop: `<out>/STOP`. The archive resumes exactly; params are overridable
on resume and persist. The VLM server recipe below (goal-setter sizing,
`-c 16384 --parallel 4`) serves the biaser too.

**AFTERNOON 2026-08-15: THE LIVE-HARMONY AGENT (`ge/agent.py`) — built,
its laws measured, its learner staged.** One loop, both systems live:
Gemma names/boxes/coaches intent continuously (~4.5 calls/s), the
policy pursues under one telescoped pressure (the named thing grows
and centers). Seven A2C attempts died of six named, fixed diseases
(findings.md "THE LIVE-HARMONY AGENT"); A2C is RETIRED for
arrival-imitation + scarce-scene starts — STAGED, UNMEASURED (owner
stopped the fleet 40 s into its first run). The live agent has NOT
entered the castle/painting by its own locomotion; no capability claim
attaches to it yet. Companion modules: `ge/referent.py` (first box
scoring: surgical at contact range, unreliable at distance),
`ge/gcsl.py` (goal-image learner: 2-h null, pose-domination on
arrival, goal DECKS are the recorded fix), `ge/to_curriculum.py`
(archive -> protected ring + goal bank for the old reward stack).
Resume the staged agent with:
```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/Scripts/python.exe scripts/core/ge/agent.py --run runs/ge/main \
  --out runs/ge/<name> --envs 4 --minutes N --film \
  --init runs/ge/main/bc/bc-t4.pt
```
(needs the VLM server per the recipe below; STOP: `<out>/STOP`).

Old-stack note: `runs/v3/summit-1` (the pre-pivot relaunch) validated
the ring-protection fix mechanically (given=192 held, reasoner_fraction
0.5-0.75) before being stopped on the owner's pivot at 1,214 train
steps. The v3 sections below are the OLD stack's record, kept per doc
discipline until the owner rules on its future.

## SUPERSEDED STATE 2026-08-13: THE ADVANTAGE BRIDGE IS BUILT AND ITS GATE REFUSED

**Counterfactual Semantic Advantage Distillation** was built end to end
this session: fork -> judge -> distil -> steer, six new modules, five new
golden suites, 42 suites green. **THE JUDGE CAME BACK AT CHANCE, SO NO
STEERED ARM WAS RUN.** Full record in findings.md.

| | n | accuracy | 95% CI |
|---|---|---|---|
| all calibration | 93 | **0.527** | [0.425, 0.628] |
| movement-matched | 73 | 0.534 | [0.420, 0.649] |
| **aim-vs-walk (the gate's family)** | 20 | **0.500** | [0.281, 0.719] |

Continuous test (m against the signed margin, 93 pairs): **Spearman
-0.046, permutation p = 0.67.** A_phi held out BY FORK: 0.538 against the
judge. The pre-written gate -- A_phi must prefer WALKING over STANDING by
a margin excluding chance -- REFUSES, and the verdict A/B in
`runs/v3/csad-preregistration.json` is unspent. `steer_lambda` stays 0,
and 0 is bit-identical to this stack without the bridge.

**THIS IS THE FOURTH RANKING TASK THIS REASONER HAS BEEN GIVEN AND THE
FOURTH IT HAS DONE AT CHANCE.** Naming and binding work (~0.9); ranking
does not. Do not build the fifth without changing the OPERATION, not the
budget: more pairs at 0.527 buys a tighter interval around chance.

NOTHING IS RUNNING except the VLM server, on GPU **index 2** (verified by
joining its OS pid to the gpu uuid) at `-c 96000 --parallel 6`. Kill it
if the GPU is wanted. No fleet is up; GPU 1 is free for a learner.
`runs/v3/STOP` and `runs/v3/ABORT` are deleted.

**THE SERVER'S CONTEXT MUST BE SIZED PER SLOT.** `-c N --parallel K`
gives each call N/K tokens for prompt AND generation, and a thinking
judge call needs 12,000-16,000. Sized wrong the symptom is not a short
answer, it is an EMPTY one -- and the model rehearses "ANSWER: A" inside
its own reasoning, so a naive parser reads a confident number off a call
that never answered. Read the CUDA-ordering trap in findings.md too: the
wrong incantation puts a 14.6 GB model on the 11.2 GB monitor card.

### THE BRIDGE, IN ONE PARAGRAPH
In two copies of a game with the stick codes swapped, the reasoner's
pixels, prompt and hidden states are identical and the correct action
differs -- so NO static quantity computed from a frame can ground an
action, and this repo's four attempts to get one out of a frame are all
refuted. `rl/fork.py` runs small controlled experiments instead (one
savestate, K action chunks, K continuations); `rl/judge.py` asks Gemma
which CONSEQUENCE is better, never showing it a controller code;
`rl/advantage.py` distils the answers into A_phi(h,u) with Bradley-Terry;
`rl/steer.py` reweights chunk proposals drawn from the policy's own
actor. Siblings share the fork's camera state, so the pose domination
that killed per-frame scoring cancels in the difference. Native reward
stays the only objective.

### NUMBERS THAT BIND THE NEXT SESSION
- **A complete thinking call: ~120 s, ~11,300 tokens at 11 images.**
  8-way concurrency buys only ~1.9x aggregate (~176 tok/s, GPU 32%).
  Dropping to 8 images shortened the THOUGHT to ~2,900-6,300 tokens.
  Steady state: ~285 s/pair, ~25 pairs/hour at 6 slots.
- **THE POSITION BIAS DOMINATES: b = +2.2 to +6.0 against |s| = 0.46 to
  1.63**, and every pair emits "A" in both orders. One unsymmetrised call
  is mostly presentation order. The literal "sign-unstable => discard"
  rule therefore refused **100% of pairs**, including a calibration pair
  the judge got right -- it is now reported, not enforced
  (`JudgeSettings.refuse_unstable` restores it).
- **Fork harvest: 606 forks in 10.1 min at horizon 40, 0 restarts**,
  yielding **228 calibration pairs** (163 movement-matched, 58
  aim-vs-walk, **7 death**). Deaths are scarce, so `kill_check` returns
  `insufficient_strong` here and reports the weaker directional evidence
  beside it rather than a pass, a fail, or a silence.
- Three defects the first smoke found: every perturbation was the same
  kind (528 grafts, 0 holds); the policy's own actions were unmasked so
  42 of 264 forks left the course through the menu; forks were minted
  from already-dying states. All fixed, all golden-tested.

### WHAT IS ON DISK, UNSPENT
- `runs/v3/forks/h40` (606 forks, 4 s branches) and `runs/v3/forks/h80`
  (449 forks, 8 s) — **1,055 controlled experiments, JUDGE-AGNOSTIC**. A
  different judge or a different presentation re-labels them for the
  cost of the calls; the emulator work does not have to be redone.
- `runs/v3/labels/h40` (150 judged pairs, 108 usable) and
  `runs/v3/csad-result.json`.
- `runs/v3/advantage/h40.pt` — fitted, and **NOT AUTHORISED FOR USE**.
- The h80 corpus is UNLABELLED, so "at any horizon" was never actually
  ranged over; only 4 s was measured.

### WHAT WOULD MOVE IT (change the operation, not the budget)
Ask the reasoner to BIND rather than RANK — "is the player closer to the
thing in this picture", once per branch, which is the ~0.9 operation —
and take the difference of two bindings instead of one comparison. Or
larger frames. Or a horizon long enough that two branches end somewhere
visibly different rather than a few hundred units apart.

### THE RESULT: a null on the objective, and one falsification that counts

Two 330-minute arms, identical except `goal_selector`, both drawing from
the SAME frontier candidate set (`runs/v3/long-novelty`,
`runs/v3/long-reasoner`, comparison in `runs/v3/long-comparison.json`,
pre-registration in `runs/v3/longrun-preregistration.json`).

- **scene advances 0 vs 0** at 14,676 / 14,779 train steps. The target of
  record was not reached in eleven hours. THIS IS THE HEADLINE.
- **The coverage collapse did NOT reproduce and the direction REVERSED:
  novelty cells 10,187 vs 13,362, B is 1.31x A** against a pre-registered
  falsification bar of 0.8x. Twice before a reasoner-treated arm explored
  LESS (-54%, -29%). Restricting candidates to the edge of experience is
  what changed, so the collapse was a property of THE CANDIDATE SET.
- External reference (the mined castle-door portal, which neither arm is
  paid to approach): closest ever **A 1,583 vs B 429** units, against
  5,853 / 6,122 in the previous goal A/B. Noisy: a min over ~31.6k
  sampled frames, n = 1 per arm.
- **The treatment was quarter-strength.** `reasoner_fraction` 0.240 -- 48
  picks by binding, 149 deferred to the control rule because the
  objective was visible from no frontier state. A null between "the
  control" and "the control 76% of the time" is weak evidence.
- Neither arm learned: goal-reaching falls across quarters in both.

### READ BEFORE THE NEXT LONG RUN
1. **Both arms lost their whole seeded curriculum** (`given: 0`, all 64
   replayed deep-scene start states evicted by ~hour three). Arm B ran
   `ring_protect_given=false` DELIBERATELY so it matched arm A. The fix
   is in and defaults True; the next long run must use it.
2. `episode_max_ticks` still DEFAULTS to 600 and must be set to 1200.
3. The VLM must be pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
   VERIFIED by joining its OS pid to a gpu uuid. It spent 8.5 hours on
   the 11.2 GB monitor card with a 14.6 GB model before anyone checked
   properly, and every goal proposal was timing out by the end.

### What changed on 2026-08-12, and why

Three dense progress mechanisms were built here, each aimed at the
obstacle in front of the agent at the time: visual prominence for the
lawn (REFUTED at range — an orientation signal is satisfied by aiming),
a displacement ratchet for locomotion (satisfied by FALLING; five hours
of it taught the agent to live in the moat), and scene-transition
portals for doorways (WORKS — 8079 -> 235 units in 22 minutes — and
CEILINGED, because a scene-graph climber carries zero information about
anything inside a scene, and the first star is at the top of a mountain
with the scene channel constant the whole way).

The shared defect was never the quantity chosen. **THE POLICY HAD NO
GOAL INPUT**, so nothing in its observations distinguished one objective
from another and every new objective needed new reward code. That is the
failure signature to never repeat.

**THE ACCEPTANCE TEST FOR EVERYTHING NOW IN THE TREE, and hold every
decision against it: a NEW OBJECTIVE MUST COST DATA, NOT CODE. Porting
to a second game must still cost nothing beyond the adapter.**

### The general mechanism (built, offline-probed, live-smoked)

- **A GOAL IS A PICTURE** (`rl/goals.py`): an image, the ring-2 state it
  was captured at, and its provenance. Only the image reaches the
  policy. `PolicyObservation` now carries a FIELD WHITELIST and every
  field is constructively proven to be a uint8 image and to refuse
  telemetry-shaped values. A new objective is a new picture.
- **HINDSIGHT MANUFACTURES GOAL-DEPENDENT DATA.** Every sampled window is
  relabelled with a state the agent actually reached in it, which finally
  answers the five-times-measured finding that goal-conditioned behaviour
  never emerges without goal-dependent data. A relabelled goal is a frame
  from the window itself, so it is a POINTER and costs no memory.
- **A LEARNED REACHABILITY METRIC** (`rl/reach.py`): d(s,g) in expected
  DECISIONS, a quasimetric by construction (IQE head), trained by QRL —
  the only thing asked of the data is that consecutive decisions are one
  decision apart, and maximising the spread of everything else under that
  constraint recovers SHORTEST-PATH distance. Scene crossings are
  ordinary edges, so ONE metric spans a scene graph and SUBSUMES the
  portal potential rather than sitting beside it.
- **THE WORLD MODEL STAYS GOAL-AGNOSTIC.** Dynamics do not change because
  the agent wants something, so one world model serves every goal; the
  goal conditions the reward head, continue head, critic and actor and is
  held constant through imagination.
- **GEMMA IS THE GOAL-SETTER** (`rl/goalsetter.py`): elicit objectives
  generically, GROUND each against the agent's own frames, box the thing,
  emit the frame as a goal. It never ranks. `config.goal_selector`
  switches between `novelty` (the control) and `reasoner`, and nothing
  else in a run differs — that is the A/B.

### THE KILL-PROBE RESULT (offline, 3.20M logged decisions)

Criteria written before the numbers. Full table in findings.md.

- **C4 THE MOAT, Euclidean-matched to 0.3%**: water states read 439
  decisions from the castle door, states level with it 148. Ratio 2.96 at
  30k steps, **3.29 at 60k**, permutation p = 0.0005. Euclidean's own
  ratio after matching is 1.00 by construction.
- **C6 GROUND TRUTH** (written AFTER C3 failed, disclosed as such): of
  3000 matched water states, **ZERO** were ever on a trajectory that
  reached the door, against 3.57% of the level ones.
- **C3 FAILED AS WRITTEN** (learned 0.687 vs Euclidean 0.689) and the
  criterion had no discriminating power: every state with transit ground
  truth is on the open lawn, where Euclidean already IS the truth. The
  metric MATCHES Euclidean where Euclidean is right and departs from it,
  correctly, where it is wrong.
- **Cold start on 5% of the runs makes the moat result STRONGER (6.57).**
  The corpus is an accelerant, never a dependency.

### THE NEW MECHANISMS (built, tested, live-smoked 2026-08-12)

- **`rl/replay.py`** — replay a logged trajectory back into a live
  emulator. `probe` measures determinism; `mint` produces (savestate,
  frame, state) triples plus a droppable `SavestateRing` and a loadable
  `GoalBank`. `--rare-scenes N` spends the disk where the corpus's OWN
  scene channel is thinnest (generic; a one-scene game makes it a no-op).
- **`rl/frontier.py`** — the candidate set, from three generic
  quantities over the adapter's channels in the novelty reward's own
  cells: EXPOSURE (empty axis-neighbours; the hard filter), DEPTH
  (distance from the boot anchor in the learned metric's EXPECTED
  DECISIONS; the ranking), RARITY (visit count; the tie-break).
- **`goalsetter.FrontierGoalSetter` + `NoveltyChooser` / `BindingChooser`**
  — one candidate set, two choosers. `config.goal_supply` picks the
  supply, `config.goal_selector` picks the chooser: TWO switches, because
  the last A/B moved both and could attribute neither. `BindingChooser`
  spends the reasoner on binding only and DEFERS to the control rule when
  its objective is visible from no frontier state, reporting
  `reasoner_fraction` so a silently-untreated arm is visible.
- **`rl/tripwire.py`** — the pre-registered kill conditions, in a
  separate process so the instrument does not go blind with the thing it
  measures. Each one is golden-tested to FIRE on the failure it was
  written for.
- **`GameAdapter.policy_action_mask`** — heads the POLICY may not vary.
  See "the menu button" below; this one would have wrecked the long run.

### THE MENU BUTTON (the finding that cost the least and saved the most)

Seeded into a course from replayed savestates, the agent left it **43
times in 53 episodes**. One shared random action stream replayed four
times with one button masked out of each, 600 decisions: all buttons →
left at **398**; no A → **52**; no Z → **318**; **NO START → never left**.
The cheapest scene change in the game is the pause menu, available from
any position, and it undoes every course entry the agent will ever make.
Fixed generically (adapter declares, `vecenv` pins in the PLAY branch
only, so the reset script keeps the button its whole job needs). After
the fix: **0 exits, full-length episodes, 2.7x the coverage rate.**

Unspent ingredients, still true:
- 258,240 in-world decisions WITH pixel frames on disk (inventory below),
  and now, via exact replay, EVERY logged decision's frame is obtainable
  as a genuine consecutive transition rather than a stride-20 sample.
- The distilled prominence potential is valid where referent scale ~
  distance, i.e. CLOSE. Refuted only at range.

## State (2026-08-12 — GOAL-CONDITIONED, PROBED OFFLINE, SMOKED LIVE)

### The commands
```
.venv/Scripts/python.exe scripts/core/rl/fork.py harvest \
    --out runs/v3/forks/<name> --minutes 10 --envs 8 --horizon 40 \
    --branches 4 --policy-branches 2 --prefix-min 40 --prefix-max 120 \
    --ring runs/v3/long-novelty/rings/explore \
    --policy runs/v3/long-novelty/checkpoints/latest.pt --shard 64
.venv/Scripts/python.exe scripts/core/rl/label.py plan \
    --forks runs/v3/forks/<name> --portals runs/v3/portals/portals.json
.venv/Scripts/python.exe scripts/core/rl/label.py run \
    --forks runs/v3/forks/<name> --out runs/v3/labels/<name> \
    --portals runs/v3/portals/portals.json --hours 5 --concurrency 6 \
    --calibration-every 2 --max-tokens 13000 --context-frames 2 \
    --clip-frames 3 --thinking 1
.venv/Scripts/python.exe scripts/core/rl/advantage.py fit \
    --forks runs/v3/forks/<name> --labels runs/v3/labels/<name> \
    --out runs/v3/advantage/<name>.pt --steps 3000
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> \
    --minutes 45 --set advantage_path=runs/v3/advantage/<name>.pt \
    --set steer_lambda=1.0 --set episode_max_ticks=1200
```
The VLM server for the judge (16,000 tokens per slot; verify placement by
joining its OS pid to a gpu uuid):
```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 llama-server.exe \
    -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj> --port 8090 \
    --jinja --device CUDA0 -ngl 999 -c 96000 --parallel 6 --cont-batching
```
```
.venv/Scripts/python.exe scripts/core/rl/replay.py probe --corpus runs/phase2/campaign \
    --runs 0 --ticks 5000 --out runs/v3/replay/<name>
.venv/Scripts/python.exe scripts/core/rl/replay.py mint --corpus runs/phase2/campaign \
    --run-ids <a,b,c> --ticks 9000 --every 30 --rare-scenes 2 --out runs/v3/replay/<name>
.venv/Scripts/python.exe scripts/core/rl/tripwire.py --run runs/v3/<name> [--halt]
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 330 \
    --set goal_supply=frontier --set goal_selector=novelty|reasoner \
    --set reach_path=runs/v3/reach/probe-final.pt \
    --set goals_path=runs/v3/replay/deep/goals96 --set ring_capacity=192 \
    --set episode_max_ticks=1200 --set portal_targets=false \
    --set reward_scene_bonus=5.0 --set goal_refresh_ticks=2400
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 30
.venv/Scripts/python.exe scripts/core/rl/practice.py --run <name> --minutes 30 \
    --set goal_selector=reasoner --set reach_path=runs/v3/reach/probe-final.pt
.venv/Scripts/python.exe scripts/core/rl/reach_probe.py --corpus runs/phase2/campaign \
    --corpus runs/core/c1 --goal-portals runs/v3/portals/portals.json \
    --goal-scene 16,1 --out runs/v3/reach/<name>
.venv/Scripts/python.exe scripts/core/rl/reach_probe_visual.py --corpus runs/phase2/campaign \
    --goal-portals runs/v3/portals/portals.json --out runs/v3/reach/<name>
.venv/Scripts/python.exe scripts/core/rl/seed_portals.py --corpus <dir> --out <json>
.venv/Scripts/python.exe scripts/core/rl/compare.py --a runs/v3/<a> --b runs/v3/<b>
.venv/Scripts/python.exe scripts/core/rl/claim.py --checkpoint runs/v3/<name>/checkpoints/latest.pt --boots 20
```
Baselines: `claim.py --arm random|babble --boots 20`. A claim run picks
up the goal bank beside its checkpoint automatically.
Gemma: `llama-server.exe -m <gemma-4-26B-A4B Q4_0.gguf> --mmproj <mmproj>
--port 8090 --jinja --device CUDA0 -ngl 999 -c 16384 --parallel 4`
(sampling params in findings.md). It is needed DURING a
`goal_selector=reasoner` run — put it on the 4090 the learner is not
using, and keep it up for the control arm too so the two arms differ in
one thing only.
Green: `.venv/Scripts/python.exe scripts/core/tests/run_all.py`
→ "ALL GOLDEN TESTS PASS (36 suites)".

**INJECTING A REPLAYED RING**: drop it in BEFORE the session starts —
`mkdir -p runs/v3/<run>/rings && cp -r runs/v3/replay/deep/ring
runs/v3/<run>/rings/explore`. `SavestateRing.save()` deletes every
`entry-*.state` before rewriting and practice re-saves at every
checkpoint, so a late injection is silently lost. Raise `ring_capacity`
above the injected count or the run's own mints evict them FIFO.

### THE GOAL A/B: RUN, AND IT IS A NULL AGAINST THE REASONER
`runs/v3/ab-novelty` vs `runs/v3/ab-reasoner`, 30 min each, 8 instances,
identical config except `goal_selector`. Scored by `compare.py` on a
reference NEITHER ARM PRODUCED (the mined castle-door portal).

- **closest to the reference: A 5853, B 6122.** The control got closer.
- **scene advances 0 vs 0**, binomial p = 1.0.
- **the reasoner arm explored 29% less** (novelty cells 917 -> 651,
  median radius 327 -> 201) — which REPLICATES the 2026-08-11 prominence
  A/B's signature exactly. Twice now, a run given the reasoner's
  construct has narrowed its own coverage.
- The mechanism worked: 140 objectives elicited, 51 grounded, 21 emitted,
  7370 VLM calls, 0 failures. It was a treated arm, not a silent control.
- n = 1 per arm. This does not refute the reasoner; it says there is no
  evidence it helps at this budget and the direction is against.

The arms CANNOT run concurrently as separate processes —
`src/sm64rl/backend2.py` takes a named singleton mutex per PYTHON
PROCESS — so a repeat costs two slots, not one.

### THE INTER-SCENE MECHANISM (built, measured, ceilinged — see the top)
The previous session killed the visual-prominence potential and wrote
the law: a visual signal at distance is an ORIENTATION signal, and an
agent satisfies it by AIMING. The next mechanism needs a term that pays
for LOCOMOTION, or a referent that grows as the agent moves.

**PORTALS invert the question.** Instead of asking a reasoner WHERE TO
GO, ask the GAME WHERE IT HAS EVER CHANGED. Whenever the adapter's
discrete scene channel changes between two decisions — in this run, or
in any logged experience — the state one decision earlier is a PORTAL.
Then `Phi(s) = -||pos(s) - pos(portal)|| / scale` has a gradient of
constant magnitude at every distance, points along the ground, and the
camera cannot move it by one unit. It pays for locomotion and nothing
else. `rl/portals.py` is game-agnostic; it needs only the scene channel
and the position channels, so it moves to game 2 with the adapter.

Rule 3 holds: nobody types a coordinate. A portal is mined by generic
code from the game's own telemetry record of its own state changes,
exactly as a savestate ring is mined from the agent's own play.

**The numbers that made it buildable** (all in findings.md):
- spawn (-1328, 260, 4664), deterministic; castle door portal
  (-0.5, 803, -3286.9); **8079 units apart**. Two independent corpora
  agree to 1.1 units (n=162 merged).
- The interior->Bob-omb Battlefield portal is in the logs too:
  (-5197, 307, -292), n=4+2. The route the mission names already exists
  as data.
- The straight line spawn->door is walkable: over 39 waypoints the
  nearest ever-occupied position is 167 units away on average.

**Three mechanical defects found and fixed** (each would alone have
been enough to produce the zeros):
1. `episode_max_ticks` was 600. The scripted baseline needed **min 786,
   median 926** decisions from first in-world tick to reach the door.
   No policy could have done the task inside the episode it was given.
2. Potential shaping with `gamma < 1` and `Phi = -d/scale` pays
   `(1-g)*d/scale` FOR STANDING STILL, proportional to distance from
   the target: +0.048/decision at the old settings, the size of the
   whole novelty bonus, pointing away. New `reward_shaping_gamma = 1.0`
   makes the sum telescope exactly.
3. The reward ratio was backwards: directed travel was worth ~2-3x
   wandering. It is now ~100x (scale 100, novelty .01).

**New generic primitives** (all off by default, all in findings.md):
`reward_displacement_weight` (locomotion ratchet — the cold-start half,
how an agent finds its FIRST portal), `approach` ring minting (the
reverse curriculum's ladder, bounded to ~40 mints by its own margin
rule), `terminate_on_new_scene_only` (walk THROUGH a known door, so one
episode can chain grounds -> castle -> course), `spawn_start_fraction`
(a share of episodes start where ring 1 starts), and fleet stagger.

**Honest disclosure.** `runs/v3/portals/portals.json` was seeded from
pre-existing logs, some produced by the frozen scripted BASELINE. That
is training data (ring 2/3), not competence: `summary.json` reports
`portals_seeded` separately from `portals_from_this_run`, and no
capability claim may credit a seeded portal. The seed is an accelerant,
not a requirement — the displacement ratchet plus novelty is the
cold-start path, and it is untested.

### Accelerants for the INTER-SCENE term (parked; the ceiling is above)
1. **Longer.** 15 h is ~46k train steps. DreamerV3 results are 100k-1M.
2. **Savestate seeding by replay.** The phase2 logs carry `control`
   [T,3] — the exact controller state per decision from power-on. If
   replay is deterministic (UNTESTED), replaying to tick T and SAVEB
   gives a ring of start states at chosen distances from the door,
   including inside the castle and at the BOB painting.
3. **World-model prefill.** `agent.replay.add(...)` is public and m0.py
   already does it. 258,240 in-world decisions with an actual pixel
   frame on disk (see inventory), plus actions and telemetry. Caveat:
   the live loop overwrites the prefill after `capacity` transitions
   per env, and sequences must be written contiguously into one env row.
4. **An interior prominence potential.** The law says prominence works
   where referent scale ~ distance, i.e. INSIDE a room. The castle
   interior corpus has the frames. Distil there, use the portal
   potential for the long range and prominence for the short.
5. **Gemma as the tie-break over portal destinations.** Naming + binding
   are its measured strengths; ranking is at chance. Give it decks of
   frames from each destination, have it name them, bind an elicited
   objective ("the first course a player should attempt"), and let it
   choose which portal the Director funds. UNBUILT.

### What is still refuted (do not revive without a new argument)
- A POINT target from binding a reasoner's words to frames.
- A POSITIONAL FIELD from per-frame VLM scores (R^2 .014, p .03-1.00).
- Cell-averaging to marginalise the pose out (never beats the null).
- The distilled prominence potential AS A NAVIGATION SIGNAL at range
  (|corr(phi, position)| <= .095; the with/without A/B moved the
  objective not at all and halved exploration).
- Open-ended "which of these shows the way onward" (chance, 5 draws).
What SURVIVED and is reusable: recognition (6/6), naming, GROUNDING AS
FILTER, the landmark/target split, spread-based referent selection, and
distillation at Pearson .94 for 4.2 ms/vec-step.

### M0 numbers (runs/v3/m0/, measured on the real emulator)
- Throughput, headless, IN-WORLD: 378 dec/s at 1 instance, 561 total
  at 4, 631 total at 8. Throughput is NOT the constraint.
- Savestate: SAVEB p50 3.7 ms, LOADB p50 3.4 ms, 6.6 MB payload.
- Reset script: 20/20 power-on → standing in the world, median 492
  decisions.
- Learner side: the DreamerV3 train step is KERNEL-LAUNCH bound. At
  96x96: 32x64 → 899 ms / 2277 replayed steps/s; 48x64 → 799 ms / 3844
  (11.2 GB peak). **batch_size 48 is now the default in flight** —
  measured 787 ms live. The GPU sets the practice rate: ~62 env
  transitions/s and ~0.86 train steps/s at 8 envs.

### Algorithm: DreamerV3 (committed)
Architecture §5's default. PPO + recurrent policy remains the named M1
pivot if Dreamer stalls.

### Ring discipline, enforced structurally
`PolicyObservation` (rl/ring2.py) has exactly one field: pixels.
Telemetry travels a separate named channel opened by declared consumer
(`batch.telemetry.open("reward_adapter")`), and a golden test
statically proves `rl/learner/` never imports telemetry, an adapter, or
a game. Rules 4 and 7 are test failures, not promises.

### Known tuning items (still open)
- **`episode_max_ticks` DEFAULTS TO 600 AND SHOULD BE 1200.** findings.md
  records the fix ("Now 1200") but the default in `rl/config.py` was
  never changed, so every run must pass `--set episode_max_ticks=1200`
  or silently get episodes half the length the measurement demanded.
- **REPLAY-BUFFER PREFILL FROM THE CORPUS IS UNBUILT AND UNMEASURED.**
  The owner's prefill-vs-no-prefill ablation was NOT run this session,
  so prefill is EXCLUDED rather than trusted. findings.md carries the
  exact recipe for running it now that replay is exact.
- The reasoner arm's call budget is `GoalSetterSettings()`, hardcoded in
  `practice.py`. With 24 candidates x 3 votes x 4 objectives it is ~300
  calls per refresh, which is why `goal_refresh_ticks` must stay well
  above the time that takes or the async setter simply skips and the
  treated arm quietly gets fewer proposals than the control.
- ~34% of goal offers are refused as ALREADY SATISFIED (60 of 237 in arm
  A; 18 of 30 in the 8-minute frontier smoke). Not yet tuned.
- FIXED 2026-08-12: a seeded metric no longer keeps the unachievable
  tolerance it was trained with. `ReachMetric.load` retunes the dual to
  the build defaults and resets a multiplier learned under a constraint
  that no longer applies; measured live at `reach_lambda` 1.47 and
  `reach_local` 0.92 where the old path pinned at 100 and drifted to
  0.40. `retune=False` reproduces the old behaviour.
- The reachability metric is MONOTONE BUT COMPRESSED — it predicts ~141
  decisions where the truth is 380 (slope 0.28 at 30k, 0.21 at 60k). Fine
  for a potential, wrong as a literal count. `goal_reach_scale` absorbs it.
- `RewardSpec.goal_clip` has no Config field: it always equals
  `reward_clip`. Reachable only by editing code.
- Goal arrival terminates under `terminate_on_target`, not a flag of its
  own; a future `terminate_on_goal` would be a silent behaviour change.
- `--resume` does not restore the replay buffer. Prefer one long run.
- `config.dead_instance_ticks` is declared but consumed nowhere.
- `nominate_every_ticks` fires once immediately however large it is;
  with `nominator=none` that is a no-op.
- Every practice session needs a fresh pool root; the boot-lineage
  ledger refuses to re-mint generation 0 for an instance.
  `practice.py` timestamps the root per session — keep that.
- `SavestateRing.save()` deletes every `entry-*.state` before
  rewriting, and practice re-saves at every checkpoint: an externally
  injected ring entry must be dropped in BEFORE the session starts.
- Ring capacity 64 with FIFO eviction; an index with more rows than
  capacity silently evicts the earliest.
- The scripted BASELINE's DOORPUSH was NOT the mechanism behind its
  .800 entries (0 of 16 gate-window entries had a DOORPUSH in the
  preceding 120 decisions) — findings.md's near-field claim overstates
  it. Does not affect the baseline number itself, which reproduces
  exactly at 16/20.
- No live fleet runs without Asav's explicit go. The v3 stack honours
  `runs/v3/STOP` (checked every 200 vec-steps); the legacy phase-1c
  standing STOP file is unrelated to it.

## What exists
- **`scripts/core/ge/` — THE ARCHIVE EXPLORER (2026-08-15), the stack
  that entered the castle.** Game-agnostic throughout: `cells.py`
  (pixel-only tolerant cell identity), `archive.py` (cells + anchors +
  lineage + elite/bias selection; resume with param overrides),
  `babble.py` (sticky exploration over any factored action space, with
  launch bursts and novelty momentum), `explore.py` (the fleet loop:
  reset plumbing, restore-settle-rollout, streak/corridor anchor
  fallbacks, metrics), `biaser.py` (async VLM yes/no binding over
  anchor frames), `bc.py` (clone discovery segments into a pixels-only
  policy), `eval_policy.py` (fresh-boot evals + film), `lineage_video.py`
  (any anchor's ancestry as MP4), `report.py` (curves), `prompts/`
  (per-game prompt files — the only game-touching data), and the
  2026-08-15-afternoon additions: `agent.py` (the live System-1/2
  harmony loop), `referent.py` (name+box + probe), `gcsl.py`
  (goal-image learner, nulled as recorded), `to_curriculum.py`
  (archive → ring/goal-bank bridge).
- `scripts/core/rl/` — the v3 learner stack. Game-agnostic except
  `rl/games/`:
  - **THE ADVANTAGE BRIDGE (2026-08-13)**: `fork.py` (one savestate, K
    action chunks, K continuations; injectable pool factory and telemetry
    parser so the protocol is golden-tested without an emulator),
    `judge.py` (two directed calls per pair, symmetrised, read off the
    ANSWER-TOKEN LOGPROBS, truncated replies refused, last marker wins),
    `advantage.py` (A_phi(h,u) on pixels and actions ONLY, Bradley-Terry,
    held out BY FORK, a centring term that pins the gauge BT cannot see,
    plus the `stand_vs_approach` control gate), `calibrate.py` (the
    known-answer families and the kill condition as a function),
    `label.py` (the continuous labelling process; touches no emulator, so
    it is the only part of the loop that can run beside a learner),
    `steer.py` (chunk-proposal reweighting; lambda 0 is bit-identical).
    Read each header before touching it -- they carry the grounding
    argument and the measurements that set every default.
  - **`goals.py`** the goal type, the goal bank, the goal potential, and
    the HINDSIGHT RELABELLER — the (env, slot) ring-2 mirror of the
    learner's replay, injected into the learner as a plain callable so
    the learner never learns what its numbers mean.
  - **`reach.py`** the learned reachability metric (IQE quasimetric, QRL
    objective, grow-mode and ring-mode stores). Read its header before
    touching it — it carries the law and the three refuted mechanisms it
    replaces. **`reach_probe.py`** / **`reach_probe_visual.py`** are its
    offline kill-probes, telemetry-side and pixels-side.
  - **`goalsetter.py`** the goal proposers behind `config.goal_selector`
    AND `config.goal_supply`: `FrontierGoalSetter` (one candidate set,
    a pluggable chooser) with `NoveltyChooser` (the control) and
    `BindingChooser` (the reasoner, binding only, deferring when its
    objective is visible from no frontier state); plus the deck-wide
    `NoveltyGoalSetter` / `GemmaGoalSetter` the previous A/B used, kept
    so that comparison is still reproducible. Nothing in it ranks.
  - **`frontier.py`** the candidate set: EXPOSURE, DEPTH, RARITY over
    the adapter's own channels. Read its header before touching it — it
    carries why a chooser must not be able to select backward.
  - **`replay.py`** replay a logged trajectory back into a live emulator
    (`probe` for determinism, `mint` for start states + goal frames),
    with the accelerant disclosure travelling in the data.
  - **`tripwire.py`** the pre-registered kill conditions for an
    unattended run, in a separate process so the instrument cannot go
    blind with the thing it measures.
  - `config.py` the ONE config object; `ring2.py` the ring boundary;
    `actions.py` the factored action space; `adapter.py` the per-game
    contract; `reward.py` generic primitives (potential shaping with
    its own `shaping_gamma`, event bonus/penalty, count-based novelty,
    scene discovery, the displacement ratchet).
  - **`portals.py` the mechanism under test**: places the scene channel
    has been seen to change, merged by proximity, with the continuity
    and dwell guards and the least-visited-destination choice rule.
    Read its header before touching it — it carries the law it obeys.
  - **`seed_portals.py`** mines a portal memory out of pre-v3 corpora
    (npz and per-tick jsonl), with the disclosure the seed requires.
  - `vecenv.py` the vectorized env — per-instance ANCHOR → LOAD → PLAY
    phase machine, pixel downscale, episode boundaries, fleet stagger,
    the retarget hook; takes a `pool_factory` so the machine is
    testable without the emulator.
  - `learner/` DreamerV3: `nets.py`, `replay.py`, `dreamer.py`.
  - `rings.py` savestate rings minted from the agent's own play, now
    including `approach` records; `director.py` Director v0 (Beta
    posteriors, 4p(1-p) frontier allocation, boot-anchor starts,
    per-scene task routing, durable journal).
  - `bridge.py` the reasoner boundary: `Ladder`, `FrontierNominator`,
    `GemmaNominator` (point-target output REFUTED; the grounding stages
    are the reusable part), `NullNominator`, `AsyncNominator`.
  - `field.py` the distilled prominence potential. Its header carries
    the full negative record; read it before reviving anything
    positional.
  - `experience.py`, `practice.py` (ring 3), `claim.py` (ring 1),
    `m0.py`, `distil.py`, `nominate.py`, `compare.py`, `gemma_probe.py`.
  - `games/sm64.py` the ONLY file that knows what SM64 is: state
    channels, star counter, scene identity, the reset script, and the
    historical-corpus field mapping.
- `src/sm64rl/` — env substrate: `sm64rl.env` with EnvironmentPool,
  savestates (`capture_slot`/`restore_slot`, `for_size`), telemetry-v1
  wire, process factory.
- `extern/sm64-port` (pinned submodule) + `scripts/patches/` +
  `scripts/build_sm64_port.ps1` — native game build.
- `scripts/core/` — 41 retained modules: evaluator instruments (eye,
  hudread, screenread, livesdigit, milestone_detect, judge, vlm),
  ledger substrate (options, taskstate, operators, planner, registries,
  buckets, goals, chains, sketches, elicit, scheduler), the frozen
  scripted BASELINE + reset donors (attempt2, entrychain, director,
  servo2, point_live, vmhop, p1config), features/episodes/
  chunk_actions/harness, and retained trainers (atlas2, place,
  place_head, evs, odometer, overnight1, pilot2).
- `scripts/core/tests/` — 36 golden suites + run_all.py, including
  static checks that no game name can appear in `rl/bridge.py`,
  `rl/field.py` or `rl/frontier.py`, and proof that every tripwire FIRES
  on the failure it was written for.
- `.venv` = main env (REQUIRED for all python). `.venv-vlm26` = VLM
  runtime env.

## Data on disk (runs/ — LOCAL ONLY, never committed)
- runs/v3/ — the v3 stack's output: m0/, portals/ (the mined seed +
  its provenance report), <run>/ (config, metrics.jsonl, ledger.jsonl,
  checkpoints/ + checkpoints/goals/, rings/, claims/, experience/,
  ladder.json, portals.json, reach.pt, summary.json).
  bridge-{corpus,a,b}/ is the refuted prominence comparison;
  portal-1/ and portal-2/ are the closed portal runs.
  **reach/** holds the offline kill-probes: `probe-state.{json,pt}` (30k
  steps, the best-calibrated telemetry metric), `probe-final.{json,pt}`
  (60k, stronger moat and worse calibration — the dual runaway),
  `visual-probe.{json,pt}` + `.projection.npz` (the pixels-side one).
  **goal-smoke/ and goal-smoke2/ are the live smokes: the first found
  the arrival farm, the second is the same five minutes with it fixed.**
  **replay/** holds the replay work: `census/probe.json` (all 114 boots,
  504,002 decisions, 0 divergences) and `deep/` (341 minted states inside
  the deepest logged scene: `states/`, `frames.npz`, `index.json`, a
  64-entry `ring/`, a 341-goal `goals/` and a 96-goal `goals96/` bank,
  2.6 GB). **frontier-smoke/ and mask-smoke/ are this session's live
  smokes: the first found the course exit, the second is the same run
  with the action mask.** **long-novelty/ and long-reasoner/ are the
  overnight A/B**, with `longrun-preregistration.json` beside them.
- runs/core/ (3.2G): 42 boots, 126,400 JPEGs (stride 20), 108 npz, and
  42 per-tick telemetry jsonl — **the only corpus with the AREA id**.
- runs/phase1/ (8.8G): 120 npz, 50,728 JPEGs, checkpoints.
- runs/phase1b/ (65M): atlas2, place-head checkpoints, landmark labels.
- runs/phase1c/ (29G): 36,000 CONTROL-RATE JPEGs (stride 1) in
  capture/, 23.9G of redundant DINO feature caches in distill/, 52,652
  distill labels, detector v1-v4; standing STOP file.
- runs/phase2/ (6.6G): campaign/ = 114 boot logs `b-<id>.npz` (control,
  level, mario, stars, death, paused, DINO feat/featg, det_vis/det_col,
  chunk, stepi, state, claim) + 114 sibling JPEG dirs (39,202 frames,
  stride 20, 320x240); eye-v1.pt; 70-node keyframe store.
- **Totals: 4,584,294 in-world decisions of telemetry; 258,240 of them
  with an actual pixel frame on disk; 2,797,658 with a DINO feature.**
  The npz contain NO pixels — feat/featg are DINOv2-S embeddings.

## Doc discipline
CLAUDE.md carries only: dated state, what exists, data inventory.
Architecture and rules live in the v3 doc; lessons live in
findings.md; history lives in the bundle. Update by REPLACEMENT —
delete superseded lines. Before ending any session that changed
state: rewrite State here, run the green command, commit.
