# State (2026-10-14 night CDT, first session on the Linux workstation)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `review` is the system described here.
Stars taken by the general architecture so far: 0. Since run n1 (2026-10-05) the agent goes from power-on through the castle,
the painting and the star select into Bob-omb Battlefield and to the Chain Chomp by itself, about five minutes after each
game over, with no telemetry in the loop; before that night the count of course entries was 1. The bar (the same code takes
all 120 stars given enough compute) is NOT met: in 22.5 hours it hit the post twice (about 1,100 pounds an hour landed up to
400 units away) and never climbed above the first stretch of the mountain path.

## Linux workstation (2026-10-14 night): everything runs here; nothing has trained here yet
The Windows PC is retired. Branch `review` and the fork `extern/sm64-port` (local commits only, branch
`codex/dxgi-render-device`) run on the workstation: two RTX 4090 at CUDA 0 and 1, one RTX PRO 5000 72 GB at CUDA 2, no
display, Python `~/venvs/gpu` (3.12, torch 2.14 cu130), Codex CLI 0.162.1 at `~/.local/bin/codex`.
- Game: `scripts/build_sm64.sh` builds `binaries/sm64.us.strict` + `manifest.json` (TELEMv2, real-time protocol v5, as
  the Windows v3 build). The Direct3D pixel capture is replaced by a headless EGL/OpenGL backend (`src/pc/gfx/gfx_egl.c`:
  EGL device platform, surfaceless context, framebuffer object, glReadPixels); no SDL, no X; the four build-time patches
  are committed in the fork. `--gpus` are the CUDA indices the games render on, as the process sees them
  (`CUDA_VISIBLE_DEVICES` applies), round-robin over envs; the fleet can sit on the PRO 5000 while the 4090s learn.
- Measured: a game boots in 0.4-0.6 s and runs a 3-frame tick in 0.35 ms; 24 lock-step envs in 8 shards on one GPU step
  in 2.8 ms (8,600 env-steps/s; until the bridge set TCP_NODELAY, Nagle plus Linux's 40 ms delayed ACK on loopback
  made it 42 ms); real-time fleet, 2 envs at 10 Hz: latency 0.6 ms p50, no dropped frames, no missed deadlines; a
  SIGKILL of the parent leaves no game process (PR_SET_PDEATHSIG in place of the Windows job object); 87 CPU tests and
  the live smoke pass; DINOv3 eyes 15 ms per 24 frames on a 4090 and on the PRO 5000; `runs/n1/policy.pt` (1.34 M
  ticks, 33.5 h) and `runs/k1/hud/reader_v8.pt` load; System 2 answers a text and an image call in 2 s each.
- `runs/n1/launch.sh <minutes>` is rewritten for this box (`--gpus 2 --learn-device cuda:1`, acting network on cuda:0).
- Not done: no learner step has run on this machine; `scripts/bench.py` on the carried ring (device hard-coded
  `cuda:1`) stays the first thing before any learner change, then the run.

## Handoff (2026-10-06 14:00): everything stopped; the owner moves to a new Linux box
Where it stands: 33.5 hours of run n1 over 2026-10-05/06, 0 stars. Navigation from power-on to the Chain Chomp is learned.
No action-scale skill is learned yet (the bridge crossing, the climb, the post pound). The last change, the actor's
push-down on judged losses (628c77e, live 07:24-13:51), halved falls per review in four hours and made System 2's net
credit per hour positive for the first time (+359, +75, +532 in its last three hours), without a crossing-rate rise, a
climb or a pound by the stop. The coach alternates between the two objectives about every three hours.
What to carry to the new machine (`runs/` is untracked): `runs/n1/policy.pt` (network + learner state + 358k labels +
the coach's memory, 13:51), `runs/n1/novelty.pt`, `runs/n1/replay.pt` with `runs/n1/frames.npy` (the 34-minute ring,
14 GB; without it the resume refills nothing and starts a fresh ring), `runs/n1/reviews.jsonl` (every System 2 answer),
`runs/n1/ledger.json`, `runs/n1/sims` (the 24 game saves; no save file exists before the first star, so a fresh start
costs only the ~5 minutes back to the Chomp), `runs/k1/hud/reader_v8.pt` (the HUD reader), and `runs/n1/ck/stop7`
(before direct credit) and `stop8` (before the actor push-down) as rollback points. Evaluation scripts worth keeping:
`runs/n1/{credit,falls,climb,pounds,look}.py` (eval traces + reviews.jsonl), `runs/n1/launch.sh` (the exact flags),
the migrations `migrate4.py` (Phi -> credit column) and `migrate5.py` (coach notes). The bench is in the tree:
`scripts/bench.py --run runs/n1 --ck runs/n1/ck/stop8 --unlike 0,3`.
The game builds and runs on Linux now (section above).
Next session, in order: (1) run `scripts/bench.py` on the saved ring before any learner change; (2) the coach's
three-hour alternation (give it the learning-side trend, or let the objective set the label epoch only, not the
credits); (3) the objective as an input to the advice head and the critics (cap 1 below); (4) coverage: System 2 sees a
third of the play at 4 calls in flight (1.5 Codex points an hour; the week's meter stood at 60% at the stop).

## Owner's ruling (2026-10-04 night)
Priors are allowed and must be used: System 2's general intelligence drives play, reliably, with its full output flowing into
weights; pixels in, controls out; no telemetry, savestates or demonstrations. This overrides the earlier "System 2 gives
proposals, never reward". The day before this ruling the reward that drove play was deleted, a planner was built whose model
failed its gate, and nothing trained; do not repeat that: a playing agent measured on castle / course / star exists at every
step, and the signal that drives play is never removed before its replacement plays better.

## How System 2 is used now (branch `review`, 76 CPU tests)
Every env is reviewed in windows of at most 120 s (40-48 key frames in time order, gpt-6.1-sol medium, about 65 s a call,
4 calls in flight; a finished window waits for a free call). Per key frame System 2 returns the place, `togo` (seconds a
competent player still needs for the next objective), a state, and the pad it would press: stick (8 directions, none, or
unknown), tilt (full or half) and buttons.
- Reward (direct credit, from 2026-10-05 22:35): per key frame System 2 also returns `credit`, the seconds by which the
  player's own actions since the previous key frame brought the objective closer (negative for ground lost, 0 when nothing
  changed or it cannot tell). `Replay.credit` spreads credit/100 evenly over exactly the ticks of that interval in the
  replay ring (a closer review's finer credits win over a regular review's), and that column is the progress stream's
  reward; hot sampling draws star ticks and credited ticks in equal shares. Nothing stands between System 2's hindsight
  judgement and the critic. Until 22:35 the reward was the decrease of Phi, an MLP on the frozen CLS trained on togo
  differences: it carried scene-scale progress (castle -> course) and nothing at the scale of one action (the one post hit
  System 2 saw in 22 hours was one label in 214k; on the lawn below the mountain Phi was flat, 92-99 on every frame of a
  5-minute piece). Astra and Sol, asked independently, both put the fix here. System 2 arm: stars + 0.3 novelty +
  progress. Stars-only arm: stars. A review built under an older coach's note pays nothing; credits already in the ring
  stay until the ring overwrites them (34 min).
- The coach's note (from 17:50; its own note history in the digest from 2026-10-06 01:00): every stored review is remembered for 3 hours (seconds, places, togo, events, next). Once an
  hour, or at once when the star count changes, System 2 reads a digest of its own reviews (hours played, the previous note,
  togo per hour, the 30 most visited places, event kinds, samples) and writes a note naming the objective; it is shown at the
  top of every later review. A switch starts a label epoch: the advice head and the closer threshold use the new epoch
  only. In run n1 the first note (2 min after resume) switched from the Chomp's post to the summit with tactics; two hours
  later, after one flat hour at the mountain's foot, it switched back. The coach has no sense of how long this learner
  needs; the digest gives it no learning-side information.
- Advice: the advised pads are a permanent label column; a head on the frozen CLS is trained on every label ever, buttons
  weighted by the square root of their inverse frequency, and on every tick the System 2 arm's half of the actor batch gets
  the cross-entropy between a frozen copy of that head and the actor's next-pad distribution (belief detached). Measured
  offline on held-out reviews: stick exact 62%, within 45 degrees 81% (System 2 against itself 75% / 92%), START 0.99
  against 0.0006, Z 0.23 against 0.004 (plain weights: Z never predicted). Before 2026-10-05 13:00 the pads lived in the
  34-minute replay ring: 4,324 labels in it, none with Z, out of 99,000 produced.
- Acting: decision blocks of 8 ticks; in half of them one pad picked by the critics among 16 is held, in the other half the
  actor plays a fresh sample of its own every tick (`--direct`).
- Closer reviews: when a review's lowest togo is in the lowest tenth of the last 20,000 labels, System 2 also gets the 12 s
  of the replay ring around that frame at 0.3 s spacing (up to half of the free calls).
- A life boundary is a process start only (the HUD reader's lives count flickers inside the course).
Measured on stored own play before building (probes with contact sheets):
- The 0-100 progress used until 2026-10-04 is not comparable between reviews (painting room 3-7 in one review, 27-35 in
  others). Seconds-to-go has the right order inside every review and the same differences between reviews, with a free
  offset per review of about 20 s.
- The advised pad is right wherever it can be checked by eye: pause menu -> START, text box -> A, look-around view -> A,
  under water -> stick back + A, door in view -> toward it, airborne beside the post -> Z. Two independent calls on the same
  frames agree on the stick exactly in ~75% and within 45 degrees in ~92%.
Reviews of the code: Astra four times (build: two stop/resume defects fixed; night changes: the lock-step one-tick pad delay
named, known, left; closer reviews: ship); Astra and Sol attacked the design before the build (advice on the key frame's
tick only, `unknown`, direct decisions: all taken).

## Run n1 (started 2026-10-04 23:43; `runs/n1/launch.sh`, `report.py`, `look.py`; stop with `touch runs/n1/STOP`)
24 lock-step envs from the 2026-10-03 network (critic heads and Phi new, old progress labels dropped), `--pick 16 --commit 8
--direct 0.5 --review --s2`; 16 envs on the System 2 arm and 8 on stars only until 02:50, then 22 and 2.
From the evaluation traces (never used in training), time moving inside the course, System 2 arm: hour 1 0.4%, hour 2 50%,
hour 3 65%, hours 7-10 62-69%; stars-only arm 0% for six hours (then it follows by imitating the shared replay); the six
envs switched to the System 2 arm at 02:50 went from 0% to 57% within an hour. Baseline, same network without System 2
(g0): 0.25% in the course. Course entries per hour 136-169. Real deaths about 45 an hour.
What the run showed and what was changed for it, in order: all envs end a window on the same tick (windows queue); Phi put
the course above the painting room (weak absolute anchor); 958 false deaths an hour cut the windows to seconds (boundary =
process start); after a game over the file-select cursor overshot for minutes, 27% of the frames (per-tick own blocks and
half tilt: 1%); four hours at the Chain Chomp's post without a pound (closer reviews, from 09:32); the advised pads
expired with the replay ring and the rare ones (Z above the post: 22 labels in 13 hours) never reached the actor (the advice
head, from 12:57).
There is no save file before the first star, so every restart of the run puts Mario back outside the castle.
Stopped 21:52 after 22.5 h (0 stars; `runs/n1/ck/stop7` is the checkpoint before direct credit) and resumed 22:35 with direct
credit (`runs/n1/credit.py` measures it: credits per hour, pound landings within 100 units of the post, ticks above 1,500 in
the course with the entry transition excluded). System 2 saw 34% of the play (5,050 reviews, 816 closer). The summit epoch
(17.2-19.2 h) put the agent at the mountain's foot: about a minute above height 1,500 across 24 envs in 4 hours, max 1,755.
Heights read from the traces must exclude 15 s after a level change: the course-entry camera reports 1,746.
Direct credit, 2026-10-06 00:00-05:12 (stopped, `ck/stop8`): the coach, now shown its own note history (ca502a8), kept the
summit for five consecutive notes and named the bridge falls as the blocker. System 2's credit at the bridge is clean:
frames with a fall -12.9 s (97% negative, 1,186 of them in 4 h), frames with a crossing +4.4 s (98% positive), other
bridge frames +0.6. The agent still fell about 300 times an hour, flat, for 4.5 hours; heights 1,050-1,300; net credit
per hour negative. System 2 is not the bottleneck for this skill; the learner is.
The offline bench (`runs/n1/offline.py`: refill the saved ring once, 7 min, then any learner variant at 5.8 updates/s,
measuring the explore actor's log-probability of the logged pad on fall / crossing / neutral ticks) found the defect in
15 minutes per variant: the actor's regression weights exp(advantage) are never negative, so the pads that fell off the
bridge were cloned almost as fast as the pads that crossed (-2.86 -> -1.80 vs -2.07 -> -1.17 in 1,000 updates; weight on
fall ticks 0.44 -> 0.81 as the critic learned the fall and the advantage went to zero). Four replacements failed on the
bench: unlikelihood on the joint pad probability is inert (p/(1-p) at p = 0.05); per-factor unlikelihood on every
negative-advantage tick and a signed policy gradient both collapse the actor (half of all ticks carry a negative
advantage by construction; 120x replay compounds it); regressing to the critics' softmax over 17 candidates is uniform
(the critics cannot rank single pads at one state). The one that passes, 628c77e: the positive regression unchanged plus
a per-factor unlikelihood push-down only on the ticks System 2 credited a loss, weighted by the loss in sigma units
capped at 3: fall pads -2.70 -> -3.77, crossing pads -2.12 -> -1.29, entropy 1.70, no dormant or saturated units. Live
from 07:24; `runs/n1/falls.py <minute>` counts falls, crossings, mountain events and net credit per hour.

## What still caps the code
1. The advice head sees one frame (CLS), the critics the 80-tick belief, neither the objective: with more than one star
   the same view needs different actions; the coach's note names the objective but nothing in the network reads it.
   A switch of objective today restarts the advice epoch and leaves stale credits in the ring.
1b. Credit reaches only reviewed ticks (a third of the play at 4 calls in flight) at key-frame resolution (2-3 s; 0.3 s in
   closer reviews); the rest of the play has no progress reward. More calls in flight buy coverage at about 2% of the
   Codex week per 465 reviews.
2. Nothing returns practice to the frontier after a death except the 10 s horizons of the progress and novelty streams.
3. The model-based planner (slice 2, branch `worktree-agent-a814aa418c6c102fa`, not merged) failed its model gate; in the
   follow-up M1 the residual-CLS arm passed the 90-minute checks (k=16 margin 0.0248) before M1 was stopped. A lead, not a
   result; the branch stays until the owner decides.
4. The star sensor: without `--s2` the student reader pays directly and invents stars; it cannot read 100+; its calibration
   frames came from hand-made save files (owner's decision pending).
5. System 2 runs on a weekly API meter (about 2% of the week per 465 reviews; n1 used 1.3 points an hour).
6. Memory and perception: 80-tick training windows, PCA fitted once, no trainable pixel path. The advice term must not
   train the belief at weight 1: eight minutes of it took the GRU from 0 to 14% saturated units and the actor from 6% to 46%
   dormant units (run n1, 12:45; rolled back).
7. Nothing stops the agent from erasing its own save in the file menu; the signed ledger would charge it.

## Kept facts (numbers in git history)
- Slice 1 (accumulation): one permanent save per env, no wipes or timed relaunch, full stop/resume with durable frames,
  star-only signed ledger with teacher-confirmed claims; verified live.
- x3 real v2 (2026-10-03): System 2's reward alone entered the castle before a death in 263 of 1,401 episodes against 5 of
  1,164 with shuffled labels. AWR alone (x3 v1) had no effect on play; held-pad critics + pick did.
- At 10 Hz a per-tick Q cannot rank single pads; multi-tick sequences can. Adam follows a 1e-3 systematic score error to
  collapse; the +-20 critic support decodes with noise 0.1-0.5 (now +-9: 1.6e-4).
- Theses: Dohare ch. 7 (plasticity loss under default Adam); Vasan (a sparse goal needs ~10 hits per 20K steps).

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v8.pt and calibration sets); runs/k1/first_course (the first course entry: frames and trace);
runs/x3/real (yesterday's network, old labels, reviews.jsonl); runs/g0 (episodes and traces of the baseline; ring deleted);
runs/look (contact sheets); runs/n1 (the live run, about 14 GB of frames).
