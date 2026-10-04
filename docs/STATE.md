# State (2026-10-04 evening CDT)

Goal and rules: AGENTS.md. History by tag: `pre-replay-2026-10-03` (one network + PPO), `pre-one-2026-10-03` (chains, judges,
programs), older `pre-coins-2026-09-29`, `pre-trim-2026-09-28`, `pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`.
Branch `fusion` holds the rejected Director/Clerk harness; branch `review` is the system described here.
Stars taken by the general architecture so far: 0. No run before today could have been paid for one (the star reader read 0
on every count above 0). The bar (the same code takes all 120 stars given enough compute) is NOT met; what still caps it is
listed first.

## What still caps the code (in order of work)
1. The pad is not chosen by the learned model. The tree still holds the held-pad Q critics, best-of-16 pick, the fixed 8-tick
   commit, a prior frozen at initialisation and advantage-weighted cloning (learn.py, policy.py `candidates`/`act`). Under the
   new pure arms this learner collapses: stick entropy 1.2 -> 0.1-0.4 within minutes, one pad per env (smoke test runs/b0).
   Slice 2 deletes all of it (spec below).
2. Nothing brings practice back to the frontier after a death except the value of the novelty stream at discount 0.99
   (a 10 s horizon). Slice 3: return-and-explore over a directed graph of own transitions.
3. The objective sensor. The distilled reader invents stars (it read the counter "0" over sand as "6" for 30+ ticks, twice,
   paying +6 and refunding -6) and cannot follow the HUD layout change at 100 stars (it returns wrong numbers there). In
   flight: a change of the count is a claim that pays only when the teacher confirms it on two whole frames. Still open: a
   position-free reader before any save nears 100; the reader's calibration set came from hand-made save files (see Owner).
4. Memory and perception: the belief is trained on 80-tick windows; the token PCA is fitted once on the first ~13 s of play
   and frozen; there is no trainable pixel path. The frames are now durable, so both can be redone from source.
5. System 2 has no part in the running system until slice 3 (Phi as a prior on which remembered target to practise), and it
   runs on a weekly API meter. A local open-weight thinker waits for the new box.
6. Real time: the checkpoint write and the novelty refit run on the acting thread (about 1 s every 10 min; fine in lock-step,
   not at 10 Hz against humans); the actor's credit is aligned for the lock-step one-tick delay only.

## Design of record (2026-10-04; Astra, Sol, Opus and Fable: blind round, cross round, attack on the slice-2 spec)
The six core problems and the answer each got. Where Astra and Sol agreed, that is what stands.
1. Accumulation: one permanent save per env, never wiped, no timed relaunch, no stall rule; network, optimizer, target
   critics, counters, review labels, novelty archive with its pairs, ledger, clock and the replay are saved and resumed by
   default; the experience itself (every tick's frame, pad, counters, reward) is durable and tokens/CLS/beliefs are caches of it.
2. Objective: the task value is trained on changes of the displayed star count only, signed, with a boot baseline. Death is
   not terminal. Coins and the reviewer's progress are not paid. System 2 gives proposals, never reward. Undiscounted,
   horizon-conditioned return with one acting horizon that grows with compute; ties broken toward earlier reward.
3. Search: value + reward heads over a deterministic recurrent latent model, searched every tick, first pad executed, the
   actor distilled from search on replayed states (reanalyse), value targets off-policy corrected with the logged behaviour
   probability. No fixed commit.
4. Exploration: lives split by a fixed share between exploit, explore and (after its gate) return-and-explore; no bandit until
   stars exist to pay one. Return over a directed graph of own transitions with tested edges; Phi (from the 20,263 review
   labels) as an optional prior on the target, lambda = 0 lives always present. The return gate is the principal research risk.
5. Memory: a window read over the last M seconds first (M and rate are knobs), retrieval over the permanent history later;
   trainable pixel features and versioned re-encoding from the stored frames.
6. Compute: learner bound by launches and host syncs, not GPU work (fixed: 2.2x trained ticks per second); a 2.9x larger
   network costs 18%; search budget, horizon, reanalyse share and window length are flags.
What stays hand-built and why it does not cap: checkpoint and storage machinery (grow with disk); the fixed share of lives
(any share with every arm present reaches everything, it only costs a constant); budgets and horizons (flags).

## Slice 1 (done, on `review`): accumulation and the objective
Commits 1c72262 (agent side, Opus), 46071b3 (adapter, Sol, reviewed by Astra), f5339ed, 3fff174, bf0a432. 64 CPU tests.
- Adapter: each env lives in `run/sims/sim{i}` for both fleets; a/b folders, wipes, timed relaunch, `request()`, the START
  mask are gone; START is the last button; a process start or in-place restart is flagged on its first tick.
  Bug found and gone with it: fleet.py reassigned the shard's `wipe` setting (after one stall restart every env of the shard
  wiped at every boundary; live in h4 and x3 v2), and a wipe was undone at the next boundary by the save carry.
- Reward: signed star delta, boot baseline, nothing else. A life ends at a death, a star or a process start.
- Arms: exploit envs rank by the task stream, explore envs by novelty (`--task-envs`, default half). Goal stream dormant.
- Replay: tok/cls/h on the learner GPU, small columns on the host, every tick's JPEG in `frames.npy` with a tick stamp per
  row (`frames.tick.npy`); `refill` re-derives the caches; lives that gain a star are written to `stars/`.
- Critic support symexp(linspace(-20, 20, 255)) decoded in value space (a certain 1 no longer outranks a 10% chance of 20).
- AdamW betas (0.9, 0.99), decay on every matrix; B = 64; no host syncs in update or sample.
- Deleted: Stall, the no-HUD relaunch, the prog stream and its 480-label gate, the death window, coin shaping, the
  film-based offline path, `saved_stars`, `Sm64.reset`.
Verified live on the real game (runs/b0, 4 envs): stop and resume continue tick, clock, optimizer step, novelty refit clock,
labels and saves (refill 227 ticks/s); a killed game process restarts in place on the same save, flagged once; all ring
stamps match. Measured on synthetic data: 8.9 updates/s at B = 64 (45k trained ticks/s) against 8.05 at B = 32 (20.6k).
The saved 110-minute network was migrated by meaning (START rows new, critic heads new, labels kept) and is the start point.

## Slice 2 (specified, attacked by Astra and Sol, not built): the model chooses every tick
Value V(belief, context, horizon) and a task-reward head on arrival replace Q; the intrinsic rewards are computed in
imagination from the archive (predicted CLS -> cell), not learned; model unroll with consistency, CLS, reward and value
losses at depth D = search depth; planner `--plan N,D,J`: actor rollouts plus the shifted incumbent, elites, fresh and
prefix-continued proposals each round, a joint elite pad executed and its joint probability logged; V-trace with gamma = 1
along a horizon countdown that reaches 0 (value 0 there by construction); rows with unknown behaviour probability train the
model only; uniform replay; actor trained only by reanalyse; no continual backprop until a plasticity loss is measured.
Requirement from today's collapse: with uninformative heads the distillation target equals the prior in expectation.
Gates, pre-registered: G-MODEL (offline on the collector's ring: true pads against pads shuffled across columns; kill if the
model ignores actions) and G-SEARCH (oracle bench, one run, groups of envs that differ only in search budget, then the frozen
checkpoint on new games with a shuffled-model control and contact sheets; kill if no group beats actor-only).
Slice 3: return-and-explore with its return gate. Slice 4: window memory, pixel path, PCA versioning.

## Owner: things to know or decide
- The star reader was calibrated on frames booted from hand-made save files (121 displayed counts, labels by System 2 reading
  whole frames, known counts used only for scoring; those frames never enter a replay). Sol accepted this isolated to the
  sensor; Astra objects on principle (own experience only). Fable took Sol's side. Say if you want it removed.
- Betas: Astra and Sol asked for (0.99, 0.99) from Dohare's thesis; measured 3x slower on the goal toy; (0.9, 0.99) taken.
- The 4-hour slice-1 run was cancelled after the smoke test showed the collapse; a 45-minute collector (runs/g0) fills the
  ring for G-MODEL instead.

## Kept from before (still true; numbers in git history)
- System 2's whole-episode review carries progress (sol 0.67 pooled, distilled Phi 0.72 held-out; one frame per call -0.11)
  and drove play as a paid difference (x3 real v2: castle before a death in 263 of 1,401 episodes against 5 of 1,164 with
  shuffled labels). It is no longer paid; the labels and Phi are kept for slice 3.
- At 10 Hz a per-tick Q cannot rank single pads (candidate spread 0.0004 against 0.028 for 30-tick progress); multi-tick
  sequences can. The oracle bench (branch `diag-oracle`, never merged) is the learner's regression test and must be rebuilt on
  the slice-2 code.
- Theses, read with pages: Dohare ch. 7 (default Adam collapsed PPO on Ant by ~1.3M updates and never recovered; the alarms
  come first; continual backprop + L2 was the only thing that kept improving); Vasan (a sparse goal is learned reliably only
  above ~10 hits per 20K steps; actions must never wait for updates). The star has 0 hits.

## Kept data (runs/ is gitignored)
runs/k1/hud (reader_v8.pt, base and star calibration sets); runs/x3/real (the 110-minute network and its labels);
runs/b0 (smoke test); runs/g0 (collector ring for G-MODEL); the migrated start files are copied into each run's `start/`.
