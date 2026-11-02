# State (core, 2026-11-02 13:00 CST): the owner's unified system ("one") is built; offline fit O1-fit running, live trace next

- **Distance to the bar:** 0 of 120 stars. The agent walks into Bob-omb Battlefield and comes near the Chain Chomp's post in about a
  third of frozen lives (L9's habit 31/96, R342); five pounds on the post ever (R328-R335), never two in a life. Q4 [B1] closes 11-06.

## The owner's direction (11-02, after rejecting grow's frozen habit)

- A complete system is every part learning together by backprop inside the run; only DINOv3 stays frozen (a prior). Terra runs
  inside every long run. Simpler and unified; it must keep getting better at the game and carry to harder games (Diablo).
- Scale ("scaling laws are real"), planning by search ("we all plan and search"), a world model whose horizon helps.
- Trim the repo to its core, including old runs; no pointless tests; keep model surgery. Digit readers may stay fixed. He resets the
  Codex meter when needed. Memory: feedback-unified-learning-system-2026-11-02.

## The system: one (lab/proposals/2026-11-02-one.md)

- couch/agent/one.py: frozen DINOv3 tokens -> conv encoder -> causal transformer over 25.6 s of frames, pads and senses (ALiBi, so
  a cached step at play time equals training) -> heads: choice, two values cross-fitted by body parity, pay, death, pain, Terra's
  progress, senses; a dynamics that advances the state 0.3 s per step under a pad, trained by unrolling 17 steps (5.1 s) against
  what really followed; a decoder of the frame tokens. Planner: 64 candidates from the agent's own policy, imagined 3 s, scored by
  predicted pay and the value at the end; its choice distribution is stored and the policy learns toward it. Policy: centred,
  cross-fitted advantage on exact returns (signed: worse than expected pushes down) plus a KL to what was played. Sizes S 28M,
  M 122M (L9 trained 21M).
- scripts/one.py: teacher / fit / eval (offline) and the live loop (default): senses (eyes, lives, coins, stars, death, health and
  pain), Terra inside the run (reviews, relabel above its carried bar, zoomed named events, buttons, notebook, ratings written into
  the replay for the progress sense), reserve of important lives, saves per body, 20-min restarts, half the bodies plan; a learner
  process trains the whole network; after each weight reload the memory is rebuilt from enough replay for every layer.
- scripts/one_surgery.py: weight change and gradient pull per part and loss, dead units, every head on the agent's own frames,
  executed vs shuffled pads by horizon, prediction vs persistence, death AUC, credit (dlogp before pay vs random), plan/policy
  agreement. couch/tests/test_one.py: 13 plumbing tests (serving = training, rebuild exactness, relabel keeps pain/deaths/coins,
  cross-fitting, centring, returns, reserve windows, every part gets a gradient).

## Today's record

- R336-R343: grow's learner defects found and fixed (the fixes live on in one: centring, cross-fitting, judged-only training,
  reserve, race-safe reads). R344 (G2-run BR): crash at 22 min on a shared-memory race. The owner then rejected the frozen design.
- The map of L9 (this session): its actor update was 89% copying its own recent pads (why it learned to drown, R314: deaths 112 vs
  39); imagination 0.3% of the actor step and wrong-signed where it mattered (R247, R309); 17M of 40M parameters idle.
- R345 (O1-fit BR): the teacher pass loaded an untrained network (snapshot-relative path + the squirrel loader's silent fallback);
  fixed, a missing or near-uniform teacher now stops the pass. R346 (O2-smoke BR): player heads ran with gradients; fixed.

## Running and next

- O1-fit (relaunched 12:48): teacher pass on L8/L9 replays (L9's choices, mean stick peak 0.48/0.53), S and M fits 75 min, then the
  held-out gates against the 10-24 JEPA (executed vs shuffled AUC 0.843 / 0.772 / 0.607 at 1 / 2 / 5 s). Read about 14:05.
- O2-smoke (plumbing on 4 bodies), then O2-trace (both arms 20 min from O1's M network, surgery), then the long run (learn vs
  Terra off, frozen reads from power-on against L9 and the fitted start).

## Repo and data

- Python trimmed 49,312 -> about 13,500 lines (tag pre-core-trim-2026-11-02 holds everything removed). squirrel stays until one
  runs clean (it hosts L9 for the teacher pass and the baseline reads).
- runs/core holds what the system loads and the record keeps: baselines (hash-verified; lab/baselines.json points here), L8/L9
  replays, sense readers, token projection, Terra's notebook and bar, game saves, lab state. Deleting the rest of runs/ (about
  2.9 TB) waits for the owner's override naming the paths (charter protocol 7).
