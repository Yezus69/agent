# Next session: take Big Bob-omb on the Summit, and earn over 50% odds

You are the lead ML engineer on **One**, the single architecture in `/home/yezus/agent` (branch `core`). Read `AGENTS.md` first (H1–H7 are binding), then this file to the end (the appendices hold the measured facts, ledger R809–R841). Think like David Silver or Ilya Sutskever: first principles, the number first, and no giving up.

## The goal, and how "over 50%" is measured
- **The star.** The trained agent takes **Big Bob-omb on the Summit** with frozen weights: real time at 10 Hz, from power-on with the one-star save, and no LLM at play. Then it does so again, more cheaply, for the next star.
- **The odds the owner wants above 50%** are the probability that the frozen agent takes the King's star in the standard exam: 24 bodies × 20 minutes from power-on (`exam.sh`, adapted to run exactly the trained controller). "Over 50%" means a per-body star rate of at least about 3%, measured on at least two exams on different seeds and reported with a 95% interval. A number the measurements do not support is never written. If the budget ends below 50%, say the measured number plainly, say what binds, and give the next build.
- **This is not a premise-test session.** Build, train, measure, fix, and train again until the star or the budget ends. At most three offline tests in a row without a build or a run.

## The owner's terms (his words, 11-20)
- "real ML engineer wont give up". "dont give up solve the core problem and not write it off as failed you can make mistakes too."
- The agent learns like an 8-year-old in a new game. It owns the controls, knows where it is, commits to going somewhere, and learns from one success and one hit. "8 year old boy dont have precise slam system in their head": the map lives in what it learned. It learns abstract skills (run, climb, dodge, grab, throw), so each next star costs less.
- One architecture, delete before adding, no hand-written behaviour, no per-game or per-star logic, no reward pile (a term per symptom). No human gameplay data, no restores, telemetry only to evaluate (H1–H7).

## Authorised by sending this prompt (the owner edits before sending)
- **Fleet:** 12 hours in total. Learning runs of up to 4 hours each start without asking; state the memory, disk and what the run decides before each launch. One learning run at a time (96 GiB pool); stop with STOP files, never pkill.
- **Curiosity:** the frontier pull of step 4, episodic retrieval novelty, is allowed. Strike this line to forbid it.
- **No LLM teacher** unless the session shows why one would teach what the agent's own play cannot, and how its calls fall.

## Where One stands (details and evidence in the appendices)
- **Frontier.** The best configuration (`runs/lab/One-map/20261120/king4.sh`: held decisions, episodic memory, familiarity drive) makes 8 gate passes per 40 minutes on 128 bodies. It has made 2 slope visits and never reached the summit. The nearest approach to the King is 4,221 units.
- **What its frozen state already knows** on familiar ground: absolute heading to 3.6° (not explained by position), position to about 260 units, and its step motion at R² 0.9. Episodic retrieval on the VLAD place code recognises places past the barred gate (median 509 units over 15 lives; 60% same side). Fitted probes fail there.
- **Why it stalls.**
  - It never commits. Push directions before the 25 gate crossings are as scattered as before turn-backs (0.31 vs 0.31), so crossings are luck along one heading.
  - The episodic memory's pick at the gate is no better than chance under any value, rule or frame, and memory decisions carry about 1/60 of the learning credit and never press B.
  - A star's credit reaches about 3 s back, and the two kept star clips give zero policy credit (one-sided self-imitation).
  - The trunk has been frozen since 11-05: 1.6M of 18M weights learn.
  - The familiarity drive favours staying at the bars. The policy presses camera buttons on about 40% of ticks, and a hard 1% floor keeps START and every camera button pressed.
- **Dead ends; do not rebuild:** SLAM or geometry priors; path integration from the senses; optical flow; count novelty over k-means place cells; the frame-familiarity pull; changing only the memory's value.

## The plan: each step is a build and a run, and ends in a measured gate with its bar written first
1. **Make every success count (credit).** No exploration gain survives a learner that cannot keep it.
   - Turn on the life-length objective target (`--objective-first`).
   - Make self-imitation two-sided on kept lives, with windows across the whole kept life (`couch/agent/one.py` `sil_loss`, `Vault.windows`).
   - Put the memory's and babble's choices on-policy: the memory's suggestion becomes a prior inside π with its true probability on tape, or memory-led successes are distilled at full weight. Let every decision source press any button.
   - Gate, offline on king4/king5 tapes, then live: after training, the policy's probability of the moves on the crossing windows rises on held lives, and the value rises along kept lives before the success, not only in its last 0.4 s.
2. **Commit to a move (own the controls).**
   - The policy chooses how long to hold, as a learned duration or a trained switch with the elapsed hold as an input, with true probabilities on tape. The launcher's `--hold` clock goes.
   - Replace the hard 1% button floor with an entropy target, so useless buttons can be learned away.
   - Gate, live against the parent in the same session with at least 2 actors per arm: holds of 2 s or more become common, 10 s straightness rises from about 0.55, and passes per gate visit rise.
3. **A brain that keeps learning (the map in the weights).**
   - Add a learning column beside the frozen trunk, zero-initialised into the heads, trained online on the agent's own play. It predicts the next views and the game's verdicts from the pads it sends, with 10–20% fair experiments so it learns what moves do (R831).
   - Gate: its state recognises frontier places better than `h` (R835's same-side yardstick), and a policy reading it learns the gate crossing faster.
4. **Pull toward the frontier.**
   - Episodic retrieval novelty, the distance of a view to every earlier life's remembered views, becomes the life's progress value (R836: it points past the gate). It only works on top of steps 1–2, because today's pick ignores values (R838–R839).
   - Gate: slope and summit visits per body-hour rise across a run against a same-session control.
5. **The fight.**
   - At the summit the King must be grabbed from behind with B and thrown three times. Use commitment, B available in every decision, and one-shot learning from the first throw and the first star.
   - Gate: grabs (`scripts/summit.py`, evaluation only) and King stars in training.
6. **Exam and odds.**
   - Frozen real-time exams of exactly the trained controller (decision rule and memory as a frozen artifact, checked by a config diff), 24 bodies × 20 minutes, on two seeds.
   - Report stars, the per-body rate with its interval, the implied probability of at least one star in a 24-body exam, and frame-to-pad latency.

## How to work
- Before each build, one line on which gap for the King's star it removes. After each run, the frontier numbers from `runs/lab/One-map/20261120/frontier.py` (gate visits, passes per visit, slope, summit, nearest King, grabs) beside the control.
- Size every live test by power first: a doubling of passes per gate visit needs about 200 visits per arm, roughly 3.5 hours at 64 bodies.
- Before calling a test failed, check for your own bug and for a yardstick that cannot pass (oracle ceiling, sample size, estimator, hindsight values), then fix and rerun. Before reporting a pass or a reversal, have a subagent re-derive it with its own code. Read an arm only after its `meta.json` exists.
- Report the number first and nulls plainly. Never word a miss as progress. Append to `lab/results.jsonl`, keep `docs/STATE.md` true, commit before runs.

## Appendix A: measured facts, 11-20 morning (ledger R809–R812, folders under `runs/lab/One-map/20261120/`)
1. **(Superseded: unproven either way, see Appendix B and R823.)** **One's brain does not represent the consequences of its own actions.** On 278,891 fair random held decisions, a model
   from the trunk state `h` predicting damage/death/coins within 3 s got *worse* when told the action (held log-loss
   0.120 vs 0.116 blind); predicted spread over the 18 actions ≈ 0; same with the patch-token place code (`sim/`).
   Every method put on top failed for this reason: hindsight goal controller (0.009 nats/decision, `controller/`), map on
   frame embeddings, controller toward remembered frames (≈0 gain with another life's frame, `held_ctrl/`),
   counterfactual world model in frame-embedding space (picks the true goal sector 15–21%, chance 12.5%, `cwm/`).
   The base u39504 has **no world-model weights at all**; its trunk is frozen; the 11-19 lineage's `wm` was 0.895× copying.
2. **Motor layer:** the old policy redraws its pad every other tick at near-max entropy, holds C-up (first-person, dead
   stick) 15–36% of ticks, frozen agents swim 59–74% of positioned time. Holding a direction 0.4–0.5 s gives real control:
   fair random held draws on the ground land in the stick's camera-relative sector 47–56% (chance 12.5%) (`probe/`).
   `--hold N` and `--babble p` exist in `scripts/one.py` with exact behaviour probabilities on tape.
3. **Place sense:** the frame embedding `e` recognises the same place across lives 7% at a 1% false-match rate; VLAD over the
   DINOv3 patch tokens 29% (`vlad/`, vocabulary `vlad/place_vocab.pt`, `--place-vocab`); nothing recognises places beyond
   the gate (superseded: retrieval does, R835); camera turned >90° breaks every appearance code (4–7%). Patch tokens are NOT on old tapes (19 KB/row).
4. **Best result of the day:** episodic memory keeping the *best* outcome per place (`couch/agent/memory.py`, `--episodic`)
   + held decisions + familiarity drive: 8 gate passes per 40 min (vs 1–3 before), 2 visits to the iron-ball slope, nearest
   4,221 units from King Bob-omb (KBB at x 1636, y 4242, z −5567). Steady, not accelerating. No star. Bodies spend ~27% of
   time in the castle moat and ~15% in menus; in Bob-omb they cluster near the start.
5. Between the barred gate and the King the game emits **no signal at all**; only stars/coins pay. Model-free V-trace learns
   at ~2 updates/s and barely moved the policy (surgery: 1 paid row in 22,260 in the last pre-session round).
6. Infrastructure that works: `runs/lab/One-map/20261120/data.py` (tapes + telemetry aligned for offline grades),
   `frontier.py` (gate/pass/slope/nearest-King per window), `exam.sh` (frozen real-time exam), `king4.sh` (best config),
   `scripts/summit.py`, `scripts/film.py`, `scripts/one_surgery.py`. Base checkpoint u39504:
   `runs/lab/One-act/20261118/cycle/first/round-0001/outcome/net.pt`; latest learner `runs/lab/One-map/20261120/king5/learn2/net.pt`.

## Appendix B: measured later on 11-20 (R813–R841, `runs/lab/One-bee/20261120/`; read before building on Appendix A)
- **Fact 1 is unproven, not established.** Its test (`sim/test.py`) and my re-check (R814) both lacked power: MLPs, no permuted-action arm, a loose fair filter, and a death target whose positives mostly already had health 0. An independent red team (R823) used gradient-boosted trees and a cross-fit randomization test. It found that a fair 0.4 s move carries a small, real signal about pain within 3 s (z ≈ 5 per fold; riskiest vs safest choice 1.07×) and about death within 3 s (1.8×), mostly in the water. On the trunk state `h` the signal is marginal. My claim that the target had no action signal was wrong.
- Sustained holds show a weak direction effect: holding a direction for 2 s improves the death-within-5 s fit by 0.7–5.7% over 3 seeds (permuted directions always worse, −4.5% to −28%; R824), but on only 27 held deaths and the same degenerate death target; pain +0.6–1.6%.
- The patch tokens do not carry a held stick's effect better than `e` (38.7% vs 41.9% balanced; true displacement 44.7%). The input is not the bottleneck at 0.4 s; momentum is.
- Superseded in part by R833: summed rotation changes cannot be integrated (1.08–1.18× after 30 s), but One's state reads absolute heading (3.6°), and dead reckoning with that compass erred 0.50–0.54×. On a per-tick capture, generic optical flow failed too (flat-shaded grass and sand, Mario filling the close camera view, C-button turns; path error 1.19×), and so did an 8-number self-supervised motion code. Caveat: the recorded camera yaw is the stick's reference (`c->yaw`), which leads the rendered view during C-button turns, so every rotation number may be partly a label artifact. The capture (frames every tick) is in `runs/lab/One-bee/20261120/capture/run`, but it lacks the rendered yaw.
- A sparse one-shot memory ("mushroom body", code in the run folder) kept what it learned within one stream (0.95–1.06× across runs; one variant missed its 1.05 bar). One-shot learning itself was not measured. Nothing at the 0.4 s decision scale gave it an action signal, and it is not wired into play.
- Audit survivors (code lines in STATE.md; refuters ran): the brain is identical in u39504 and king5 (frozen since 11-05; `wm` is zero); a star's credit reaches about 3 s back, mostly reinforces the last ~0.4 s, and the two kept star clips give zero policy credit (one-sided self-imitation); memory decisions (46%) carry about 1/60 of the credit and never press B; the memory drops each tape's last 1,200 ticks, so frontier progress never enters it; the familiarity value favours staying at the barred gate; a hard-coded 1% floor keeps START and every camera button pressed.

## Appendix C: storing the map in the weights (11-20 afternoon, R825–R841)
The owner (11-20): an 8-year-old has no SLAM; he builds the 3D map in his head as he plays and remembers it, so the map must live in the agent's world model or weights. Geometry priors and SLAM fail on this rendering (10-24), and even with oracle poses the explorer never approached the summit (09-24).

Measured (each survived its controls unless marked):
- **Compass.** The frozen trunk state reads absolute camera heading to a median 3.6° in Bob-omb on two body splits. True position alone gives 20°, so it is a heading sense, not position (R833, R841; oracle probes).
- **Position.** On familiar ground, `h` reads Mario's position to about 260 units. Two direct reads beat compass dead reckoning over 30 s (264 vs 646 units, R841).
- **Frontier recognition.** Leave-one-life-out retrieval on the VLAD code placed past-gate views from 15 lives at a median 509 units, but only 60% matched a view also past the gate (R835, R838). Fitted reads fail there: compass 57°, position 2,350–2,675 units (R833).
- **What actions do.** A world model used its pads only when trained on fair random moves (R831, suggestive).
- **The binding constraint at the gate.** The memory's single pick prefers crossing moves under no value, rule or frame (R838, R839; world-frame conversion verified, R841). The policy's push directions are as scattered before the 25 crossings as before turn-backs (0.31 vs 0.31). Each crossing's average heading is consistent across crossings (0.67), so crossings are luck along one heading (R840).

**One next test.** Does committing to a direction for seconds turn that luck into a habit? The agent would recognise the gate strip by retrieval (113 units there), take the world heading its own past crossings held on average (from its own tapes, through its compass), and hold it for 2–4 s. Compare against the same agent without the commitment, live, at least two actors per arm, with its bar written first. It is a learned-from-own-experience action, not a hand-written route, and it needs the owner's word on duration. Odds: not estimated until it runs.

## Appendix D: mistakes of earlier sessions, do not repeat
- Building before measuring a premise, and then measuring premises for a whole session without building anything that moves the frontier.
- Long runs without evidence; short runs too underpowered to show anything (size by power first).
- Reward terms stacked per symptom.
- Claiming more than the data said: a null from a model without a permuted-action control (R814); a "sense" without the control for what else explains it (R841); value AUCs that are hindsight on both sides (R836–R838); a pass whose bar was written after a preview (R835).
- Own bugs called failures: a transition-normalisation bug, camera-frame actions, a centroid yardstick at the frontier, a step-spacing bug (R830–R833). Check your code and yardstick before writing FAIL.
- Thinking of the 8-year-old too late. Start there.
