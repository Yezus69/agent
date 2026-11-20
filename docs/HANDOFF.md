# Handoff prompt for the next session (written 2026-11-20 by the session that failed to get the star)

You are the lead researcher and ML engineer on **One**, the single architecture in `/home/yezus/agent` (branch `core`). Read
`AGENTS.md` (the owner's charter, H1–H7) before anything; ignore `docs/STATE.md` history except as evidence.

## The intent (the owner's, keep it in front of you)
- One agent that **learns to become intelligent in any game** from the screen, the pad and the game's own text, and **WINS**.
  It must **love winning**: given enough compute it beats any player at any game (SM64, Bloodborne, Fortnite, a robot sim).
- SM64 is the test: all 120 stars with the same code, bosses included. **First test: Big Bob-omb on the Summit. No cheating.**
- Think like an **8-year-old new to the game**: he owns the controls in a minute, knows where he is, sees the iron ball coming
  and steps aside before it hits, learns from ONE hit and ONE success, goes round the bars instead of pushing them 50 times,
  climbs the hill because the star is up there, and every next star costs him less.
- **One unified mechanism, not a pile of rewards.** No reward per behaviour ("pay for dodging", "pay for the course") — the
  owner rejects that as brittle SM64 hacking that dies in Bloodborne. The agent's values: the game's own verdicts (the
  brief's counter schema: stars objective, coins progress, lives/health loss) and whatever the one principle implies.
- The owner dislikes plain novelty-seeking ("Mario would spend hours in the moat"). Any curiosity term needs his yes; the
  defensible form is learning progress of the agent's own model, graded offline first.

## The rules (abridged; AGENTS.md is binding)
Pixels in, pad out; telemetry (RAM: positions, levels) only to evaluate, never as input/label/reward/threshold/selection.
No human gameplay data, no savestates/placement, no LLM at play, no per-game/per-star logic or text, no hand-written
behaviour. Results count only from frozen real-time play (10 Hz) from power-on. Launch heavy jobs via `capped`; stop with
STOP files, never pkill. Delete before adding; small direct code.

## Your timer: 2 hours of work on code and the core intelligence problem
Compute is for **research** only: offline tests on recorded play and live probes of at most 20–40 minutes, each with its
pass bar **written to disk before it runs**. **No long training runs.** At the end you must give the owner your odds for
the King's star with the evidence behind them. He wants **over 50%** and it is your job to get there — but the number must be
earned by measurements, never asserted; a negative is said plainly (charter, Honesty).

## Measured facts (all from 2026-11-20; ledger R809–R812, folders under `runs/lab/One-map/20261120/`)
1. **One's brain does not represent the consequences of its own actions.** On 278,891 fair random held decisions, a model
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
   the gate; camera turned >90° breaks every appearance code (4–7%). Patch tokens are NOT on old tapes (19 KB/row).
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

## Measured later on 11-20 (R813–R831, `runs/lab/One-bee/20261120/`; read before building on the facts above)
- **Fact 1 is unproven, not established.** Its test (`sim/test.py`) and my re-check (R814) both lacked power: MLPs, no permuted-action arm, a loose fair filter, and a death target whose positives mostly already had health 0. An independent red team (R823) used gradient-boosted trees and a cross-fit randomization test. It found that a fair 0.4 s move carries a small, real signal about pain within 3 s (z ≈ 5 per fold; riskiest vs safest choice 1.07×) and about death within 3 s (1.8×), mostly in the water. On the trunk state `h` the signal is marginal. My claim that the target had no action signal was wrong.
- Sustained holds show a weak direction effect: holding a direction for 2 s improves the death-within-5 s fit by 0.7–5.7% over 3 seeds (permuted directions always worse, −4.5% to −28%; R824), but on only 27 held deaths and the same degenerate death target; pain +0.6–1.6%.
- The patch tokens do not carry a held stick's effect better than `e` (38.7% vs 41.9% balanced; true displacement 44.7%). The input is not the bottleneck at 0.4 s; momentum is.
- No sense of where it is was found. Motion read from One's eyes (tokens or `e`) and integrated over a life erred more than assuming no movement (1.18× the true displacement after 30 s). On a per-tick capture, generic optical flow failed too (flat-shaded grass and sand, Mario filling the close camera view, C-button turns; path error 1.19×), and so did an 8-number self-supervised motion code. Caveat: the recorded camera yaw is the stick's reference (`c->yaw`), which leads the rendered view during C-button turns, so every rotation number may be partly a label artifact. The capture (frames every tick) is in `runs/lab/One-bee/20261120/capture/run`, but it lacks the rendered yaw.
- A sparse one-shot memory ("mushroom body", code in the run folder) kept what it learned within one stream (0.95–1.06× across runs; one variant missed its 1.05 bar). One-shot learning itself was not measured. Nothing at the 0.4 s decision scale gave it an action signal, and it is not wired into play.
- Audit survivors (code lines in STATE.md; refuters ran): the brain is identical in u39504 and king5 (frozen since 11-05; `wm` is zero); a star's credit reaches about 3 s back, mostly reinforces the last ~0.4 s, and the two kept star clips give zero policy credit (one-sided self-imitation); memory decisions (46%) carry about 1/60 of the credit and never press B; the memory drops each tape's last 1,200 ticks, so frontier progress never enters it; the familiarity value favours staying at the barred gate; a hard-coded 1% floor keeps START and every camera button pressed.

## Store the map in the weights: the design and its gates (11-20 afternoon, R825–R831)
The owner (11-20): an 8-year-old has no SLAM; he builds the 3D map in his head as he plays and remembers it, so the map must live in the agent's world model or weights. The record agrees on the negative side. Geometry priors and SLAM fail on this rendering (10-24), and even with oracle poses the explorer never approached the summit (09-24). Today's tests (STATE.md) split the problem into four measured parts:
1. **What actions do** is learnable only from the agent's own experiments. A world model trained on habits ignores the pads (0.0% gain); trained on fair random moves it uses them (2.6% at 0.5 s, 5.1% at 2 s; R829, R831).
2. **New versus known place:** the eyes' place code files the region past the gate under old cells (R826). Single glances alias (R811).
3. **One visit must suffice:** maps fitted by EM or gradients over many samples are lost exactly at the frontier (R829, R830: about 6,800 units past the gate).
4. **Where am I from where I came from:** context helps (clones 11%, R830), and the trunk's 25 s context places Mario within about 260 units in Bob-omb (R829).

The design (one architecture, no reward pile):
- **Fast map, one-shot (hippocampus).** A node is created the first time a view is not explained in context: the current node plus the move taken predict which views come next, and a mismatch means a new place. Edges are the moves actually taken (the record: "revisit graphs only with traversal-measured edges"), with their duration and outcome. Recognition is context filtering plus view similarity, not a single glance.
- **Slow map, in the weights (cortex).** The recurrent world model is trained continuously by replaying the fast map's episodes and the agent's own experiments, so what the graph knows moves into the weights and generalises.
- **Use (Go-Explore with a map).** The frontier is the set of nodes with untried moves. Return means planning a path through the graph and following it with sustained moves (2 s, where moves measurably matter). Explore means experimenting at the frontier, which also trains the world model.

Gates, each with its bar written before it runs:
- M1, offline on recorded tapes: a one-shot graph built online makes distinct nodes past the gate (new-node rate there at least 3× the castle grounds at equal visits), and its context-filtered node places Mario past the gate within 1,000 units (today about 6,800).
- M2, offline: graph paths are walkable (planned length at most 1.5× the travelled length).
- M3, live 40-minute learning test against a same-session control: gate passes per visit rise over the session, and the furthest node advances.
- M4: slope and summit visits in training, then grab-and-throw experiments on Bob-ombs and the King.

Odds stay under 1% until M1–M3 pass. Worked roughly: M1 40%, M2 given M1 60%, M3 given those 50%, star given M3 within about two weeks of fleet time 30–40%, so about 4–5% for the program.

## The previous session's mistakes — do not repeat them
- It **built before measuring** (2 hours on a map/navigator/controller whose premises then died offline). Measure each
  premise on recorded play first, with a bar written first, then build.
- It **launched long runs without evidence** and burned the owner's patience; every live run must be a short test that can fail.
- It **stacked reward terms per symptom** (cell pay, novelty, course weight, pain penalty, max-future value) — brittle.
- It **claimed more than the data said** three times (corrected by the advisor). Report numbers, nulls first.
- It thought of the 8-year-old too late. Start there.

## What the core problem is (my best understanding — re-derive it yourself; the record is evidence, not a verdict)
A winner needs a **brain that predicts what its actions will do** — to itself, to objects, to the game's verdicts — and
**chooses by that prediction**, learning from every second of play, remembering one success and one failure, and wanting
to win (the game's objective) badly enough to master whatever it cannot yet predict. One's brain is a frozen trunk that
cannot predict consequences, so it cannot dodge, cannot plan round obstacles, and needs hand rewards for every behaviour.
The unified core is one brain trained to predict and used to act; how to make that real, fast, and provable in 2 hours,
from your own angle, is your job. Prove each step on SM64 itself (no toy tasks), then tell the owner your odds.
