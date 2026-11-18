# One on SM64

The persistent save holds one of 120 stars, Behind Chain Chomp's Gate. No new star. On November 18 (afternoon) One was given
a goal: it can be handed a view from its own memory and is learning to get there. That is the first rung of the loop the
owner asked for that day: reach what is in memory, keep a memory of what was reached, try new things from its edge.
Everything is under `runs/lab/One-reach/20261118/` ([NOTE.txt](../runs/lab/One-reach/20261118/NOTE.txt) is the run log);
results R714-R718 and later in the ledger. Built with Astra (GPT-6.2 Astra through the Codex CLI), which wrote the offline
fits, the exam reader and rule, the proposer and the bank, and audited each version of the learner before it cost a run.

The morning's work (reach as an exploration pay, live1-live5, the recurrent-memory bug of the rewrite and its fix in commit
c3540220, the corrected frozen parent: 309 barred-wall visits, 57 past, 10 on to the slope, nearest 4,931 units from King
Bob-omb in 48.4 body-hours) is in this document at commit 56761635 and in R709-R713.

## What was measured on November 18 (afternoon)

- The state One learns from keeps what the stick did for about a second: a random stick draw held 0.4 s explains 5.8 percent of
  how far the body moves in 1.2 s, 0.4 percent of the trunk state's change, 0.1 percent of the reach embedding's displacement;
  the state's best stick-set direction is "moving now" and is gone 3-6 s after release (R714, `runs/lab/One-grip/20261118`).
- Hindsight on single delivered pads carries no goal: swapping the goal flips the preferred pad at 6 of 1,654 starts (R715,
  R716). With the patch correlation between the two frames as an input it carries 0.06 nats (pilot3) rising to 0.27 (pilot6).
- pilot1 (hindsight plus V-trace on assigned goals, 73 body-hours): no obedience, in its own log or frozen (R717).
- pilot3 (patch correlation input, arrival at view cosine 0.904): frozen, real time, physical arrival within 100 units,
  commanded minus the other goal: registered past-view exam, final minus start +0.049 [-0.001, +0.096]; forward goals +0.13
  pooled over five arms on 301 assignments against -0.14 for the untrained start (R718). The registered pass is unresolved:
  no goal-shuffled training run exists.
- pilot4 (commanded bodies draw a pad every 8 ticks and hold it; stick advantage learned only from assigned goals; shaping by
  the time head; decision-level learner from minute 21): pixel arrival of forward goals 16.9 percent commanded against 9.6
  watched over 40 minutes; Astra's physical read of the same run 44.9 against 39.0 percent (the watched body already passes a
  donor's view 1-4 s ahead four times in ten).
- A model of what a held pad does to the view (`Flow`): fitted for two minutes on 20,602 held decisions, on held-out bodies
  it explains 45 percent of the 0.8-s patch shift (32 without the stick) and names the held stick among 25 from the shift in
  27 percent (top three 47). The plan score of the stick that was taken correlates 0.31 with getting nearer the goal view
  when the goal's content is in view and 0.10 when it is not.
- pilot6 (planning with `Flow`; the goal is the nearest view ahead on a stored life that still looks different), first 15
  minutes, pixel arrival: the next view on a stored life is reached 50-60 percent of the time, chains of up to 17 hops, forward
  goals 20-30 percent commanded against 11-16 watched, an own earlier view 2 percent against 0.3. No physical read yet.
- Frontier flags from single views are unreliable: about seven in ten flagged frames lie at places memory already holds
  (Astra, `frontier4`). Travel depth by the shortest stored way from power-on (`--goal-deep`) is the replacement; untested.

## The learner

Frames go through the frozen DINOv3 encoder and the frozen causal trunk with g6's recurrent memory. The plain policy (g6) is
unchanged; its learning is off in these runs (`--lr 0 --vlr 0`). New, all in [the network file](../couch/agent/one.py):
- `Goal`: the token grids of the current frame and of a goal frame go through one small transformer together, with the patch
  correlation between them and the trunk state; outputs a time-to-reach distribution, a residual on the pad logits, a value
  and a stick advantage. `Flow`: the patch shift a held pad will cause, and `Flow.plan`, which scores every stick by how well
  its predicted shift closes the gap to the goal view.
- Actors keep 3,000 ticks of every body's frames. A body whose view matches a stored frame of another body or an earlier life
  is handed a view further on that life (or one of its own earlier views), holds each drawn pad 8 ticks, and on arrival is
  handed the next view of the same life. A fifth of goals are drawn and watched but not commanded: commanded against watched
  arrival is the run's own learning curve (`curve.py`).
- The learner trains the module from hindsight pairs of every tick (time head, pad residual), from the held decisions of
  assigned goals (V-trace on arrival pay shaped by the time head, policy gradient with normalised advantages, stick
  advantage) and `Flow` from every completed hold.
- Astra's files: `scripts/reach_fit.py`, `scripts/reach_exam.py` with `EXAM_RULE.txt`, `couch/agent/propose.py` (which stored
  continuation to command; wired as `--goal-propose`, off), `couch/agent/bank.py` (a bank of stored lives shared by all actor
  processes; not wired yet).

## Not done

Bodies do not yet get further than before: the plain network is untouched and no run has shown a rise on the course
yardstick (`scripts/summit.py`: wall passes, the slope, distance to King Bob-omb). The steps in order: stored lives that go
deepest are followed to their end (`--goal-deep`, then the bank); the body tries new things there; what gets further is
learned into the plain network (self-imitation), which is what a frozen exam reads. Goals are still views only; a hit or a
counter change as a goal is not built. Words on the goal input are not built.

## Running One

Latest launcher: [pilot6/launch.sh](../runs/lab/One-reach/20261118/pilot6/launch.sh) (learner on cuda:1, actors on cuda:0 and
cuda:2, through `capped`). Read a run while it plays with `~/venvs/gpu/bin/python runs/lab/One-reach/20261118/curve.py <run> 5`.
Frozen exam: `exam3.sh` / `exam4.sh` (Astra's launcher: fork wave then the registered past-view wave, real time), read by
`scripts/reach_exam.py`. Stop a run with `touch <run>/A*/STOP <run>/learn/STOP`. Reach (the November 18 morning exploration
pay) is still in the code and off (`--reach-pay 0`); the checkpoint needs `--reach-init runs/lab/One-explore/20261118/psi_gated.pt`.

The append-only ledgers and prior evidence live under `lab/` and `runs/`.
