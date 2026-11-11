# State (2026-11-11, night): the repo is cut to one architecture, the network learner. 1 star of 120, no second star. Nothing is running. Read this, then AGENTS.md

## What the owner decided on 11-11 (his words are in AGENTS.md)

- One architecture from now on: the network learner (`scripts/one.py`, `couch/agent/one.py`). The touch agent, the
  world-model agent, the experiment-card ceremony and about 40 read and fit scripts left the tree; everything is at the tag
  `pre-cleanup-2026-11-11`. 658 files and 55,600 lines became 55 files and about 16,500.
- An LLM may teach during training; it costs money, so its calls must fall, and the agent must end up better than its
  teacher. The trained agent plays with no LLM.
- Keep the repo small, keep the surgery tool, and do not spend a run on what can be worked out from the record.

## Where the agent stands

- **One star: 'Behind Chain Chomp's Gate'.** Taken 9 times in training with the teacher (Terra) in the loop (R402-R405,
  R411, R419-R421, R425) and 4 times by frozen weights with no LLM, in real time, from power-on on new saves (R407 twice,
  R410, R424). About one star per learner-hour at best; no second star; a Terra-sparse chain made the frozen player worse
  (R424: 2 pounds on the post against 16).
- **What the network learns is what it is paid for and what happens often**: the walk to the castle and the course, coins
  (+26 to +39 percent by frozen copies, R473/R474), leaving water. Paid for anything it can produce cheaply, it farms it
  within an hour (rarity through the camera R543/R549, true height up a dead-end face R548, a learned predictor of stars R497).
- **The open problem** is the first success at each new thing and then learning from it faster than a teacher can teach:
  the next star cheaper than the last. Nothing in the tree does that yet.

## The one architecture, as it is in the tree

`scripts/one.py` (3,568 lines, 217 switches) has been run in two ways. Which of the two is the learner to keep is not decided.
- **Learning with the planner and the teacher** (11-04/05, the line that took the star): 32 bodies play, the planner searches
  the network's own world model, every part of the network is trained by gradient from its own lives (`train_loss` in
  `couch/agent/one.py`), Terra reviews lives and checks practice tries, and a practice engine returns bodies to frontier
  spots. Command of record: card O15-on at the tag. Networks: `runs/lab/O13-train/20261105-122530/learn/net.pt`, baselines
  in `runs/core/baselines` (o8_start.pt), saves in `runs/core/saves/o8`.
- **Held decisions written in closed form, no LLM** (11-07 to 11-10): the trunk is frozen (`--frozen 1 --plan off`), the
  policy's fast layer is solved from every own pay (`--write`, `--bout`, `--pool`), several processes learn as one. Latest
  network: `runs/lab/O56-three/20261108-013218/merged/net.pt` with `writer.pt`. It learns coins, not stars.

## How to run (checked after the cleanup on 11-11)

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (about 290 tests, 100 s).
- A frozen read (no learner, no LLM; 8 bodies, 2 minutes, ran clean):
  `~/venvs/gpu/bin/python scripts/one.py --run runs/lab/<name>/a --ckpt runs/lab/O56-three/20261108-013218/merged/net.pt --frozen 1 --envs 8 --minutes 2 --device cuda:2 --gpus 2 --seed 1`
  then `scripts/frozen_read.py <run>` (stages from the castle to the star) and `scripts/post_read.py <run> 30`.
- Model surgery on any run that kept its replay: `scripts/one_surgery.py <run> --device cuda:1 --out <file>.json` (what each
  part learned, what moves it, how the heads read the agent's own frames, whether credit reaches the choices that caused pay).
- The lab launcher is gone; scripts start directly. A learning run with Terra spends Codex money: say the calls per
  body-hour before starting one.
- Box: two RTX 4090 (cuda:0/1), RTX PRO 5000 72 GB (cuda:2, the games render there), 128 GB. Never delete under `runs/`.
- Judge a change on 24 bodies or more against a control run in the same session, from frozen weights, and look at a
  contact sheet (`scripts/film.py`) before believing a number.

## Next, in this order

1. **Strip `scripts/one.py` of the switches the record settled**, one group at a time; after each group run the tests, the
   frozen read above, and load both networks named above (old weights must still load). Not done on 11-11: every group
   reaches into the play loop and into fields stored in the network, and the teacher path cannot be exercised without paid calls.
   - genomes and temperaments: `--genomes --genome-* --breed* --mutate --jitter --pop-* --temper*` (R486, R490); class
     Population, `knobs`, the network's `fast_gv / fast_gq / fast_gk`, `gene_out`; scripts/tests/test_population.py.
   - the precursor sense: `--precursor* --star-window` (R495, R497, R499); classes Precursor and History, `plan(prec, pf, pm)`.
   - rarity pays and place senses: `--novelty-* --spot --where --pay-own --pay-new* --pay-nodes* --pay-gate --pay-smooth
     --pay-quantile --pay-window` (R508-R513, R519, R526, R530-R549); classes Novelty, OwnRecord, Fresh, Nodes;
     `couch/agent/far.py` (its fit scripts are already gone); scripts/tests/test_novelty.py.
   - oracle arms and diagnostics: `--oracle-place --oracle-up --oracle-pound --pad-off` (quarantined by H1).
   - the star reflex and the star sense: `--star-reflex --star-sense --sense-scale --star-q --star-hold` (R479-R484);
     class StarSense, the network's `fast_star`.
   - `--press-cost` (R527), `--far` (R529).
   - the tests of all of these in couch/tests/test_one.py and test_bouts.py (3,700 lines together).
2. **Decide which of the two ways of learning stays**, from a surgery read of each on its own replay, not from a new run.
3. Only then the open problem above, on that one learner.

## What the record says (details and numbers in docs/FAILED.md; grep it before proposing anything)

- A drive the agent can satisfy cheaply is farmed: novelty, rarity, learning progress, contingency, a learned predictor of
  reward paid as reward. Use such senses to choose what to practise; let the game's own pays check them.
- One tick of one pad carries almost no information about any return; held decisions and chunks do.
- The teacher rated places, about one frame in 1 to 4 s, so the weights learned the commute it graded and nothing past it.
- Views are not places, and the agent moves the camera: every appearance-based place or progress sense was moved by it.
- Hand-written behaviour buys a number and leaves nothing learned (the star reflex R479-R482; the touch agent).
- **The touch agent (11-10/11, at the tag)** finds its own body in 14 s, its controls in 10 s and its moves in 3 minutes,
  reaches the castle door within 8 minutes on about 1 trip in 3, and never entered a course. A small network trained on
  every body's own choices (will I get there with my controls, what pay follows) raised the door to 11, 11 and 12 of 24
  against 5 of 24 in the same session and cut water from 31 to about 10 percent of play (R559); nothing past the door moved.
- Runs do not repeat per seed on this box. Batches of 8 have misled many times.
