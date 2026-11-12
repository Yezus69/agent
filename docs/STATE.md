# State (2026-11-12, evening): 1 star of 120, no second star. A four-arm frozen test of learning from its own star lives is running (R581). Read this, then AGENTS.md

**Running since 11-12 (R581): does the agent learn from its own star lives when it is given them?** The owner ruled out
any data of people playing and any rule change (H1-H7 are fixed). The agent's 99 star takings were never kept in a form
it can learn from: 62 fell in frozen runs, none is whole in a replay, 22 survive as 20-minute windows of state and pad.
Offline on those 22: the policy's linear layer makes the pads of left-out star lives +0.30 nats more likely (other play
+0.08), rising with the number of lives (2, 4, 8, 16: +0.05, +0.18, +0.24, +0.30); a linear read fitted to 'the star
comes within 60 s' reads left-out star lives at AUC 0.999 in their last 10 s and 0.98 a minute ahead. In play it is not
shown yet. Four frozen arms, 32 bodies and 800 body-hours each, no teacher, are under `runs/lab/D1-own/20261112/ab`:
`control` (the O56 merged network), `policy` (the fit), `value60` and `valuelife` (search reads the forecast, `--ww 1`).
Process ids in `ab/pids.txt`; about 11 h for the first two, 19 h for the others; they write about 120 GB.
Read them once all four `meta.json` exist: `scripts/frozen_read.py ab/control ab/<arm>`; primary is stars per
body-hour (control expected 0.03-0.04, about 28 stars). Every tick's state and pad is kept (`--dump -1`), so the next
fit has every new star life whole. **Keep `--dump -1` on every frozen run from now on.**

**Disk.** 245 GB free at the launch (the owner freed the six folders of 11-11). A learning run writes 42 GB when it
ends: check `df -h /` before every launch.

## Where the agent stands (all 15,232 body-hours on disk, R561; the 11-11 reads R562-R580)

- **One star, 'Behind Chain Chomp's Gate'**: 99 real takings before 11-11 (62 by frozen weights with the planner), no body
  ever held two. The start network takes it about once per 120 frozen body-hours; the frozen arms of 11-11 took 1 in 690.
- **In the course**: the median visit lasts 63 s, 76 percent end in a death, 94 percent of those by the Chain Chomp. Of
  124,213 visits within 300 units of the post, 4,995 stood on it, 2,438 landed a pound, 227 released the Chomp, 99 took
  the star. P(pound | a life on the post top) is 0.118 over the record and 0.08-0.25 in the arms of 11-11.
- **Toward a second star nothing has happened**: no visit ever stood within 1,500 units of the summit (highest stand 2,742
  of 4,293), never a cannon, a shell or a heavy lift (the summit star needs one).

## The recipe as built: each part, its signal, why compute strengthens it, what 11-11 measured

One network (`couch/agent/one.py`), one loop (`scripts/one.py`), read under a goal sentence.
1. **Predict what its presses do** (trunk, two latent models). Signal: its own next frames and senses; every tick is a
   label, so more bodies give more. Measured: executed against shuffled presses at 2-5 s 0.85-0.86, and 0.89-0.90 after
   160 more body-hours (R571). The state reads 'on the post top' at AUC 0.99 and 'airborne' at 0.84 (R573).
2. **Value in the game's own terms.** Two forecasts fitted to what really followed, never to their own output: counter
   events of the next seconds (head `out`) and whether this life ends with the goal's event (`win`, a linear read of the
   state). Every row of every life is a label. Measured: a coin within 3 s at AUC 0.92 on unseen bodies (R563), its
   correlation with what followed 0.31 to 0.65 in 160 body-hours (R571). A star forecast fitted on three star lives reads
   a fourth at 0.75-0.99 in its last 10 s and rises weakly at a pound on fresh play (AUC 0.72-0.79, R573); it is alive
   in the learner within an hour (R575). Search does not read it yet (`--ww 0`).
3. **Search** (64 imagined 3-s futures per choice; candidates, depth and sharpness are the compute knobs). Measured in
   three frozen A/Bs (R564, R567, R570): search lives collect 1.5-2.0 times the coins of lives played by the policy alone
   and stand on the post top 1.8-2.5 times as often. It follows the teacher-taught progress sense; the coin forecast in
   its score added nothing. A sharper pick is worth more of everything search values: coins 1.19, 1.39 and 1.32 times at
   `--kappa` 0.5, 0.25 and 0.125 against today's 2 (R574, R576, lock-step); in real time, cut at minute 33 by the disk,
   course entries 1.27, lives at the post 1.48, coins 1.17 +- 0.09 (R579).
4. **The policy learns a choice only when the real outcome confirms it** (`confirm`): imitate the pad played by how much
   more counter events followed than the play-time forecast said, and, in a star life, by how little the star was
   expected; through the policy's linear layer. Every outcome credits the decisions before it. Measured: under a hold on
   every row nothing moves (+0.002 nats on credited pads, R568). Offline and un-held, coin credit carries to unseen
   bodies (+0.25 nats, z 6.4; shuffled -0.02); frozen, that policy alone collects 1.21 times the coins per hour of life
   at 0.82 of the course entries and 0.72 of the search lives' coins (R570). Star credit from the vault's six takings
   carries to an unseen star life offline (+0.12 nats) and not onto the pound (R572); in the learner it is not shown:
   -0.06, -0.10 and, with the hold no longer moving the linear layer (the code's state), -0.01 at the cut (R575-R580).
5. **Goals are sentences** (`--goal "a|b"`): a frozen local text encoder gives each a vector; a linear map of it shifts
   the state read by the policy, the progress sense, the forecasts and search. A new star is one more row. Measured: with
   the new sentence's sense free it learns the teacher's ratings in 15 minutes and those bodies spend 0.57-0.72 of the
   others' time at the old star's post (R571); frozen, in real time, the same weights do 0.79 (R577).
6. **The teacher, once per new thing** (`--teach`, `--judge-new`, `--judge-tokens`): a hard token budget in code; it sees
   only lives of the named sentence that claim progress or found new places. Measured: 19,700 and 15,000 tokens per
   body-hour in the two runs against 300,000 before, the route kept; flat while a budget lasts (R569, R571).
7. **What was learned before is held, except where a fresh signal speaks** (`--hold`, `--hold-taught`, `--lr-warm`): the
   policy and the teacher-taught senses are pulled to the start network's reading; a cold optimizer warms up. Measured:
   50 and 160 body-hours of learning keep the route (frozen 18.7 course entries per body-hour against 16.5, R567);
   without them the player was gone in 64 (R565).

## Which link fails, sized, and what that rules out

- **A new goal has no slope past ground already stood on.** Under the summit sentence the teacher's ratings of lives peak
  in the middle of the field (31-39) and are lower on the nearest and highest ground bodies reached (26-27): a rating
  says how far a life got along the rubric, not which way the goal lies. 3.9 M tokens and 236 body-hours moved bodies
  off the old spot and nowhere new (highest stand 1,243; R569, R571). Rules out: that a sentence cannot steer the agent;
  that rating lives can lead where no body has been.
- **The decisive act of the one star is one press short.** In the air above the post the policy proposes Z on 0.15-0.26
  of decisions and search plays it on 0.24. Nothing moved it on 11-11: not the hold, coin credit, star credit from six
  takings or a sharper search (R567-R576). The pound has no outcome in the game's own terms until the star.
- **The game's own outcomes are rare, and the hold that keeps the route leaves them no room.** 15 coins and 0.008 stars
  per body-hour; credited decisions are half a percent of a batch. Un-held, credit helps where it speaks and moves the
  policy where it does not (R570). Rules out: one hold weight for everything; credit through a deep head (R562).
- **Teacher tokens do not fall by themselves.** The gate shows the top share of lives against their peers at a fixed
  cadence; 6 of the first 81 life reviews (21.8 k tokens each) raised the best rated peak.

## How to run

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (236 pass). After any change to the loss, a
  three-minute learning smoke first (`--envs 32 --minutes 3 --cap 200000 --reserve 20000 --resume-from <run>/learn`):
  the unit tests do not run mixed precision or the learner process.
- **Memory and disk first.** A learning run takes about 50 GB of memory (39 GB shared; `/dev/shm` is 63 GB) and writes
  42 GB at its end; a frozen arm of 32 bodies takes 6 GB and writes 4-7 GB. The box has 125 GB, no swap, about 25 GB
  never free. One learning run at a time; `free -g` and `df -h /` before every launch, side reads included.
- **Nothing heavy beside a real-time read**; a learner on a card shared with frozen arms makes 1.3-2.8 updates per second
  (4.6 alone), so size its minutes by updates.
- A frozen A/B (two 4090s, real time): `scripts/one.py --run <dir>/a --ckpt <net> --frozen 1 --rt 1 --envs 32
  --minutes 80 --device cuda:0 --gpus 0 --seed <s> --archive 1 --plan-share 0.5 --judge-every 0`, the other arm on
  cuda:1 (lock-step on one card: drop `--rt 1 --minutes`, add `--hours 40`), then `scripts/frozen_read.py <dir>/a
  <dir>/b` once both `meta.json` exist. Under a sentence: `--goal "<one it knows>"`.
- A learning run: `--envs 32 --minutes <m> --ckpt <net> --resume-from <run>/learn --device cuda:0 --gpus 0
  --learn-device cuda:1 --mem 1 --ev-pay 0 --judge-every 0 --hold 1`; with the teacher add `--goal "a|b" --teach "b"
  --judge-tokens <millions> --judge-every 300 --judge-review 4 --judge-new 1`, say the budget first, and end the run
  when the budget ends (a taught sense with no teacher and no hold drifts back, R571).
- Networks: start `runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt`; with the fitted coin forecast
  `runs/lab/C2-forecast/20261111-135210/fit/net.pt`; replay, reserve and vault (four star lives) to resume
  `runs/lab/C7-hold/20261111-181147/learn`; two sentences and teacher answers `runs/lab/C10-summit2/20261111-203522/learn`.
- Surgery: `scripts/one_surgery.py <run> --device cuda:2 --out <file>.json`; the 11-11 read scripts are in
  `runs/lab/C0-reads/20261111/off`.

## Next, in order

1. **A slope for a new goal: the teacher orders places, once per new place.** One call ranks a view of each known place
   by how far along the way to the sentence's goal it lies; the rank is the progress target of every row whose place sense
   is confident, the frontier is the best-ranked place, a new place is inserted on arrival. Tokens then follow new places,
   not body-hours. With it the gate: show a life only when its own sense claims above the best the teacher has rated.
   Untested; my odds that it puts a body above 2,000 on the mountain within 300 body-hours and 1 M tokens: 40 percent.
2. **Rerun the two runs the disk cut**: `--kappa 0.25` against 2 in real time for 80 minutes (then make it the
   default), and C17 for 50 minutes on a free card (is the star's credit above +0.03 on the vault's star lives?).
3. **The star's value in search**: frozen A/B of `--ww 1` against 0 on a network whose `win` forecast is alive, and of
   star credit against none; primaries P(pound | post top) and releases. Then credit by the forecast's rise across a
   decision, so that the pound has an outcome before the star.
4. **Coin credit without the commute tax**: with the hold as the code now has it (uncredited rows only, the deep head
   doing it), 100 body-hours and a frozen read of the policy-alone lives; lookahead for coin credit from the whole ring
   (28 of 128 rows per window count today).
5. Cut `fit_state`'s one-line bridge for two-output forecast heads once the start network is re-saved.

## What the record says (details in docs/FAILED.md; grep it before proposing anything)

- A drive the agent can satisfy cheaply is farmed: novelty, rarity, learning progress, a learned predictor of reward.
- One tick of one pad carries almost no information about any return; held decisions and chunks do.
- The teacher rated places, so the weights learned the commute it graded and nothing past it; rating lives is weaker still.
- Views are not places, and the agent moves the camera.
- Hand-written behaviour buys a number and leaves nothing learned.
- Few positives (credited decisions, star lives) are memorised by a deep head and carried by a linear read of the state.
- A hold on every row silences any signal that speaks on few rows; hold only what nothing is teaching (R566-R571).
- Runs do not repeat per seed here; batches of 8 have misled many times. Read an arm only after its `meta.json`.
