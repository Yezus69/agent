# State (2026-11-14, 21:50): 1 star of 120. A released body now takes the star within a minute or two, and the direction of that walk is a choice the network learns from its own held runs. The same kind of value does not tell a landed pound on the post top from a missed one, read at the try's start (R603) or at the Z press (R604), and the world model imagines a few percent of what Z does (R606); all offline, nothing built, no run. Read this, then AGENTS.md

**Disk: 1.9 TB free after the cleanup of 11-14 evening** (the owner's order; `runs/CLEANUP_LOG.md`, every path in
`runs/lab/CLEANUP_2026-11-14_bulk.txt`): the frame archives and state dumps of runs before 11-14 are gone (1,626 GB), and the
touch agent's films and choice images (146 GB). Kept: every checkpoint, replay, reserve, vault, memory file, telemetry, log
and result; `runs/core`; all of F1-hands and G1-policy except `val` and `val2`; the full-frame recordings (O22-eyes, O59-trace,
O60-trace); the archives of the nine runs that hold the 22 kept star lives. Films and contact sheets of the other old runs
can no longer be made. **The owner said on 11-14 evening: do not start a new run for now.**

**The last work of 11-14 (R603-R606; offline on the recordings of R596 and R598, no run; scripts and outputs in
`runs/lab/G1-policy/20261114/every`, the corrected reads in `every/aligned`).** The question: should every practice try,
button moves as well as sticks, be chosen by the learned value of held choices? Bars and odds were written before each fit
or roll (`gate_prediction.json`, `press_prediction.json`, `wm_prediction.json`).

- **A fault of mine in R603 and R604, fixed (R605).** `scripts/one.py` writes telemetry after the tick's pad has been
  applied, so `telem[t]` is what the network sees at tick t+1. I had placed chunk starts by `telem[t]`. Both verdicts
  stand, the numbers below are the corrected ones, and two claims fell: 'A in the first chunk lands 16 percent' and
  'practice's schedules hide what one pad does'. Any read that pairs a tick's telemetry with that tick's state or pad is
  one tick off; `every/aligned/tops.py` has the pairing. It matters for reads at the scale of a tick, not for
  distances over 3 s.
- **The value of the next 3 s of pads does not rank the post-top tries that landed a pound: 0.51** (interval 0.45-0.57;
  the bar was 0.65; R603). A net on (trunk state, the pads of the next 3 s) fitted on every remembered 3-s window (1.24
  million) to the pay during it plus the change across it of the 0.99-expectile value, the target of R600. A try: a
  chunk start at which the body, as the state sees it, stands on the post top before a release (1,346 in four wander
  processes, 337 with a pound landing in the next 3 s), each read by a fit on the other three processes.
- **Nor does a value of one chunk's pad, read at the Z press: 0.52** (0.45-0.58; R604). A net on (trunk state, that
  chunk's pad) fitted on every remembered chunk of seven processes (2.88 million) to the outcome over the next 3 s at the
  0.9997 horizon, scored as 'Z now against not' at the 603 new Z presses near the top (130 followed by a landing). Over
  every chunk start over the top with no pound under way it tells in the air from on the ground at 0.46.
- **Nothing is built and no run was made.** The three-arm test was not asked for.
- **The chooser it would replace holds nothing.** The head `q` has an all-zero last layer in `net_refit.pt`, so practice
  draws its move from the teacher-distilled prior and the floors alone. At the post top that draw picks A then Z for 32
  percent of tries.
- **Which move matters some; when Z comes matters more.** 767 of the 1,346 windows hold A with or then Z and 37 percent
  of them land; the others 10 percent: a perfect pick of the move buys 1.5 times the landings. Of 603 new Z presses
  within 1.5 s of standing on the top, the 80 made with the body in the air over the top land 85 percent, the 277 made
  on the ground 22 percent (40 when A goes down in the same chunk), the 246 off the top none.
- **The state and the recorded play hold what the press needs.** A linear read of the state tells one or more pounds
  from none at 0.93-0.99 and in the air from standing over the top at 0.94. Over the top a landing follows 61 percent
  of the chunks in the air with Z down and 12 percent of those with Z up; on the ground 17 and 18. A ridge read of
  [state, Z, Z x state] fitted with the true label on the 1,480 chunk starts over the top ranks 'Z now' in the air above
  on the ground at 0.80. The one-chunk learner spread over all 3.15 million chunks reads 0.51-0.56 with the same true
  label: about 1,100 chunks carry the contrast, and it does not find them.
- **The agent's own value is blind there at 33 s and sees the pound at 5.5 minutes.** At 0.997 a tick the optimistic
  value reads 0.09-0.11 on the post top (a star is 50) and its change separates landed from not at 0.55. At 0.9997 it
  reads 0.43, 1.31 and 3.01 after no, one and two pounds and its change separates them at 0.62; the fitted value of the
  3-s pads 0.52 (eight ways of fitting: 0.47-0.53). With seven processes' memory instead of three: 0.67 and 0.56.
- **The longer horizon loses the walk.** The wander try's direction, the same code and the same 39 held runs after a
  release: 0.33 at 0.997 (sticks it ranks in its top quarter end 510 units nearer the star, bottom quarter 21) and
  -0.05 at 0.9997 (7 and 78). One optimistic value at one horizon cannot serve the pound and the walk: leave
  `--wander 2` at 0.997.
- **The world model leans the right way about Z over the post top, weakly, and not elsewhere (R606).** From the real
  state at a chunk in the air, the imagined state 1.5 s on with the pads really pressed is nearer the real one than the
  imagined state with Z up in 0.71 of 265 pressed chunks over the top (0.67-0.75; bar 0.70) and in 0.58 of 24,920
  anywhere in the course (a world model that ignores Z gives 0.5; in play a Z pressed in the air starts a pound 87
  percent of the time). Its imagined effect of Z is 1-6 percent of the real change of the state. Through a linear read
  of 'a pound is under way' (0.93 on real states), the imagined rise with Z down ranks chunks in the air above chunks on
  the ground at 0.81 over the top and 0.62 in the course, and is 0.22 where the real rate is 0.87. The 5.5-minute value
  on the imagined state 3 s after a press does not rank the presses a landing follows (0.49-0.52; on the real state
  0.66), but the difference between two imagined futures from the same state, Z down against Z up, does at 0.58-0.65.
- **With the fix of R601 the world model improves at play.** Error against 'nothing changes' at 1.5 s and 3 s on in-air
  Z presses: 0.57 and 0.46 before any play, 0.52-0.54 and 0.40-0.43 for the models two processes of the fixed loop ended
  with (R602). In the recordings of R596 and R598 it did not (0.59-0.61 and 0.49-0.52), and wander/wander0 ended its
  hour on a round fitted on star-holding lives alone: 1.03 and 1.02, worse than no model.
- **Nothing the agent has ranks a landed try well**: search's own score of the pads really pressed 0.62; the
  teacher-taught progress sense on the real states 3 s later 0.70 (imagined 0.56); the true label read linearly from
  state and 3 s of pads on 1,000 windows 0.60.

**The last test of 11-14 (R600-R602).**

- **The wander try's direction learned from the agent's own held runs** (`--wander 2`): each round a value of held sticks is
  fitted to the pay during each remembered held run plus the change across it of a value tilted to the agent's best lives
  (the 0.99 expectile, kept beside the 0.9 value search reads), and the try takes its direction from it, mixed half and half
  with the uniform draw. Offline on processes it never saw, the sticks it ranks high after a release end 436-577 units
  nearer the star and the ones it ranks low 14 and -35 (0.43 and 0.45 on 39 runs, R600).
- **Its first hour of play, against the uniform draw** (R602, 64.3 and 73.1 body-hours, same session): **stars 6 against 2**
  (p 0.11), releases 11 against 6, the star 50-170 s after the release (median 82) against 75 and 95 s; course entries 33.0
  against 33.7 per body-hour, post tops 8.33 against 7.13, coins 44.2 against 44.2 per hour of life. A first read in its
  favour, not a result.
- **A fault since R590, fixed (R601)**: the memory's rounds were fitted one layer at a time, so after a process's first
  star some rounds replaced the shared world model and value with a fit on star-holding lives alone. With the fix both
  wander arms keep the route (course entries 33.0-33.7 against 34.2-34.8 in today's arms without a wander try, coins 44.2
  against 39-41): the price reported for the wander try in R596 and R598 was mostly this fault.
- **Stars today**: 16 in 271 body-hours with a wander try (R596, R598, R602), 3 in 135 without. It is still the same star.

**The last work of 11-14 (R596-R599; the owner's direction D074: skills learned into the network, not random draws).**

- **A wander try (`--wander 1`: a practice try that holds one full stick direction drawn at random for 3 s) makes the taking
  fast, and it is the routine's draw, not a learned choice.** Two paired hours against control, 133.5 and 134.8 body-hours
  (R596, R598): stars 8 against 3 (5 against 1, then 3 against 2; as counts p 0.11), 8 of 16 releases against 3 of 20 became
  stars (p 0.028), and every wander star came 25-349 s after its release (median 87) against 489-922 s. Its price: course
  entries 31.0 against 34.5 per body-hour, post tops 5.5 against 7.2, coins 34.9 against 39.1 per hour of life.
- **The network did not learn the walk from those hours** (R597): refit on their memories, value and world model make an
  imagined run from the post worth +0.32 to +0.37 over standing (+0.06 before), but the stick really used ranks 9th of 16
  whether a run went toward the star or away.
- **The offline gate for a learned 'go and take what pays' skill failed in its simple forms, and shows where the knowledge
  is** (R599):
  - the network is given less than its eyes hold: a yellow thing of 3-15 pixels (a far coin, the far star) is found 83
    percent of the time from the eyes' full patch and 43 percent from the 64 principal components the network gets;
  - a detector learned from the agent's own pickups (457-930 coins) reads that a pickup is coming and does not find the
    thing, on either input: it learns the places coins are in;
  - **the state holds which way the star is**: from (trunk state, held stick) a small net predicts where a 3-s run ends
    relative to the star on a process it never saw at 0.919 (0.84 without the stick; near the post 0.57 against 0.21);
  - **the state knows it has freed the Chomp**: by the post, AUC 1.000 at any time since the release;
  - in the agent's own terms the choice was not learnable with the 0.9 value (0.22 percent of 13,281 held runs carry any
    own-outcome signal: the value reads 0.01-0.03 at the post), **and is with a value tilted to its best lives** (R600: the
    0.99 expectile reads 0.3-1.4 by the post after a release against 0.1 before; the sticks a net ranks high from the agent's
    own held runs end 436-577 units nearer the star on processes it never saw, the ones it ranks low 14 and -35; 39 runs).
- **With the value learning at play, 11 of 20 released bodies in the two control arms came within 600 units of the star**
  (4 of 26 last night without it; different sessions, not a controlled comparison), and **the lost-restart ended 8 of those
  11**, two while the value read 11 and 25.

**Earlier on 11-14 afternoon (R592-R595, card G1-policy, scripts and outputs in `runs/lab/G1-policy/20261114`). No second
star; the star taken in R596 is the same one as always.**

- **After a release every sense the network acts on points back to the post or is flat** (26 recorded releases, 181,047
  body-ticks, R592). The teacher-taught progress sense reads 9.4-9.6 around the post and falls to 8.0 beside the star; the
  network's own value reads 0.155 at the post and -0.005 beside the star; its star forecast reads 0.001 everywhere. The value
  was the value of the habit (the star came 200-1,122 s after the release in the kept star lives), so it had no slope.
- **The play at the post is the practice routine's.** After a release the stick is still on 0.939 of ticks, A is down on 0.235
  and Z on 0.233; the progress read is above the practice routine's try line 0.606 of the time. Every learned proposer stands
  there: the policy 0.77-0.88, the goal head's own pads 0.88 (its reach from the post to frames near the star 0.0007), search
  0.85-0.91. The only play the agent ever had at the post is still-stick button tries, so nothing learned from that play can
  propose, value or imagine a walk there.
- **The memory's likeness value (R587) was not calibrated and is out of the code**: on a whole run's memory it marked 0.809 of
  all moments above 1 (median 14.2; a star pays 50). That is why the drive distilled from it took bodies off the route (R589).
- **The value head now learns the agent's own outcomes during play** (`--val-steps 2000`, in the memory's learning rounds beside
  `--wm-steps`): it is fitted to the discounted pay that really followed each remembered moment in its own life (stars 50, coins
  0.1, deaths -1) as a two-hot distribution tilted to the 0.9 expectile, on real and imagined states. No bootstrap, so it is
  bounded by the best return really seen (largest read 49.84-49.97 against 49.85 over 40 offline rounds and two live runs).
  On five star lives left out of its memory it reads 17.9 within 300 units of the star, 9.2 at 300-600, 1.8 at 600-1,000, 0.19
  at 1,000-1,500 and 0.01 beyond; in the castle 0.0000. Search already reads this head at the end of every imagined future.
- **In play it keeps the route and has changed no rate yet** (R594, 47.6 against 50.9 body-hours, same session): course entries
  34.85 against 34.76 per body-hour, post tops 6.87 against 6.23, coins 40.99 against 41.14 per hour of life, deaths 27.61
  against 27.50, releases 4 against 4, stars 0 against 0. No released body of either arm came within 1,480 units of the star,
  and the value is 0 beyond 1,500: it had nothing to act on. Seven of the eight released bodies were ended by the lost-restart
  after 91-355 s.
- **My first value learner failed in play** (R593): fitted by bootstrapping, it crept from a median of 0.03 to 45-48 in 16
  rounds and cost the route (course entries 18.8 against 36.4, coins 19.3 against 40.4). Five offline rounds had not shown it.
- **Search no longer leans to standing on the route** (R595: still share policy 0.10, search 0.10 on the castle grounds; 0.155
  and 0.157 on the course), but fitting the policy head to search's implied choices changed nothing on the route in a 25-round
  offline loop and cemented standing after a release (0.76 to 0.97). Written, simulated, stripped, never played.

From the morning (R586-R591, card F1-hands), still standing: the world model refit on the agent's own play quadruples releases
(R588, `net_refit.pt`); it learns during play (`--wm-steps 2000`, R590); without the lost-restart one released body took the
star after 767 s and lost bodies are no longer recycled (R591).

## Which link fails now

- **The pound on the post top is decided by when Z is pressed, and nothing learned times it** (R603-R606). A Z pressed
  in the air over the top lands 85 percent, on the ground 22. The state tells which it is (0.94) and the recorded play
  shows the contrast (61 against 12 percent), but practice fixes Z's timing up to 3 s ahead; two values of held choices
  fitted on today's recorded play miss it (0.51, 0.52), the head `q` that should rank moves is all zeros, and the world
  model that search would need imagines a few percent of what Z does.
- **Movement at the frontier, and no learned way to make it.** The practice routine explores with button schedules and a
  still stick; it stamped standing into the policy, the goal head and the world model's coverage. Given held runs by a
  random draw, released bodies take the star (R596), so the walk was the missing play; but nothing the network learned
  chooses that walk (R597), and a draw is not a skill (D074).
- **The value's reach.** It is right within about 1,000 units of the star and 0 beyond; it grows outward only when a life that
  takes the star gets there faster than the last ones.
- **The lost-restart** reads the teacher's sense and ends released bodies in 91-355 s.
- **The teacher's sense is still the only engine to the post** (R586: without it in search post tops fall 55 percent) and the
  only thing search prefers after a release, where it prefers standing (+0.03 of a +0.03 score gap, R587).
- **The policy still does not learn.** Search's first-pad choices are too noisy per decision to copy (R595); own-outcome credit
  through the linear layer is 25 times weaker than the habit (R587).

## How to run

- Tests: `~/venvs/gpu/bin/python -m pytest couch/tests scripts/tests -q` (240 pass; one adapter test, closing a game, failed once in a full run and passes alone). After any change to the loss, a
  three-minute learning smoke first; after any change to the loop, a three-minute smoke on the exact command.
- **Launch through `capped`** (the machine rule from 11-14: every heavy job shares one 96 GiB pool, `runs.slice`, so a
  run that outgrows it is killed alone and ssh stays up): `nohup capped --name <label> ~/venvs/gpu/bin/python
  scripts/one.py ... > <log> 2>&1 &`, as one plain command (after `cd x && ... &` the `$!` is a wrapper shell, not
  `capped`). The log's first line names the unit; its last lines give the result and the memory peak. Checked on 11-14
  with two frozen smokes of 8 bodies (`runs/lab/F1-hands/20261114/capped_smoke_a`, `_b`): 4.7 GB peak each.
- **Memory and disk first.** `free -g`, `systemctl --user show runs.slice -p MemoryCurrent` and `df -h /` before every
  launch; the run's own `--mem-floor` guard reads the whole box, not the pool. A frozen arm of 32 bodies takes 6 GB of
  memory and writes 4-7 GB; with the memory and learning at play (`--way 1 --wm-steps --val-steps`) a process peaked at
  9-15 GB of memory on 11-14 afternoon (set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). 1.9 TB free on 11-14 at
  19:15, after the cleanup.
- **Start fleets one after the other** (wait for "Loading weights"). The PID to wait on is the run's own:
  `systemctl --user show -p MainPID --value <unit>`. Stop a run with `touch <run>/STOP`. Killing `capped` or
  `systemctl --user stop <unit>` is the hard stop: every process gets the signal at once, the games die under the
  loop, and the run exits with an error after writing a `meta.json` of what it had (smoke_b: gone in 1 s; not tried
  on a learning run). So a `meta.json` alone does not show a full arm: check its `body_hours`. Never kill by pattern
  (on 11-14 a `pkill -f` matched its own shell).
- Lock-step, 32 bodies: a 4090 plays about 58 body-hours per hour, a process on half of the PRO 5000 about 33.
- **The frozen read of record from 11-14 on**: `scripts/one.py --run <dir> --ckpt runs/lab/F1-hands/20261114/net_refit.pt
  --frozen 1 --envs 32 --minutes 55 --archive 1 --dump -1 --plan-share 1.0 --judge-every 0 --kappa 0.25 --device cuda:0
  --gpus 0 --seed <s>`. Read with `runs/lab/F1-hands/20261114/wm/read_wm.py` (copy, set the arms) once every
  `meta.json` exists.
- The memory: add `--way 1 --way-from runs/lab/E1-memory/20261113/way.npz`; the world model learning from it during
  play: add `--wm-steps 2000`; the value learning from it: add `--val-steps 2000` (each round swaps what it fitted into
  search and saves it to `<run>/world_model.pt`; a round of both takes about a minute beside play). With learning at play a
  4090 plays 36-43 body-hours per hour with 32 bodies and half of the PRO 5000 12-14: two processes per arm give about 50
  body-hours and 4-6 releases in 55 minutes.
- To record the frame tokens (every third tick) add `--dump 3`: about 10 GB for a 4090 process of 55 minutes, 5 GB for a half
  of the PRO 5000. Full frames (`--archive-size 0`) cost 26 GB for 43 body-hours; the 11-08 recording
  `runs/lab/O60-trace/20261108-105013/merged` has them, with the agent's own pickups in
  `runs/lab/G1-policy/20261114/skill/pickups_O60-trace.json`.
- The wander try: add `--wander 1` (default 0); `--wander 2` takes its direction from a value of held sticks learned at
  play (R600, R602). Carry the memory of earlier wander runs with `--way-from a/way.npz,b/way.npz` (their star lives with a
  direct approach are what the fits learn the walk from). A lean run (`--archive 0 --dump 0`) writes 0.5 GB a process. With a learning round every 300 s (`--way-every 300`) a 4090 plays about
  49 body-hours per hour and half of the PRO 5000 about 23: 67 body-hours and 8-14 releases an arm in 55 minutes.
- Before a new learner runs at play: run its rounds offline for more rounds than the run will make, on a memory a run ended
  with (`runs/lab/G1-policy/20261114/stability.py`), and watch its largest read against the largest return really seen.
- A learning run: as on 11-11 (`--mem 1 --ev-pay 0 --judge-every 0 --hold 1`, replay from
  `runs/lab/C7-hold/20261111-181147/learn`).
- Surgery: `scripts/one_surgery.py <run> --device cuda:2 --out <file>.json`; tonight's targeted reads are in
  `runs/lab/F1-hands/20261114` (terms.py: search's score by term; still_parts.py: which part of the policy;
  dyn_refit*.py: the world model against "nothing changes"; heads_check.py: heads on imagined against real states).

## Next, in order

1. **Repeat R602 at a size that can decide it** (`--wander 2` against `--wander 1`, the memory carried from every wander
   run so far): two or three hours, about 20 releases an arm; needs the owner's yes (he said no new run for now; the disk is free). Record pads (`--dump -1`) so the
   tries after a release can be read directly. Odds that the learned choice keeps a lead in stars per body-hour: 55 percent.
   The same learner for every held choice was read offline (R603) and does not rank pound landings: do not build it
   before it passes that gate (`every/top_value.py`, `gate_read.py`; 0.65 on processes the fit never saw).
   Give `q` a use or take it out: its last layer is zero in `net_refit.pt`, so `pick_move`, `q_ready` and `--q-go`
   read nothing (the owner's call: it is trained in a learning run).
2. **The pound** (R603-R606). A learner of 'which pad' spread over all of memory does not find it; the world model has
   its direction over the top and not its size. In order, offline or riding on a run made for another reason:
   - The world model's fit trains only the state after ten chunks (`Way.dyn_fit`), and what a pad does shows in the
     first one or two. Refit it offline on a run's memory with every imagined chunk in the loss and re-read
     `every/aligned/wm_read.py`: the bar is 0.70 on in-air Z presses anywhere in the course (0.58-0.61 now) with the
     error at 3 s no worse. My odds: even. A change to the loss: a three-minute learning smoke before it plays.
   - Then the record's rule for a new read: through `plan` on recorded moments. With the 0.9997 value at the end of its
     futures and a decision at every chunk of a try, how often does search put Z in the air over the top and not on the
     ground (telemetry scores)? Only if that passes: practice re-plans each chunk of a try.
   - Record with every run the pads (`--dump -1`) and which try practice chose and where it began (the dump's `peak`
     column is zeros and could carry it).
   - A learner of a pad's worth has to be local: the ridge read confined to the post top gets 0.80 with the true label
     where the same label over all of memory gets 0.51-0.56. Whatever picks 'where' must be the agent's own (its
     frontier spots, its place read), never telemetry.
3. **Is the value what brings released bodies to the star?** 11 of 20 with it against 4 of 26 without, different sessions.
   Same session, `--wander 0`, value on against off, two hours for about 12 releases an arm: needs the owner's yes.
4. **The lost-restart** should read the agent's own value: it ended 8 of the 11 bodies that had reached the star's
   neighbourhood while the value there is 11-14. Offline first: how many of today's lost-restarts fell where the value was
   above 1, and how many ordinary lost bodies would be spared by the same read.
5. **What the eyes hold and the network does not get** (R599): which extra components of the full patch, chosen by what
   predicts the agent's own pay instead of by variance, recover the small things; they change the trunk's input, so this is
   a learning-run change, to be sized offline first.
6. **The policy**: revisit fitting it to search only with targets averaged over many searches of the same moment (R595).
7. From 11-13, unchanged: credit where the forecast jumps (R585); a slope for a new goal; `--kappa 0.25` as the default after
   a real-time read.

## The recipe as built (11-11, unchanged; details in R561-R581)

One network (`couch/agent/one.py`), one loop (`scripts/one.py`), read under a goal sentence: it predicts what its
presses do (two latent models); values in the game's own terms (`out`, `win`); search over 64 imagined 3-s futures
(a sharper pick, `--kappa 0.25`, is worth more of everything search values: R574, R576, R579); the policy learns a
choice only when the real outcome confirms it (`confirm`, through its linear layer); goals are sentences; the teacher
once per new thing on a hard token budget; what was learned before is held (`--hold`). Since 11-13: the memory; since
11-14: the world model refit on the agent's own play, and the world model and the value head learning from the memory during
play.

## What the record says (details in docs/FAILED.md; grep it before proposing anything)

- A drive the agent can satisfy cheaply is farmed: novelty, rarity, learning progress, a learned predictor of reward.
- One tick of one pad carries almost no information about any return; held decisions and chunks do.
- The teacher rated places, so the weights learned the commute it graded and nothing past it; rating lives is weaker.
- Views are not places, and the agent moves the camera.
- Hand-written behaviour buys a number and leaves nothing learned.
- Few positives are memorised by a deep head and carried by a linear read of the state.
- A hold on every row silences any signal that speaks on few rows; hold only what nothing is teaching.
- Runs do not repeat per seed here; batches of 8 have misled many times. Read an arm only after its `meta.json`.
- When a learned part cannot act on a correct signal, that is the finding. The next step changes that part by
  learning from the agent's own play; never a rule that decides a pad (11-13, D072).
- A forecast is conditional on the play that made its data: check what the agent does where the forecast is high
  before acting on it (11-13: 'sure of the star' meant standing and pounding).
- Run a new read through `plan` on recorded moments before any run: its spread against everything else search knows,
  and its rounding noise (11-13).
- The decisive moment of a success can be minutes before its reward; find it from the agent's own forecast, not from
  the clock.
- Measure the world model against "nothing changes" on the play it serves before trusting search (11-14: it captured a
  third of the change and was worse than no model after a release; refit, releases rose 4.4 times).
- A sense that is right on average is not a controller: the memory's value orders distance to the star at 0.85 and,
  acting, took bodies off the route (11-14).
- A term that dominates search must have been fitted where search will use it (11-14: a drive fitted on the course took
  every body off the route in the castle).
- A value that bootstraps on its own reads can creep for an hour before it shows; fit it to returns really seen, or run it
  offline for more rounds than the run will make (11-14: median 0.03 to 45 in 16 rounds, the route lost).
- What the agent has never done at a place, nothing learned from its play can propose, value or imagine there (11-14: the
  policy, the goal head, search and the world model all stand at the post, where its only play was still-stick tries).
- Read a value on ordinary play before using it: the share of ordinary moments it marks is the first number (11-14: the
  memory's likeness value marked 81 percent).
- 'Some patch on the screen before a reward' labels the scene, not the object (11-14: a detector learned from the agent's own
  pickups learned where coins are, on the tokens and on the eyes' full patches).
- Before learning which move to pick: measure what a perfect pick would buy, whether the true label can be read from
  what the chooser is given, and what the part to be replaced holds (11-14: more than half the post-top tries already
  held the right move, the true label read 0.60 from state and 3 s of pads, and the head `q` was all zeros).
- Telemetry is written after the tick's pad: `telem[t]` is the world the network sees at t+1. Place a moment by
  `telem[t-1]`, read its outcome from `telem[t]` on, and count one known fact before trusting a new extraction (11-14:
  placed by `telem[t]`, 'in the air at the press' counted the pound the press itself had started, and a rule was
  written from it and withdrawn; the count that exposed it: 2 percent of in-air Z presses starting a pound, 87 once
  aligned).
- A learner spread over all of memory can miss what a read confined to the place finds: fit the true label both ways
  before blaming the signal or the play (11-14: 0.80 on 1,480 chunks over the post top, 0.51-0.56 over 3.15 million).
- A value's change says nothing about an act whose reward lies beyond the value's horizon (11-14: at 33 s the value
  reads 0.1 on the post top and its change misses a pound; at 5.5 minutes it rises with each pound).
- The state can hold a thing no learner uses: probe it with the densest true label first (11-14: which way the star is,
  0.919 on a held-out process; that the Chomp is free, 1.000), then count how often the agent's own signal speaks about it
  (0.22 percent of held runs).
