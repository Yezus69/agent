# One on SM64

## The objective

**Big Bob-omb on the Summit, taken by the frozen network from power-on, in real time, with no LLM and no restore.** Then the next star for less.
The save holds Behind Chain Chomp's Gate, 1/120. 0 King stars so far. The history of this file up to 11-24 morning is at commit 3190b3cb (`docs/STATE.md`
there, 590 lines); the ledger (`lab/results.jsonl`) and `docs/FAILED.md` hold every result and failed idea.

**Latest (2026-11-27): One-v6 (`neon-v4`, `1e71dcbf`) — 0/24 frozen King stars, but historic H6 cross-game ViZDoom proof (5 `p<0.05` frozen gains with zero hyperparameter diffs & zero LLM) and strongest frozen SM64 checkpoint yet (`leg3b/learn/net.pt` + `v6-fix3` epistemic `need_sw`, `exam_leg3b_snrsw_s2511`).**
- **Architecture & 4 Breakthroughs (`R1027`, `3e420573..1e71dcbf`, `153/153` tests):** Scale-invariant `PrimalDual` V-MPO + `L2InitAdamW` (`theta_0` anchor) + `hind` grad-bomb fix (`3.73/42.9 -> 0.12-0.48`) + `v_hid` dormancy `55% -> 0%` + Embodied Respawn Continuity + 6-timescale decomposed critics (`obj/surv/pref`, `P5-P95`, lexicographic `V_obj`) + dynamic `(stick_n, n_buttons, n_sc)` + `symlog(sc)`; (1) `SpatialTokenizer M=16` (`0.95M` vs `5.56M`, `king_dist MAE 59.1u vs 125.5u`, `king_near_lr_sin_r2 0.7065`, `0.37ms`); (2) `QuasimetricModule` (`AUROC 0.988/0.984`, cliff asymmetry `t=+35.7`, goal lift `+0.264 nats / 73%`, `0.30ms` CG); (3) 5-head `PrefEnsemble` (`64 -> 207` Astra pairs at `5%` meter, overfit `14.9x -> 1.95x`, H7 disagreement `-33%`); (4) CUDA-graphed `GumbelPlanner` (`0.67-0.74ms` CG, 1.5-sigma dimensionless `need_sw` interrupt, `95-98%` OOD rejection) + `EpistemicExplorer` (total `N=24` bf16 RT net `<4.5ms`).
- **SM64 (`R1028`, `leg1`–`leg6` + 3 verified sealed 10 Hz RT exams on `seed=2511`, `8.0 bh` each, `0/24` King stars):** Four online RL leaks caught and fixed across legs (`leg1` moat rent -> `v6-fix`; `leg2` forced-burst V-MPO cloning -> `v6-fix2`; `leg4` `L2Init` zero-shrink + `castle` self-pref cliff -> `v6-fix3`; `leg5` `need_sw` `+1.8` `sw`-cloning leak -> `v6-fix4` `PLAN_SW=0.998`). Persistent frozen progression `prewarm_v4 -> leg3b` beat `prewarm_v4` across every climbing metric (`bob +5.7pp`, `moat -48%`, `past_wall +4.9pp`, `abv2k/bh +22%`) and live `leg3b` reached King Bob-omb boss fights (`nearest_king=118.2`, behind-King flanking, 65 `B` presses). **Strongest sealed frozen SM64 checkpoint: `runs/lab/One-v6/20261126/leg3b/learn/net.pt` (`1b45a1d76c8f`) + `1e71dcbf` (`exam_leg3b_snrsw_s2511`)** — controlled A/B on identical weights/seed beat pre-fix `exam_leg3b_s2511` across every climbing/reliability metric: `entered 23/24` (best), `BoB_share 0.884` (ATH vs `0.875` `One-v3`/`R1026`), `moat_share 0.051` (`-64%`), `gate_passes 118/435 (27.1%, +46%, beats R1026 25.3%)`, `slope_after_pass 95 (+53%)`, `abv2k 22 (2.75/bh, +120%)`, `bodies>3k 7/24` (ties `R1026`), `V_pocket 5.7%` (`-70%` vs `R1026`), `stuck 19.1% / spd3 42.6` (ATH), `frame_to_pad_ms 53.9/60.2/62.9ms`, `late 24/288k (0.0083%)`. `leg6` hit ATH internals (`critic_corr=+0.8573`, `act_acc=74.1%`, `h_erank=41.45`, `pi_dorm=1.17%`, `sw` fixed `0.458->0.443`, Astra spend down `2x` to `0.071 calls/learn-bh`), **but regressed sharply in sealed RT `exam_leg6_s2511`** (`entered 18/24`, `BoB 0.619`, `moat 0.279`, `gate 11.1%`) due to localized `cg_land`/`castle_in` button-chord explosion (`Z 13.9x, B 5.6x` vaulting Mario over the castle bridge parapet into the moat under `beta_btn=0.00037` + `82.6k` `ep_btn_bursts` `eff` history feedback).
- **ViZDoom H6 Cross-Game Proof (`R1029`, `e868a571`, `0` hyperparameter diffs vs SM64, `0` LLM):** Pixel-only `couch/adapter/doom_senses.py` (`99.5%` exact frag sensing `187/188`, `10 Hz RT p50=15.6ms, 0/4800 late`). Pooled 2-seed (`9101+9201`, `10.67 bh / 96 matches / N=32` bodies/arm) sealed frozen learning curve `init_v2 -> leg2 -> leg3` achieved **5 statistically significant (`p<0.05`) gains**: `hits/bh 56.34->63.93->71.81 (+27.5%, p=0.0011)`, `net frags/bh -3.94->-0.28->-0.37 (+3.56/bh, p=0.0125)`, `telem_pickups/bh 150.5->161.3->170.0 (+13.0%, p=0.0212)`, `dmg_dealt/bh 719.4->1161.5->1049.9 (+45.9%, p=0.0375)`, `suicides/bh 8.72->7.31->6.19 (-29.0%, p=0.0403)` (nulls: `pos_frags p=0.427, deaths p=0.216, dmg_taken p=0.445`).
- **Infra & Next:** `/` is at **`59G` free (`99%` used)** — never delete `runs/`; expand or archive storage before launching further 45m training legs. Exact next code fix before resuming from `leg3b/learn/net.pt` -> Star 1 -> Star 2: enforce per-state button-sparsity hinge (`beta_btn` floor / per-state `F.relu(p_b - 0.12)`) + zero/mask `eff` button-history feedback on `ep_btn_bursts` ticks so early zones (`cg_land`/`castle_in`) cannot compound into button-mashing chords.

**Latest (11-25 21:20): paying the warp at once raises crouching through the lower hollow ~3x on held-out moments; generalising from a few
successes is the open problem; the hourly gate is near a coin flip at tonight's margins; 0 King stars.** The v2 chain: hours 1-6 passed (standing on the mountain path above 2,000, telemetry for evaluation only: 0.13 a body-hour at the frozen start,
0.40, 1.20, 2.32, 3.39, 3.31, 4.61 - the climb learned in hours 1-4, level since); hours 7-8 failed; hour 9 (from hour 6's end, --press-cost 0.001) failed by
0.10 with the climb and warps level. Two learners met King Bob-omb (hour 4 ~14:40; hour 9, 946 ticks in his dialogue). EXAM (21:46, hour 10's end, frozen, untempered, 24 x 20 min from power-on): 0/24 King stars, 0 summit visits, nearest King 1,820 (the closest exam yet;
11-24 2,173), 18/24 in the course, gate passes 175/278, slope after a pass 124; exam_final.sh's pass test was buggy and fixed before it ran. **The peer's held-out bench**
(runs/lab/One-teach/20261125/bench: 16 rules x 600 updates from hour 6's end, read on hour 8's decisive moments): the warp's crouch needed (1) pay on time -
the warp paid as a 6-s drip, so the crouch looked no better than the ticks after it; --repay 2 pays a held jump at once - and (2) a push that can move an
act near its floor - the anchor's is ~60x weaker a tick than cross-entropy; --sil (branch sil 7baccad4). --repay 2 --reach 1 alone (j1): held-out warp point
0.26% -> 0.60%, lower hollow 0.41% -> 1.32%, at drift 0.016 (= hour 6's rule) - room-level, where the state's knowledge stops; adding --sil memorises the trained
windows (in-pool 0.58% -> 21%) and moves nothing held out. The gate's learning-minus-control sd is ~0.34 places: a rule equal to its control fails ~38%. **Next:** one 1,800-update j1 on the bench; a live attended A/B of j1 vs hour 6's end (report: warps per
crossing of the point; promote on own senses: share holding >= 20 for 30 ticks); a position probe of the brain's state; the King fight (no grabs yet). Write-up:
`runs/lab/One-v2/20261125/REPORT.md`. Log: `runs/lab/One-v2/20261125/RULE.txt`.

## The v2 plan (11-25 10:30; the owner: 12 hours, full authority, "reduce complexity, unify and upgrade", Star 1, play no human could tell from a person's)

**Why One does not get further (measured 11-25, card `runs/lab/One-practice/20261125/RULE.txt`).**
1. *Learning loses what the network could do.* In leg 19 (from leg 10's end) the learning fleet was below its own frozen start at every step from about minute
   5: north field -> mountain's foot 0.29 vs 0.45, foot -> lower spiral 0.22 vs 0.35, lower spiral -> standing on the path above 2,000 0.25 vs 0.50 (the
   frozen policy's rates replicate across sessions); standing above 2,000: 6 in 157 body-hours vs 12 in 52. The policy moved ~0.5 nats a decision everywhere
   within 30 minutes; the credit head's lean explains 13% of the stick change and the entropy bonus 5%; swapping parts between the start and end networks
   shows the brain carried it. Every leg began with an empty replay (its first ten minutes train on the castle walk alone), the pays changed under the learner
   (the depth scale and the curiosity mask flip as game sessions age; teacher rounds), and nothing held the network to what it did where it no longer played.
2. *Even the frozen network is weak up the mountain* (0.45 x 0.35 x 0.50 from the north field to standing above 2,000) and nothing pays above the high turn:
   places 17 and 19-25 have 0-2 placed frames, and Astra's weekly meter sits at the client's 96% cap until 11-26 07:17.
3. *The play is not a person's:* START on 13-18% of redraws on the mountain, C-down on 50-60%, R on 20-37%, a new stick draw on 50-70% of ticks.
4. *Too many fragile parts:* depth (scene counts since power-on, which forces a power-cycle every 25 minutes), bursts, a look-ahead head that is off, imagination's
   lean (0.03-0.07 logits, no measured effect), one-hour legs that each start cold.

**v2, landed in stages in one chained run (each hour starts from the last hour's end, replays its play, and is measured against its own frozen start):**
- **Stage 1, keep what is learned (built, d0129d43; leg 20 tests it):** every batch replays earlier play (a third), where the policy is held to the hour's start
  network's odds with no lean; the critic and world model learn from it. The chain makes the reference advance an hour at a time. Replay the frozen control's
  tape too (the start network's own play: three times leg 19's mountain time).
- **Stage 2, fewer and steadier pays:** remove the depth pay and its module; curiosity is paid in a band at the body's frontier on the goal's ladder (place >= its
  furthest - 3); no scheduled power-cycles (only stuck recovery): a body walks from power-on once an hour instead of 2.4 times. Pays left: the star, the
  ladder's two-signed steps, curiosity.
- **Stage 3, practise the frontier and play steadily:** windows drawn by the rarity of their ladder place (the mountain gets many times its share); exploration
  as a population of temperatures (some bodies near the policy's mode, some broad) instead of bursts, after a within-actor A/B on the frozen control.
- **Stage 4, a teacher for the top:** Claude Haiku (allowed) graded offline against Astra's mountain placements; if it agrees within one place on most of them,
  it places the frontier moments above the high turn until Astra's meter resets.
- **Scoreboard every hour:** the funnel (north field -> foot -> lower spiral -> above 2,000 -> high turn -> summit), path climbs a body-hour, learning vs its
  frozen start; pause share and START odds; kl_ref. Every claim stays the frozen real-time exam.

**What 11-25 10:15-11:00 found, and what was built (commits d0129d43..aa4499bd, branch practice):**
- *Nothing paid climbing.* On mountain frames the one-place-at-a-time tracker's steps had no relation to height (corr 0.00 with height gained over 3 s; at the
  foot 13 steps on and 12 back a body-minute between look-alike places; hysteresis removed the flicker but not the noise), while the place reader's eased
  soft reading followed height (+0.34; +0.44 on big changes). **Progress** (`Progress` in one.py) now pays the change of that soft reading, eased and
  rate-limited, over readable places only; the tracker and its rules are gone.
- *The policy step compounded.* The anchor's target was the odds just played, re-leaned each update, so each step stacked on the last. **The target is now a
  reference network's odds leaned by the credit head within a KL budget** (`--step 0.1`, `--ref`; since 11-26 the one rule: `--lean-cap 3 --fill 0` - the lean scaled down to the budget only, in proportion to the worth -
  with `--reach 2 --repay 2` - credit uncut inside the trust region, the pay read at learn time and a sustained step paid at once - and no curiosity pay), on every window.
- *Retention:* `--replay` (a third of each batch from the last hour's tapes, its control's included), `--rare 0.5` (windows drawn by the rarity of their
  ladder place). In leg 20 (replay only) the policy's distance from its start on replayed play held at ~0.07 nats a decision for 26 minutes.
- *Removed:* the depth pay, its scene counts and power-cycles, the look-ahead head (~600 lines). Curiosity is paid in a band of 3 places at each body's
  frontier. Optional, off: `--effort` and `--still-cost` (a person's effort and time on a paused screen).
- *Measured on a frozen pair* (leg 10's end vs leg 19's end, two seeds): learning had doubled how often bodies reach the north field but weakened foot ->
  spiral (0.34 -> 0.21); path climbs frozen alike (7 vs 6 in 54 body-hours).
- *The run:* `runs/lab/One-v2/20261125/chain2.sh` - hour after hour from the last hour's end; the frozen control plays the reference; at each hour's end a
  gate on the agent's own senses (`tools/gate.py`: the furthest place each body reached, learning vs control) makes the hour's end the next reference or keeps
  the old one; the telemetry funnel (`tools/routes3.py`, `tools/funnel.py`) is logged as evaluation only. Log: `runs/lab/One-v2/20261125/RULE.txt`.

**11:00-12:05:** the investigation's synthesis found two more defects, fixed before the chain ran: progress averaged "off the way" (0, 1,251 of the store's 2,988
frames) into the expected place (a real plank crossing paid +0.20 net, 40% of crossings negative): it now reads places on the way only and holds where 0 is
the main reading; and 152 of 188 rehearsal clips, played by networks 5-7 nats away, drew half of the anchor's pull: windows further than 1 nat (`--far-kl`)
from the reference are neither leaned nor credited. Imagination and bursts were removed (no measured effect; `couch/agent/one.py` 1,443 -> 992 lines today).
Leg 20 (replay only) closed most of the funnel gap (steps 0.86-0.89x the control, leg 19 0.50-0.64x). **Hour 1 of the chain** (from leg 20's end, 11:42; its
first launch at 11:31 failed on my missing `env` prefix): at minute 20 the learning fleet stood on the mountain path above 2,000 14 times (0.26 a body-hour)
against its frozen start's 4 (0.23): level or ahead, the first time today; with no power-cycles bodies reach the north field twice as often. Not a person's
play yet: learning bodies press START 87 times a body-minute (frozen start 50); curiosity pays paused play nearly as much as running. Hour 2 (`chain3.sh`,
from ~12:42) adds `--press-cost 0.004`, `--effort 0.0005`, `--still-cost 0.007`, a button floor of 0.002, the teacher harness of the owner's other session
(films, debrief, check), and reads per-hour overrides from `runs/lab/One-v2/20261125/next.env`. Claude Haiku placed 50% of Astra's mountain frames within one
place: not used as a teacher. Above the high turn (place 18, ~2,670) nothing is labelled yet: only curiosity pays there until the teacher places frames.

## Where it stands (11-24, card One-unify, `runs/lab/One-unify/20261124/RULE.txt`)

**0 King stars. Nobody has stood on the summit.** The leg numbers below are lock-step training reads (192 learning bodies, 64 frozen control bodies
playing the leg's start network, the same session), counted by telemetry after the fact, in game body-hours; the claim is the frozen real-time exam.

| leg (minutes) | what changed | real plank crossings (directional), learning / frozen control, a body-hour | climbs above height 2,000 (learning), best height |
|---|---|---|---|
| 1 (60) | the 11-23 recipe (depth + wonder) from L3's w1 | 0.026 (4) / 0.041 (2) | (not counted); 1,820 from the King |
| 2 (60) | the unified code: place pay 0.5 | 0.064 (10) / 0.020 (1) | 6; 2,712 |
| 3 (60) | 41-cell stick, self-imitation (unconfirmed) | 0.070 (11) / 0.075 (4) | 52, all by the bars' wall glitch; 2,947 |
| 4 (90) | teacher-confirmed self-imitation | 0.179 (42) / 0.113 (9) | 75 (69 bars, 1 plank); 3,075 |
| 5 (90) | the teacher beside the run (`TEACH=1`) | 0.179 (42) / 0.177 (14) | 128 by 82 bodies (103 bars); 3,132 |
| 6 (90) | continuation | 0.857 (200, by 128 of 192 bodies) / 0.339 (27) | 59 (40 bars, 9 plank); 3,000 |
| 7 (85) | continuation | 1.247 (275, by 147 of 192) / 1.419 (107, by 55 of 64) | 76 (51 bars, 8 plank); 2,917 |
| 8 (61) | the star-select screen as a choice stage | 1.469 (230, by 135 of 192) / 1.199 (64) | 46; 2,631 (control 2,867) |

**The claim (R1014): the frozen network of leg 7, in real time from power-on with no LLM (24 bodies x 20 minutes, seed 241124), beside last night's exam of
w1 (same seed):** 0 of 24 King stars (w1 0), no summit, no grab. It crosses the plank, which w1 never did (59 visits, 6 real crossings by 6 bodies, against
8 and 0), gets nearer the King (2,173 units against 4,008) and higher (top 2,508 against 1,800); 1 body above 2,000 (bar: 3, failed); parked share 0.15 and
0.21 by session (w1 0.15, 0.18); deaths 5.0 and 4.0 a body-hour against 1.8 and 2.5; frame-to-pad p95 57 ms, no late decision. Teacher tokens all session:
2.11M Astra (gpt-6.2-astra; weekly meter 93% -> 95%); Haiku about 2.6M in tests only.

- **The plank was the gate and it opened.** In the morning about one attempt in twenty reached its far end (R1007; "crossings" counted before 11-24 were
  upper bounds): bodies ran on at full speed holding one stick cell 17 to 35 degrees off the plank's axis. By leg 7 one visit in six crosses, and 148 of 192
  learning bodies crossed at least once. The frozen controls (each the end of the leg before) cross at 0.041 (w1: 2 crossings in 49 body-hours), 0.020,
  0.075, 0.113, 0.177, 0.339 and 1.419 a body-hour (leg 6's end: 107 in 75), in lock-step; frozen and in real time the end network crossed 6 times in 8
  body-hours where w1 crossed 0. The rise came over legs 4-6 (rehearsal of confirmed clips, the teacher beside the run, more training: not separated);
  within leg 7 learning no longer beat its frozen start. Crossings are counted with direction (near half of the plank, then its far end).
- **The mountain is climbed mostly by the bars' wall glitch** (51 of 76 climbs above 2,000 in leg 7; 8 by the plank, from none in the morning). On the path
  bodies dodge or meet the rolling balls, reach the hollow in the mountainside (the warp to the summit) at about 2,600, walk past it, and go over the edge
  between 2,800 and 3,132. Nobody has stood on the summit.
- **Bodies that cross the plank hover at its far end and fall back** within half a minute; two of 22 went on toward the fence opening.
- The ladder pays the castle chain and the plank where they are, a real crossing only sometimes (the reader reads the far bank's first seconds "off the
  way"), and since leg 5 the first mountain places (leg 7: 1,231 steps on to the mountain's foot, 1,012 on to the lower spiral).
- **The act was never wrong (corrected 11-24 night, R1020).** SM64 loads the selected act only if it is not above the first star not yet held
  (`extern/sm64-port/src/menu/star_select.c:432-435`); with only star 6 in the save, star 1 and star 6 both load act 1 with King Bob-omb on the summit.
  The "act 6" read earlier (R1015, R1016) was the selected star's name on the screen. Every course entry of every leg played act 1. Leg 8 learned to
  keep the cursor on star 1 (frozen, same seed: 0.41 -> 1.00 of entries, R1019): a real change of behaviour that changes nothing in the game for this star.
- **Leg 8's end climbs about twice as often as leg 7's, frozen from power-on with the same seed** (lock-step, 64 bodies x 19 minutes, ~34 body-hours
  each; R1021, climbs.py): leg 7's end 15 and 13 climbs above 2,000 by 9 bodies in two runs (tops 2,887 and 2,734), leg 8's end 30 by 16 bodies (top
  3,150; 4 by the plank against 1 and 1). No summit (the King stands near 4,240). The real-time exam of leg 8's end is owed. During leg 8 itself the
  learning bodies climbed less than their frozen control (0.29 against 0.54 a body-hour), the reverse of leg 7: not explained.

## Practice in imagination (11-25, cards One-dream and One-practice)

**Why the first build could not work (R1022-R1024).** On 92,068 decisions of a frozen run, the world model's imagined alternatives did not predict which
decision really did better: the roll, taught only along the policy's own pads, barely responds to a changed pad, because the fleet's play has almost no variety
(about half of all ticks redraw, nine draws in ten land on one stick cell) and the brain's state already predicts the pads. No planner can improve a policy on a
model that cannot tell actions apart.

**The build (card `runs/lab/One-practice/20261125`):**
- *Varied play* (`--explore`, learning actors only): temporally extended epsilon-greedy (Dabney et al. 2021). A body sometimes holds a uniformly drawn stick
  cell, with the buttons its policy drew, for 1 to 32 ticks (zeta(2)). The tape marks the first tick as a forced draw (its true odds, for the off-policy
  correction) and the rest as forced holds; the anchor and the credit score read the policy's own odds there. It feeds the world model what a pad does and
  makes a body at the frontier try what its policy never would. `--explore-half 1`: even bodies only.
- *A world model that must use the pads*: the action contrast in the learner (`--act`), and per-tick pay and survival heads (`im.rew`, `im.cont`) taught
  along the real pads and into the roll.
- *Dreamer's actor in the roll* (`--dream`): from real decisions the learner imagines 8 futures of 16 ticks each, the policy acting through the bridge plus
  imagination's correction `im.delta`, priced by the roll's heads and the wonder-free critic. Delta learns by REINFORCE against the other futures of the same
  moment (a roll blind to the pads gives every future the same return and delta nothing) and a KL to the policy; it leans the real policy's anchor (capped at
  2 logits). Nothing gates it: it stays near zero until the model tells actions apart, and real play corrects what it gets wrong.
- Dry run on leg 8's tapes (no bursts in them): the learner starts from leg 8 with its optimizer (4 groups carried, stamp cdfd3de77c70), 5.4 updates/s;
  futures from one moment differ by 1-2% of how moments differ, so delta stays at ~0.001 logits; the action contrast picks the real pads 72% of the time after
  two minutes (chance 12.5%).
- **Leg 9 (32 minutes, stopped by hand; `runs/lab/One-practice/20261125/leg9`).** A five-reviewer adversarial review, still running at launch, found
  imagination inert by construction: raw-unit advantages held by a full KL (at most ~0.1 logit against the credit head's ~1.2), and delta trained on the roll's
  latent but read on another space. Fixed for leg 10 (below). Still measured: the action contrast picked the real pads 87%; futures from one moment came to
  differ 5% of moments' spread (2.5% at minute 4); delta's credit agreed with what really happened at corr 0.031-0.034, as the real credit head does (0.033),
  while leaning ~0.002 logits. **Learning bodies climbed above 2,000 2.8 times as often as the frozen control beside them** (51 climbs by 38 bodies in 81
  body-hours, top 3,069, 11 by the plank, against 6 in 26.6, top 2,680, none by the plank; lock-step, by telemetry after the fact); bursting and non-bursting
  bodies climbed alike (0.64 and 0.62 a body-hour), so varied play costs no progress. No summit. Training the roll with imagination's heads made the frame
  forecast 15% worse and reshuffled where wonder fires; leg 10 lets only the action contrast teach the roll (`--model-roll 0`).
- **Fixes for leg 10 (commits 87075c20..7eb8c2c8):** delta reads the brain's state everywhere; imagination stays near the policy and is converted to the
  credit head's units where it leans real play (tilt x delta / sigma) times its trust (delta's running agreement with real outcomes over the credit head's),
  capped at 2 logits; bursts no longer force the switch logits (holds are priced at the policy's own hold odds); the ladder steps over a place the reader cannot
  read yet (the hollow had 2 placed files; the teacher's round in leg 9 brought it to 4); the wonder pay is withheld where the picture does not move (paused
  frames change 0.9 token units a tick against 12.7 running; leg 8 paused 24% of its course ticks).

## Legs 10-13 and what stops the climb (11-25, card One-practice)

- **Leg 10** (12 min): imagination leaned for the first time (0.03-0.04 logits at trust 0.40-0.45); the wonder gate cut the course's paused ticks from 21% to 16%;
  but with only the action contrast teaching the shared roll the frame forecast got worse every minute. **Leg 11** (60 min): with imagination's heads teaching
  the shared roll again the forecast recovered, and learning bodies climbed above 2,000 less than the frozen control beside them (0.26 against 0.42 a body-hour),
  as in leg 8. Imagination now has a roll of its own (copied from the world model's at load); the world model's roll is taught only by the forecast again.
- **What stops the climb** (a five-agent investigation of legs 7-10, 655 body-hours, telemetry grading only; scratchpad `summit/final/`): nobody has stood above
  2,930 or entered the hollow. 69 of 93 climbs above 2,400 ended with the body walking, sliding or jumping off the path's outer edge unhit - the policy runs
  screen-forward and overshoots the left turns, the end of the south stretch and the gaps. The binding constraint is the ladder up there: place 12 ("lower
  spiral") covers the whole spiral from the ramp to the hollow and place 14 everything from the hollow to the summit; 18 of 2,033 placed frames were shot above
  2,400; so nothing pays going on and a fall costs about the same anywhere (the same habit was trained out on the plank once the ladder paid crossing it). The
  two-signed ladder also re-paid the castle chain after every death or exit. The pause screen takes ~43% of mountain game time. The hollow's warp fires only
  when Mario stands still or crouches, which the policy never does (centre stick odds 0.002-0.006).
- **Fixes:** the ladder pays only new ground since power-on; the teacher is shown what lies past the furthest place the reader knows; **the teacher refines the
  place where the fleet stalls** (`coach refine --top K`; `loop --refine R`) into stretches of about ten seconds of running, the store's frames there go back
  to it and a learner keeps its place reading; pause screens are placed where the player stands; bursts release every button; game sessions of 25 minutes
  (`RESTART=25`); `--death-cost 0.5`. Leg 13 (06:18-07:19) runs with all of it; the refine of places 12-17 ran during it.

## What One is now (since 11-24)

One network (`couch/agent/one.py`), resumed and never re-initialised; actors play, a learner trains every part from their tapes and publishes the
network every 30 s (`scripts/one.py`, `scripts/train.sh`). Frozen DINOv3 eyes turn each frame into tokens; the network's own eyes, a brain over 256
ticks, a memory, the policy (a stick of 41 cells: centre, 8 walking and 32 running directions 11 to 13 degrees apart; nine buttons; hold or
redraw), the critic, the credit head and the world model sit on top. Every tick teaches three things:

- **What to represent:** the world model forecasts the frame tokens 1 to 16 ticks on under the pads played, what the pads lead to (hurt, counter
  rises, death), the pay, and hindsight names the pad that led to a frame. Six small heads on the rolled latent forecast how the state will change
  1.6 s on; their disagreement is what the model does not know.
- **What is good: four general pays, each a read of the agent's own experience.**
  - *objective*: a rise of the objective counter read from the screen (`--objective-pay`, 50);
  - *depth*: getting nearer the deepest scene reached since power-on, by scene changes (`--depth-pay`; silent inside a scene);
  - *place*: a step along the goal's ladder (`--place-pay`). The teacher writes the ladder from what it knows of the game (17 stages from the castle
    lawn to the summit star, `runs/core/one/places/goal.json`); the network reads from each frame where on it the body is (`net.where`, fitted in
    the learner on the frames the teacher has placed); the actor tracks each body one stage at a time (`Ladder`): a step on to the next stage needs
    the present one read within the last 5 s of play, so a place that only looks like the next one is never paid; a step back costs what the step
    on paid. **Choices are stages** (since 11-24 evening): the teacher also names the screens on the way where the game asks for a choice (here the
    star-select screen, after the painting room); a frame of such a screen is at the stage only while an option that leads to the goal, given what
    the player holds, is highlighted, otherwise at the place before, so a choice that leads there is paid two steps and one that does not nothing
    (measured on SM64's star select only; for star 1 under this save every option leads there, see below). **Goals advance** (`coach.py progress`, built, run only in mocked unit tests so far): when the
    star counter rises the teacher names the star taken and the next goal and writes its ladder; the learner clears its place reading and every
    actor starts its ladder over;
  - *wonder* (gone 11-26): the model's disagreement, paid each tick near the furthest place reached - a rent for camping at the frontier; `--wonder-pay` accepts only 0.
- **What to do:** the critic learns the pays; the credit head says which drawn pads did better than the odds they were played with and leans the
  anchor that moves the policy. `--front F` keeps the 2 minutes before every step on to a place the fleet has rarely stepped on and rehearses them
  (an eighth of a batch), as the lineage's star clips are rehearsed (`runs/core/one/kept`): a first success changes the next try.

The teacher (`scripts/coach.py`, gpt-6.2-astra, training only): `snap` picks moments of a run's play without telemetry (with `--screen N --closes 20`,
screens shown between two fades: menus and choice screens), `ask` has the teacher place them on its ladder (twelve 6-second stretches a call, about
1.1k tokens each), `fit` fits the reader, `stages` has it name the choice screens on the way and renumbers the store, `shift` carries a network's
reader over to the new numbers, `progress` moves the goal on when a star is taken. Its cost falls as the reader agrees: it is asked
about new ground only. The trained agent plays with no LLM: the ladder lives in the network's reader and the actor's tracker.

What is known about the teacher (R1003, R1004): it places the plank, the Chomp's bend and the trench right; it calls the field the pit's lift leads to
"the far bank" (only the ladder's order keeps that from being paid); Claude Haiku misplaces the trench and the far bank and is not a teacher.

## Next

- **The star-select stage matters from the second star on.** For star 1 every option loads act 1 (above). Going for star 2 with stars 1 and 6 held,
  picking star 1 replays act 1. The store's star-select frames came from screens between two fades (`snap --screen 12 --closes 20`); 37 frames with
  star 6 highlighted sit at 4 under the old rule; the teacher should relabel them under the new one (it reads "leads to the goal, given what the
  player holds"). Grade act choice with `runs/lab/One-unify/20261124/acts.py LEG` (the name under the stars is the selection, not the act loaded).
- **Practice in imagination: the next build for winning hard games.** The critic and the policy learn only from what was really pressed. A boss in
  a game like Bloodborne is met a few times an hour; a player who wins rehearses it in their head between tries. The world model already rolls a
  latent 16 ticks on under chosen pads and forecasts pay, hurt and death (`forecast`, the `gain` head, `plan()`). Give that latent a small policy
  and critic of its own, trained on imagined rollouts started from real states (pads from the dream policy, pays and deaths from the roll's heads,
  lambda-returns over 16-32 imagined ticks), anchor the dream policy to the real one, and let the real policy lean on the dream critic's advantage
  the way `--plan` leans on the gain head now. Measure it the only way that counts: the frozen exam at equal real experience.
- **Make the world model know what actions cause, then let imagination earn its trust.** Train with the action contrast live
  (`act_loss`, and bridge and pay losses into the roll) on play with short bursts of exploratory actions (on-policy pads alone confound action and state), read
  the choice test again (`dream_fit.py`), and run the twin (`runs/lab/One-dream/20261125/twin.sh`) only when it passes; or pre-register a head-only trust test.
- **Goals advance** has never fired (no star yet) and has run only in mocked unit tests. When the first King star is taken the coach loop will name the next
  goal; watch its first round. Then re-stage the current goal under the new choice rule (`coach stages` again; the live stage 5 still carries the old text).
- **Keep it running.** The recipe of leg 8 (`TEACH=1`, place 0.5, `--front 20`, `TEACH_ARGS` below) resumes from
  `runs/lab/One-unify/20261124/leg8/learn/net.pt` (on the current 17-stage ladder, stamped); the teacher's cost is about 80-100k Astra tokens a 30-minute
  round (the weekly meter stood at 95% at the end of 11-24, its cap 96%; it resets Thursday 2026-11-26).
- **From the far bank to the mountain by the game's way.** The plank is crossed now; bodies then hover at its far end, fall back, or wander the upper
  field. The fence opening and the mountain's foot (10 to 11 on the new ladder) are the next steps to learn by the plank route.
- **The hollow.** Bodies on the mountain path pass the hollow in the mountainside (the warp to the summit, stage 13) without entering it; the store holds almost no
  label of the hollow or the upper spiral (13, 14) yet. Mountain frames are rare in play; the loop finds them as bodies spend longer up there.
- **The fight** has never been reached. The ladder holds its stages (15 to 17) and the star pays 50.
- **Architecture still missing next to Dreamer and MuZero:** the critic and the policy learn only from what was really pressed, never from imagined
  rollouts of the latent roll; and the place reader reads one frame (look-alikes are kept apart only by the ladder's order; a reader on the network's
  state, which holds the last 25 s, is the next step if the order is not enough).

## The teacher's harness (11-25, branch `teach`, commits 9b55921b and 27040700; after Apple's "On Agentic Manipulation Policies", arXiv 2611.09892)

What changed and what was measured the same day (teacher: 450k Astra tokens, the weekly meter still at 96%, no credit used):
- **The ladder is never rewritten under a running learner.** `loop` no longer refines; it makes no call while the meter is at its cap and then snaps only the
  top of the fleet's play. `coach.py check --ckpt NET` says before a launch whether a learner would keep the checkpoint's place reading or clear it (exit 1).
- **At the frontier the teacher watches lives, not moments** (`coach.py films --run LEG`). Asked about 12 single 6 s moments at the top it was sure of 6, none
  on the mountain (half the frames are pause overviews; the fine places differ only by their order). Shown 28 lives of legs 19-20 as films in time order it
  was sure of 222 of 271 rows (220 filed; two ended on a dark tick); by telemetry after the fact their median heights rise with the place named (10: 1,022; 11: 1,012; 12: 1,085; 13: 1,285;
  14: 1,810; 15: 2,005). Lives are picked from the tape's own fields by a climb in the ladder's order (the lives that held the top longest were a body in
  the moat and one paused on the lawn). An answer the teacher is not sure of is never filed.
- **The reader's record against the teacher** (`agree.json`, scored on frames before they teach it): where the reader reads a place 10-15 it agrees within
  one place on 98 of 106 film rows; where its main reading (argmax, the end networks of legs 19 and 20) is "off the way" the teacher puts the frame on
  the way 51 times of 96 (39 of them at places 10-11, the upper field and the mountain's foot). Progress holds its potential where "off the way" is the
  main reading; how much pay that withheld was not measured. `snap` now asks in proportion to how often the reader has been wrong where a moment reads
  (46 moments a round instead of 60 on leg 19's play).
- **The debrief** (`coach.py debrief --run LEG`, between legs; the blind `refine` is gone): the teacher reviews the run's films together, writes notes with
  counts that stand before every later question, and rewrites the list where the lives stall, from what it saw. First debrief (leg 20, 12 lives, 25k
  tokens): 5 of 12 turn back on the lower mountain road rather than fall, 3 leave the dirt over the outer edge at the unrailed bend, 2 are stopped by a
  ball on the shelf, 4 take damage in the ball trough by the fence, 1 exits to the lobby; the stall is place 14; the looks of 14-16 were rewritten from
  the films. The same places in better words hold at once; new places are staged (`staged.json`) and `coach.py land` applies them between legs, by hand,
  after which every network that plays on is shifted (`coach.py shift`); `land` asks nothing (a split place's frames wait in pending for the next films).
  `confirm` rehearses a frontier clip on the teacher's place as before and files the place only when the teacher is sure of it.
- **The first chain hour (One-v2 leg1, 12:45; 240k tokens for films, a debrief and a play check).** 100 of 112 film rows sure; median height by the place
  named (telemetry afterwards) 13: 1,197; 14: 1,650; 15: 1,929; 16: 2,443; 17: 2,683; 18: 2,722; the hour's own reader agreed within one place on 75 of
  100. One body (A2, body 2) stood inside the lower hollow for some seconds and did not warp: it kept turning and pausing; another (A2, body 45) reached the
  cannon-side gap above the hollow (height about 2,840) and missed the plank. About four frames in ten up there are a pause's far overview (a pause toggled
  every second is not a still picture, so the film filter does not drop it), and a filed row's label sits on its last frame: the teacher is now asked, per
  row, whether that frame shows play, and only such rows are filed (71 of the 100; place 17 went from 2 files to 4). The debrief (the teacher opened nine
  sheets itself) puts the stall at 16 and rewrote 16-19 as five places (the cannon lawn and its plank among them): a real split to 27 places, staged in
  `staged.json` and not landed. `land` now only renumbers: a split place's frames stay at the first of its finer places.
- The teacher opens a sheet of its folder by name; its shell does not start on this box. Not yet run: `films` on a chain hour (a tape written under Progress),
  and `land` on a real split. 409 single moments still wait in pending from the capped hours; asked, they would cost about 500k tokens and the mountain ones
  mostly come back unsure; at the cap the loop now stops snapping once a round's worth waits.
- **The first body under the King, and what it was paid (11-25 13:00-13:20; card `runs/lab/One-teach/20261125`).** In hour 2 of the chain a frozen control body
  (leg2 C0, body 38) warped from the lower hollow to the alcove under the summit and stood there about 40 s, King Bob-omb on the grass right above it
  (`under-the-king.jpg`), pausing every other tick, and never walked out. By its own tape: the crouch that fired the warp was a draw at the button floor
  (the policy's Z odds 0.0020; a centred stick 0.0002-0.0003; in the hollow the policy's own odds of both are zero, raw 3.5e-5 and 9.5e-6); in two hours the
  four actors spent 410 ticks on the warp point and warped once. Nothing above place 18 was placed, so its reading slid 14 -> 10 as it stood at the day's
  highest point (3,835-4,030) and Progress paid it -4.9 places. The film picker looked at learning actors only and controls kept 96 px frames. Its ring
  was copied whole before it wrapped; the picker's own rule (tape fields only) ranks that life 7th of 48; the teacher, asked in one call where each of the
  control's 18 films ends, put only that life past 18 ("upper hollow directly beneath the summit king"), then placed it in full: 14 of 15 rows sure, rows at
  15, 16, 17, 20 standing at 2,038-2,204, 2,468-2,762, 2,683-2,803 and 3,835-3,946 by telemetry afterwards. Four rows were filed at place 20 (small frames
  teach only places the reader cannot read yet); the learner read place 20 from 13:20. 45k tokens. `films` now does all of this itself (every actor with a
  tape, a second film while a life stays at the frontier, `--past 1`), and from hour 3 controls keep 320 px frames.
- **Why the play stops the clock at height (11-25, measured on hour 2's tapes).** START is down on 0.15-0.34 of ticks at places 12-16 against 0.02-0.09 at
  6-11 (learners, with the press cost; the control 0.25-0.36 against 0.05-0.20), newly pressed 0.20 a tick: a toggle every other tick, the picture jumping
  between play and the pause's far overview. The frozen-picture test (`STILL_PICTURE`, the still cost, curiosity's motion gate) fires on 0.005-0.012 of
  those ticks, and no comparison with the last 2, 4 or 8 frames tells a toggled pause from slow play (overview frames 2.1-5.5, play frames 4.1-13.1). The
  pay explains the habit: the change of a potential with no discount on the next reading is a correct shaping plus a rent of (1 - gamma) x price x place
  for every tick at that place (0.0375 a tick at place 15; the press cost charges 0.0008), and where falls are charged and nothing higher is read, the
  continuation is negative and a stopped clock is the best move. Hour 4 tries paying the life's record instead (nothing charged).
- **The first learner in front of the King (11-25 14:38, hour 4, A2 body 36; `runs/lab/One-teach/20261125/learner-meets-the-king.jpg`).** It warped (a draw of Z
  at the floor, as all four warps of the day were), left the ledge after 30 s, ran up the last rise, crossed the summit grass and got the King's challenge
  ("Can you pick me up from the back and hurl me to this royal turf?"), then went over the rim before any grab. The control did nearly the same that hour
  (walked the last rise, turned back). As taped it was paid -7 places: the summit was unplaced. Ten minutes later places 20, 21 and 22 had 33, 6 and 3 files
  (`films --past 12` on the running hour, 151k tokens). How the teacher's side got there, each step measured: the first label of the ledge (four files, one
  visit) did not carry to the next visit, which read 11-17 and ranked 112th of 334 lives by places climbed, so the screen now asks once about every life
  that read within one place of the top and watches a life on while the teacher places its end on thin ground; a message box over the scene counts as a
  picture of the place. The debrief of those films staged a 27-place ladder with the fight as states one frame shows (the King facing Mario, on his feet
  with his back as the grab side, held overhead, down on the grass, the star).
- **Three defects found on the way (11-25 afternoon), each with its fix on a branch or in a tool:**
  - *Pay taped once is pay by a stale reader.* The day's first three warps were taped at -5.0, unread and -2.7. `tools/repay_tape.py TAPE POLICY.PT --out DIR`
    (card One-teach) re-reads a whole tape through the reader as it is now and the actor's own Progress class in two minutes of CPU and writes a folder
    that replays as a tape; branch `learnpay` (38c85bec, `--repay 1`) does it in the learner on every window, with a death charged the fall to where
    lives begin again. Not run on a GPU yet.
  - *Acts the policy never makes sink without bound.* On the same mountain states the raw logit of B went -7.3, -8.2, -9.9, -10.2 over the day's networks and
    Z -11.4 to -14.8, the floor at -6.2: the press cost prices every floor draw and nothing pays one. Branch `alive` (`--alive`; 3e-4 after review) holds
    raw odds within 2 logits of the floor; branch `bold2` draws more boldly at places the fleet has rarely played, control included.
  - *The place reader can go dead on a picture unlike any it has seen.* The King's speech close-up gave a loss of 435 and left the reader's hidden features
    exactly zero on those frames, so it read 17 there whatever was trained, and its pay elsewhere tracked height less well (0.407 -> 0.366). A fresh Where
    fitted on the store in two minutes of CPU reads them (`tools/refit_where.py`, `transplant_where.py`). Its features have norm ~400 and no
    normalisation: a LayerNorm before the last layer is owed.
- **Hour 5 (15:33) and after.** It started from hour 4's end with a reader refitted from a fresh start on the whole store (the one in use could no longer
  learn the King frames), on the landed 27-place ladder, with `--alive 3e-4` and six tapes re-paid with that reader. Its first warp (A0 body 46, minute 5)
  was read 20 within six seconds and paid +3.3 places as it played: the first of the day paid right at play time, on a body none of the reader's files came
  from. The life that reached the King is not replayable: a tape's ring holds 37 minutes of a 60-minute hour and it played in minute 12-15. The learner's
  own front clips of it survive; the teacher confirmed six clips at places 19-21 (the first since 09:17) and the draw of kept clips by place rarity is on
  branch `frontier`. By the game's action codes (evaluation) that body was not thrown by the King: after 24 s in his speech it ran 645 units in 0.7 s and
  off the plateau.
- **A place reader that is not trained (branch `lookup`, e51a1534, `--lookup 1`; not run on a GPU).** A frame is looked up among the teacher's placed frames:
  tokens pooled to 5x5 patches, the 15 nearest by cosine, places weighed by similarity^8. Held-out tenth of the store's files 0.74 exact, 0.85 within one
  (a fresh trained reader 0.76, 0.85); a whole tape with its own files out of the memory: pay against height gained in the same 3 s 0.45 (the trained
  readers 0.37-0.41), a warp read from other bodies' visits. A new placement reads from the next scan, nothing can be shocked dead, a renumbering is a
  relabel of files, and the fourth optimizer group goes. It also chooses what the teacher is shown: of hour 4's 233 near-top lives it left 223 alone and
  showed 10 (`tools/novel_lives.py`), 43k tokens for the hour's end instead of about 250k.
- **What is queued, by Opus's plan of 15:50 (one change an hour, each after its own adversarial review):** hour 6 (about 16:35) `--bold 2` on learners and
  the control with `--alive 3e-4 --alive-stick 1e-4` and kept clips drawn by place rarity (branches `bold2`, `frontier`); hour 7 learn-time pay
  (`lookup` at 6af7e999 with `--repay 1 --lookup 0`: after its review only went is replaced and a window's potential starts at the tape's place, which
  took its agreement with a full-history re-read from 0.83 to 0.98); hour 8 `--lookup 1`; hour 10 shortened, then the frozen real-time exam before 22:15.
  In hour 5 `--alive` brought the raw odds back to the floor's neighbourhood in 16 minutes (B -9.0 -> -7.3, Z -15.7 -> -8.4, the centred stick -12.3 -> -8.7).
- **The teacher's routine runs by itself:** `runs/lab/One-teach/20261125/tools/hour_screen.sh LEG` (the lookup reader chooses the lives, the teacher places
  the ones on thin ground and confirms the kept clips at the top places, rows filed under the lock, no call past 98% of the weekly meter); `screen_loop.sh`
  runs it every 30 minutes on the newest hour until 22:15 (stop: `touch runs/lab/One-teach/20261125/STOP`), and the chain runs it at each boundary.
  `tools/reader_health.py POLICY.PT` shows whether the trained reader reads its newest places or has gone dead on them.
- **Teacher spend 11-25:** 1.35M Astra tokens by 15:40; the weekly meter reached 97% at 15:34; my calls stop at 98%.
- **Wrong today, for the record:** the label at the ledge would "pay the next warp +3" (it was checked only on the life it was taught from); the death
  charge would raise pausing on the mountain (START fell from 0.24 to 0.16 of ticks; the pause screen's far view was being read as a place, which Opus
  found and labelled away); "the potential is held on 0.65 of mountain ticks" (0.32: a settled potential also takes no step); the potential's lag
  "matters most" (RATE 0.05 to 0.25 moves the pay's agreement with height from 0.41 to 0.43).
- **Not run yet:** `--bold T` (branch `bold`): a learning body draws its pad at a temperature that rises with how little the fleet has played at or beyond
  its place. Offline at 2: in the hollow Z 0.0025 -> 0.0127, centre 0.0003 -> 0.0014, B 0.013 -> 0.047, 0.68 nats a decision from the policy's odds.
- **Unsolved:** before the first star the debrief's only outcomes are deaths and the teacher's own reading of the frames. Telemetry may grade it afterwards
  and may not feed it (H1).

## How to work here

- First line to the owner: the rung, the odds of a new star, what binds. One change per measurement where time allows; say when it does not.
- Look at the play first: `runs/lab/One-unify/20261124/step_sheet.py` (frames around paid ladder steps), `plank_heading.py`, the plank and the upper
  level by the way taken (`runs/lab/One-acts/20261123/plank.py`), `scripts/summit.py`.
- Grade a pay against telemetry before paying it (`ladder_read.py`: every step the tracker would pay, by walk distance). Telemetry grades and never
  picks what the teacher sees. The tracker's constants (6 s stuck jump, 5 s recency) and the teacher's "within one place" were chosen that way on 11-24.
- A claim is the frozen real-time exam (`scripts/exam.sh`), beside its start network, same seed.
- Unit tests: `~/venvs/gpu/bin/python -m pytest couch/tests --ignore=couch/tests/test_one_sm64.py` (90 seconds); the real game:
  `COUCH_LIVE=1 ... couch/tests/test_one_sm64.py`.

## Run it

```bash
TEACH=1 TEACH_ARGS="--n 48 --far 12 --screen 12 --closes 20 --round 30 --windows 120" CONTROL=1 CONTROL_TAPE=0 GPUS=1,2 \
  scripts/train.sh RUN CKPT 60 3 --depth-pay 0.5 --wonder-pay 0.01 --place-pay 0.5 --front 20 --ratio 8    # as leg 8 (runs/lab/One-unify/20261124/leg.sh); HISTORICAL - refused since 11-26 (no wonder pay; the learner's defaults are the one rule)
~/venvs/gpu/bin/python scripts/coach.py snap --run RUN --n 192     # moments to place, picked without telemetry
~/venvs/gpu/bin/python scripts/coach.py ask --n 192                # the teacher places them (tokens and the weekly meter in runs/core/one/places/rounds.jsonl)
~/venvs/gpu/bin/python scripts/coach.py confirm --run RUN          # the teacher confirms the frontier clips the learner kept (TEACH=1 does it every round)
~/venvs/gpu/bin/python scripts/coach.py fit --ckpt CKPT --out OUT  # fit the place reading on the store (the learner also fits it live)
~/venvs/gpu/bin/python scripts/coach.py films --run LEG --lives 12 --know medium   # the teacher watches a finished run's frontier lives as films and places them row by row (~14k tokens a life)
~/venvs/gpu/bin/python scripts/coach.py films --run LEG --past 1 --max-weekly 97      # at the cap: one cheap call on where 48 lives of every actor end, then in full only those past the places the reader reads (30-60k tokens)
~/venvs/gpu/bin/python scripts/coach.py debrief --run LEG          # it reviews those films: notes, the stall, a rewritten list there (new places are staged, not landed)
~/venvs/gpu/bin/python scripts/coach.py land                       # between legs, by hand: apply a staged ladder, then shift every network that plays on
~/venvs/gpu/bin/python scripts/coach.py check --ckpt CKPT          # before a launch: would a learner keep this checkpoint's place reading? (exit 1: cleared)
~/venvs/gpu/bin/python scripts/coach.py stages                     # the teacher names the choice screens on the way; the store is renumbered (old goal kept)
~/venvs/gpu/bin/python scripts/coach.py shift --ckpt CKPT --out OUT  # carry a network's place reading over to the renumbered ladder (--on before for an unstamped one), then fit
runs/lab/One-unify/20261124/acts.py LEG                            # which act every course entry chose (grading only)
runs/lab/One-unify/20261124/frozen_acts.sh OUT START_NET END_NET   # two networks frozen from power-on, same seed, their act choice
scripts/exam.sh RUN CKPT SEED                                      # the King exam; writes RUN/row.json
```

`train.sh` links the lineage's placed frames (`runs/core/one/places`) and confirmed frontier clips (`runs/core/one/front`, 152 at the end of 11-24) into every
run's pool. A run writes about 75 GB (three actors' tapes at 18,000 ticks and frames at 320 px); say the free disk before a launch. Stop a run with
`touch RUN/A*/STOP RUN/C*/STOP RUN/learn/STOP`. A network from before 11-24 is widened to the 41-cell stick and gets a place reader when loaded.
