# State (2026-10-23 late morning update)

Goal and rules: AGENTS.md. Failed ideas with numbers, cost and why: `docs/FAILED.md` (read before proposing anything).
Everything before 2026-10-16 (runs n1-n8, M1, M2, the credit defect, gates, panels) is in git history at 6aec23b; the
afternoon's state (route runs dv1-dv6, swimming, practice, the distilled head) at ce82d6e. Older history by tag.

## Start here (next session)
PROTO 2026-10-23 06:20 (runs/s5/loop/PROTO.md, runs/s5/loop/proto/): one-shot visual memory of the named target, couch/perception/prototype.py, gated
and wired. Sol confirmed 83 first sightings (77/120 lantern2 train views, all real by telemetry, 0 of its 43 no's real; 6/7 run41 post tracks); DINOv3 crop
look (2x box, 224 px, Eyes weights) vs 4 k-means prototypes (+4 from Sol-no views) + 0.1 if the entity named in the phrase is beside it; thr 0.408 = train
recall 0.55. Held-out (b%6==5, body CI90): lantern2 boxes+finder precision 0.970 [0.959, 0.984], recall 0.633 [0.542, 0.673] (swapped-label control 0.524);
run41 identify shots 1 yes of 132, true, recall 1/2 (Sol's look on the same shots: 3 yes, 1 true): PASS by the rule, but ONE yes; run41 train bodies
(variants chosen there) 11/13 = 0.846. Finder recall 0.246 of posts the detector missed, its yeses 0.945. Wired: no judge look below thr, one Sol identify
look per remembered view above it, finder -> Entities.offer, marked frame aligned with its own tick's box. run42 ran with --proto: LATE MORNING UPDATE below.
MORNING 2026-10-23 (S5 night: run41 21:44-03:54; Opus monitors + morning writer; runs/s5/loop: NIGHT2.md, COACH.md, RESULT41.md,
run41/NOTES.md, run41/sheets/; runs/s5/LOOP.md; runs/s4/VERDICTS.md after "18:32"). ZERO stars, 0 pounds, 0 judged attempts at the post.
s4-int 9bb7726 merges s5-one 80f4678 (tree = run41's 3ca4617); test_loop/coach/wmp/wm: 45 passed on CPU.
- BUILT ON s5-one (10-22): the always-on LOOP (couch/agent/loop.py replaces the practice mode, 3ced738..fd9b967): one goal per body from
  the chain (the practice field folded in as {entity, relation, until}); every tick the hands' goal cost + a back-off from enemy tracks
  that approach by their own camera-compensated motion; own-sense salient moments looked at by Sol (identify for unconfirmed candidates,
  attempt for confirmed ones, 5 frames); judged successes as ATTEMPT_OK into the store; the policy trainer follows the fleet (arm M
  hot-reloads it). SUCCESS VALIDITY (c451d5d: prior identity + box >= 8x16 px + a second strict look, else "unverified", no bit).
  Per-body COACHING (079b805: Sol reads each body's own logs + its last 3 frames every 15 min, sets a waypoint or place goal per body).
- RUN41: 40 bodies from power-on, 360 min, 104,898 ticks/body; V = 20 frozen-CRL bodies, M = 20 WM-policy bodies; all 40 coached.
  Control run40c (no coaching, 40 V bodies, stopped at 128 min). Delivery (ever in the course): 25/40 at 120 min (V 16, M 9) vs
  run40c 28/40 (Wilson CI90 0.49-0.74 vs 0.57-0.80; V-only 16/20 vs 28/40, exact p 0.54): coaching gave no gain (expected >= 34/40).
  32/40 at 360 min (V 19, M 13). Arm M delivered worse (13/20 vs 19/20, p 0.04) and never reached the post (0/20 vs 6/20 bodies,
  p 0.02), as W did in wmfleet3.
- AT THE POST (telemetry < 900 u, scoring only): 9 arrivals / 6 bodies in 6 h, all V, 7 in the first 2 h (control: 10 in 2 h);
  3.9 s alive (body CI90 2.8-6.0) vs 6.7; hits 0.78 (0.50-1.25); dead 4/9 (0.25-0.67) vs 5/10, all < 20 s; arrivals 1-5 4.9 s and
  1 dead, 6-9 2.7 s and 3 dead: no gain. 10 identify looks there, the post confirmed once (the body left 2.9 s later); 0 attempt
  asks, 0 judged attempts, 0 successes. Sheets: Mario walks into the Chomp's lunge, is bitten, knocked down or dies; he never jumps
  toward the post.
- THE FALSE TARGET: 26 judged attempts, all arm M, all at a cannon, blocks or signs near the start 5.8-8.8k u from the post (Sol: "the
  wooden anchor stake ... miss"); identify confirmations 88 false : 1 real; the Loop's focus shortcut skipped chains to stake_jump_base/
  post_center 90 times at 4.9-7.8k u (none < 2k) and that waypoint timed out 692 times. In-course body-ticks within 2k u of the post:
  1.1% V / 0.8% M; V's share fell from 4.4% (60-120 min) to <= 0.8% after 120 min while skips rose (14 -> 42/h); cause not isolated.
- THE THINKER WAS BLIND AT THE POST: its post sheet was black in all 24 calls (lost-lives sheet in 23); it rendered only after the
  fleet's final episode flush (pieces are written every 9,000 ticks, ~31 wall-min). No coach goal named the post; 76 coached in-course
  arrivals, none within 900 u. Cost: 24 Sol coaching calls 0.81M tokens; 1,738 Sol looks 14.7M; 2,170 Luna arrival checks 15.1M;
  weekly meter 3% -> 5%.
- LEARNER: wmp 144,611 -> 495,806 steps on cuda:0, 25 saves, 23 fleet reloads; relation events 0 all night: nothing about the goal to learn.
- KILLS: delivery read at 120 min not met (25 >= 20); survival (9 < 10 arrivals) and learning (26 < 50) never evaluable. One
  evaluation-only watcher fix (its learning kill counted identify looks; it would have stopped the run at ~100 min). No crash, no
  restart; all four processes exited by themselves.
- DISTANCE TO THE BAR (all 120 stars, same code): unchanged and large. 0 stars, 0 pounds; in 240 body-hours the agent visited the
  first star's object 9 times, attempted it 0 times, and its learner got 0 positive labels. Blockers in order: (1) goal identity (Sol
  confirms look-alikes 88:1 and a confirmation re-routes the chain); (2) navigation inside a course (median 5-7k u from the goal; M
  worse than V); (3) engagement beside a hazard (the threat term backs off or the body is bitten; nothing approaches and jumps);
  (4) arrival supply (~1.5/h on 40 bodies), far below what a learner needs; (5) the thinker sees no frame of the decisive moments.
08:00 UPDATE (night writer 2, written 04:45; runs/s5/loop/FIX42.md, gate42/result.json; no RESULT42). s4-int fast-forwarded to s5-one
000506f (A 99951cb, B 211e681, D f0b7ca5); CPU suite 442 passed (FIX42); test_loop + test_coach 25 passed after the merge.
- (A) IDENTITY GATE FAILED. scripts/identity_gate.py re-asked Sol (gpt-6.1-sol, low) on run41's stored identify shots; real = body
  < 900 u and the post projected inside the padded box (telemetry scores only). n 247 = 240 of 1,633 answered shots (all 3 real, all
  88 false confirmations, 149 of 1,542 refusals, weight 10.3) + 7 detector tracks on the post; 10 positives; body-bootstrap CI90.
  Gate: precision >= 0.90 at recall >= 0.5 on held-out bodies b%6==5 (n 28, ONE positive).
    V1 the loop's 5-frame look, frame-1 box:  precision 0.018 (0.00-0.06)    recall 0.60 (0.17-0.88)  held-out 0.50 (0.0-1.0)
    V2 claim-tick frame + box + phrase:       precision 0.011 (0.003-0.023)  recall 0.80 (0.67-1.00)  held-out 0.016 (0.0-0.05)
    V3 V2 + chain-derived context, "instead": precision 0.031 (0.007-0.081)  recall 0.90 (0.67-1.00)  held-out 0.031 (0.0-0.16)
  Nothing adopted; loop.py's look unchanged. Why: 3 of 1,633 shots are real (the stream is 99.6% wrong), so 0.90 needs a false-yes
  rate of ~0.03%; V3's is 5.8% (V1 3.4%, V2 17%); V1's false yeses are systematic (re-asked: yes again on 55/88, on 0/149 refusals).
  Post seen from 1.8-2.2k u counted real: V3 0.27 (0.06-0.54). Unfixed: 88% of V1 looks box frame 1 with the box from 6 ticks
  later. Cost 741 Sol calls, 5.37M tokens, 16 min, weekly meter 5% -> 6%.
- (B) a confirmed identity never moves a chain step (forward only by confirmed arrivals or coach goals). (D) the Recorder writes each
  body's open piece every 600 ticks and the thinker's sheets read it (CPU test: no black panel at tick 1,200). B and D untested live.
  (C) runs/s5/loop/run42/cmd.sh = run41 without arm M (40 V bodies, seed 32, stores without lantern2/probe and wmfleet3): ready.
- RUN42 DID NOT RUN: the gate failed and the rule says stop after B-D; this look would still send attempts to signs and cannons.
Next: identity from more than one look, gated offline first: V3 on two independent views of one track; a cleaner candidate stream
(detector confidence/size); identity only past the preceding waypoint. Each gate needs > 7 positive tracks (~1.5 arrivals/h on 40
bodies); then engagement at the post in the world model from run41's 9 visits; then one V run with a shuffled-verdict twin.
LATE MORNING UPDATE (night writer 3, 08:30; runs/s5/loop/PROTO.md, proto/result.json, run42/RESULT42.md, run42/NOTES.md). s4-int fast-forwarded to s5-one db79e60
(PROTO b5a425e + score logging db79e60); test_prototype + test_loop + test_coach 34 passed on CPU.
- PROTO GATE PASSED (pre-registered: precision >= 0.90 at recall >= 0.5 on both held-out sets b%6==5, body-bootstrap CI90, control = Sol's yes/no labels swapped).
  Seeds: 127 Sol calls (lantern2 placed-start views, DIAGNOSTIC data: 77 yes all real, 43 no none real; run41 post tracks 6/7) -> 83 pos / 44 neg views; thr 0.408
  (train recall 0.55) and finder 0.533 (train precision 0.914) fixed on train bodies before any held-out number.
    run41 held-out identify shots (132, 5 bodies): 1 yes, precision 1.00 [1.00, 1.00], recall 1/2 [0.00, 1.00]; swapped 0.023; Sol's own look 3 yes, 0.333
    lantern2 held-out boxes + finder (6,188):      601 yes, precision 0.970 [0.959, 0.984], recall 0.633 [0.542, 0.673]; swapped 0.524 (recall 0.548)
  The run41 half rests on ONE yes (run41 train bodies, variants chosen there: 0.846 [0.625, 1.00]); finder recall 0.246 [0.095, 0.371]. Cost 0.83M tokens, meter
  6% -> 6%, cuda:0 ~20 min; 11 ms per 24 crops live. WIRED (drive.py --proto): no judge look below thr, above it the fleet view memory else one Sol identify look;
  finder -> Entities.offer; the marked frame carries its own tick's box. Not wired: live re-seeding; a confirmed key is never re-scored (one tracker hop onto Mario).
- RUN42 RAN (run42/cmd.sh after setup.sh, 05:52-08:22; 40 bodies all V, no arm M, coaching 10 calls, trainer cuda:0; smoke42 passed; 0 crash/restart/kill).
  Identity FIXED live: 31 Sol target confirmations: 28 on the post by label, 2 on the stake by sheet, 1 unclear = 0.97 (CI90 0.87-0.99) vs run41 1-4 of 89; prototype >= thr
  rows on the post 89/99 = 0.90 (0.84-0.94) uncapped, 0.58 strict; recall 57/89 boxes = 0.64 (0.55-0.72); 38 Sol target looks vs 1,633. Delivery 38/40 at 120 min
  vs run40c 28/40 (Fisher p 0.006), run41 V 16/20 (p 0.09); post arrivals 24 / 16 bodies (CI90 15-34) vs run41 V x2 = 14 (6-23); 3.7 s alive, 3/24 dead.
  The delivery gain's cause is NOT isolated (no arm M, no goal jump, prototype, tps 222-235 vs ~205); no concurrent shuffled twin.
- ENGAGEMENT UNCHANGED: 10 attempt asks, 8 judged, all miss (boxes on the stake 6/8): Mario runs past, is knocked down or bitten, never jumps onto it; 0 successes,
  0 stars; 1 telemetry on-top spell (e6, 18 ticks, no look); trainer 495,806 -> 646,554 steps, 0 positive labels. Post sheet empty in 10/10 calls (route.py counts
  visits by chain step; no body held it); lost sheet rendered 7/10. Cost 346k coaching tokens, 123 Sol looks, 864 Luna asks, meter 6% -> 6%.
Next: engagement at the post learned in the world model from the 33 recorded visits (run41 9 + run42 24), gated offline; post sheets keyed on own-sense arrivals.

MORNING 2026-10-22 (night S4 20:00-07:00; Fable commanding, Opus 5.5 builders; runs/s4: VERDICTS.md after "19:45", wm2/GATES.md,
wmfleet3/run/curve_final.out, wmfleet3/LOOK.md, memprobe/RESULT.md, RECUR.md, CONTRAST.md, wm/NIGHT.md). ZERO stars; 0 pounds on
the stake. s4-int d8ccb95 merges s4-launch 80fda40 (= the play tree + s4-wm-night 9fcd97c); 79 wm/wmp/scorer/effect tests pass.
- MEMORY PROBE (old lineage, s20k-s30k): the 15 s state held less of the opponent than its own input: time since lunge onset from
  all 18 tokens 0.40 (majority 0.47) vs the raw 15 s track 0.75 (n 2,500); radial sign AUC 0.59-0.61 (t0 0.58) vs the raw record
  0.79; the remap stick class was in the state (0.32 vs oracle 0.33, t0 0.20, n 1,341) and unused; a 2-frame cut made the foot
  6.7% better. Cause: SHORTCUTS: every head also saw the raw present (decoder query and residual x0, the raw entity record,
  displacement targets); the state was never the only path to a target. The first blind fix on those weights read nothing at
  hour 4 (stick wm-t0 -0.025 [-0.038, -0.012]); a review found the anchor sampler drew the gated position in 12% of windows.
- FIXES, then a restart from step 0 (21:45, runs/s4/wm2): blind intervals (half the windows mask their last frames, pads kept);
  repaired anchors (required positions kept, shortcut-free anchors at real frames q 0.5, own-slot entity targets); stale
  references (the decoder predicts the change since the last-seen frame: the gradient audit found 86% of the blind error was
  layout); a recurrent summary token (GRU, 19th token); loss weights from that audit; the temporal InfoNCE objective, chosen
  by a paired A/B at hour 1 (same seed and batches: grid/foot/ent losses 2-4% lower; vs its 2-frame cut since-onset +0.021,
  radial +0.038, stick +0.022 [+0.007, +0.038] where A had -0.052; A stopped at s16797); the switch-window remap sampler (00:06:
  no training window had held a mapping switch, while G3 tests 2-4 s after one).
- THE FRESH LINEAGE (wm2/GATES.md, held-out bodies, body CI90; controls: the same checkpoint cut to 2 frames, and FROZEN old
  references t0 s66387 (2-frame) and ta s25964 (pads deranged), not step-matched). G3 remap g_twin hours 1-8: -0.107, -0.110,
  +0.008 (first hour after the sampler fix), +0.027, +0.015, +0.044, +0.050 [+0.046, +0.055], +0.070 [+0.063, +0.077] (wm 18.9
  px vs t0 20.3). G5 stick class from the state vs its 2-frame cut: h7 0.567 vs 0.359 (+0.207 [+0.187, +0.228]), h8 0.584 vs
  0.354 (oracle 0.340); through a 10-frame gap +0.037 [+0.016, +0.058] (h7), +0.052 [+0.014, +0.093] (h8). Opponent: G1 cells
  1-3 s vs ta +0.035 (h2) -> +0.070 [+0.064, +0.077] (h7), +0.072 (h8); vs t0 -0.096 (h1) -> -0.003 [-0.009, +0.002] (h7),
  -0.002 (h8): caught up with the 66k-step no-memory model, not beaten; radial sign gains ~0 from memory (so does the oracle,
  0.756 vs 0.792); since-onset vs the cut +0.018, +0.037, 0, +0.052, 0, 0, 0, +0.014: the probe collapses to the majority
  class in 4 of 8 hours, descriptive only. G2 (executed vs foreign chunk) noisy. Move head (camera-compensated displacement at
  5-20 ticks in dyn's scale, 9fcd97c, on since s53195): loss 0.443 -> 0.29 (s103.8k); its px gate is not built.
- POLICY AND LAUNCHER: the 20:50 smoke and the 21:05 audit found five launcher-path bugs, fixed before launch: strict load of
  post-fix checkpoints (phase 1 crash), imagined rollouts reading slot 15 instead of the trained readout, the actor exploiting
  the critic's milestone column on its own chunks (presses 25% vs 2.6% logged), no binaries symlink (fleet stops at startup),
  the effect judgement off (no positive bit possible); also the gate's old rule, no --ms-admit, no entities. 01:25: the stake
  path was DEAD without --trigger 1 (program waypoints skip arrive checks and never time out; the proof run drew
  stake_jump_base 2,662 times and post_center 0). Policy: wm_policy.py 100 min from wm_s16766, then frozen for the fleet.
- W COULD NOT NAVIGATE (fleets 00:46, 01:25): course entries W 0 vs C 7 at 26 min (in the castle 0 vs 8 at 19 min), stick
  neutral 32% vs 6%, WAIT 29% vs 3%. Cause (CPU replay, 100 pools): the WM foot head predicts the SCREEN position, which the
  camera holds still (57 px vs dyn's 25; its goal cost vs dyn's Spearman -0.82); the milestone price entered arm M's pool
  uncapped (-24,560; spread 133 vs 31 for the goal); holds were free. Fix 47f8248: dyn's goal cost + WM-priced death/hit/dealt,
  milestone off at run time, holds pay their ticks (pick vs dyn Spearman 0.01 -> 0.69, holds 36% -> 5%); W vs C = WM
  harm/timing/proposals vs the CRL's.
- FLEET3 (02:21-06:51, 40 bodies lock-step, 79,079 ticks; W = 20 even bodies arm M, C = 20 odd crl:V; telemetry scores only;
  curve_final.out): course-h W 24.5 / C 27.6; stake approaches W 0 vs C 0.145 [0.033, 0.295]/ch (n 0 vs 4, perm p 0.17); zone
  W 0 vs C 0.77 [0.13, 1.60] s/ch; hits+deaths W 4.61 [3.29, 5.82] vs C 2.94 [1.49, 4.90]/ch (diff [-0.70, +3.47], p 0.23);
  firings W 2,094 vs C 1,033/ch (p 0.05). Sol: 2,400 effect judgements (median 4.1 s, 17.7M tokens). Every DEALT bit was
  false: 20 from the thinker's experiment bridge_wrong_pit_exit_v8 (it selects Exit Course; Sol rightly says yes to its
  expectation; W 4 / C 16) = a REWARD HOLE (the policy was frozen), 1 a false W yes on a cliff ledge. No pound, no star.
- W'S FALSE TARGET (LOOK.md, sheets): W fired the stake_jump_base program 2,072 times (C 243), median 7,720 units from the stake,
  0 within 900; 89% within 300 units of one corner near the spawn (grass against a rock wall); 10 of 20 W bodies went there,
  35% of all W course time (C 0 rows). Not a stake detection (stake track at 0.14% of firings): the chain advanced on false
  arrivals (Luna arrival yes at the corner 10 of 32; "Chain Chomp" boxes on Mario's own sprite in 78% of 36) and the trigger
  fires within 60 px of the pointer's point. The 06:05 VERDICTS reading (detector calls objects the stake) is not supported.
  The trap is W's navigation (body 0 spent 94% of its course time there, never firing; cause unmeasured); C's 4 approaches were
  accidents on the path (no program fired in the zone).
- DISTANCE TO THE BAR: the memory bar is met for the controller mapping (in-context remap beats the no-memory reference and
  survives a gap), partial for the opponent (phase readable in some hours; prediction = the no-memory model); play unchanged
  (W 0 approaches, C 0.145/ch, 0 pounds, 0 stars). Missing: world-frame motion in the model for navigation (move head trains,
  ungated); target localisation (arrivals and entity boxes fire on Mario, walls, the HUD); DEALT only from judged program
  waypoints (no general dealt sense); sample efficiency (4 approaches in 52 course-h).
Next: (1) move-head gate (k=20 error vs dyn's 25 px, held-out castle-grounds rows); (2) arm M on the move head if it passes, and
the cause of W's corner trap; (3) entity threshold + arrival verification (reject boxes inside the avatar or the HUD band,
require a stake track; sheets); (4) DEALT/MILESTONE only from waypoint programs' expects; (5) W vs C rerun with (1)-(4),
primaries approaches and hits+deaths per approach; (6) the real-time eval (10 Hz, frozen) of the winner.

EVENING 2026-10-21 (S4 day 07:00-20:00; Fable commanding, Opus 5.5 builders; runs/s4: VERDICTS.md after "06:55", OPPONENT.md,
lantern/RESULT.md, ENTITY.md, lantern2/, ent/phase/gate.json, WM.md, wm/GATES.md, memprobe/RESULT.md). Owner 16:15 (WM.md):
LLMs/VLMs are slow and never real-time, that was the point of System 1 / System 2; stop drifting; the core problem and ONE
path. ZERO stars; pounds within 150 units of the stake only under diagnostic placement (lantern 1 per arm, arena test 2 one).
- BUILT on s4-int (head 0b7295d): O1-O4 (a190673); the ENTITY layer E1-E4 (OWLv2 + DINOv3 patch tracker on the thinker's named
  entities -> entities.bin; tracks in the CRL belief with dynamics/CONTACT heads; entity targets; contact priced in timing); THE
  WORLD MODEL OF RECORD couch/agent/wm.py (16 slot tokens + side token + entity token per frame, causal transformer over 150
  frames, pads as tokens; heads: PCA-64 grid at k 5-150 residual on x0, foot, 4 outcomes, entity displacement), twins T0 (2-frame
  context) and TA (actions deranged), scripts/wm_train.py, hourly gates scripts/wm_gate.py -> runs/s4/wm/GATES.md; 63 stores,
  53.7M frames, 3.3-3.45 steps/s on cuda:0; review caught a fatal label bug first (46ed5ee: sensed mask in the wrong column order,
  x3A's 168 deaths lost; restart 16:36); the policy stage (wmp.py, scripts/wm_policy.py, scorer arm M) waits behind the gates.
- MEASURED (held-out bodies, body CI90, telemetry scores only). O-gates: the 15 s belief adds < 1% to opponent motion at 1-3 s
  (cut minus full +0.0069 [0.0033, 0.0114]); timing wait-gain AUC 0.494; hz_hit2 NOT inverted (gate artefact; logit pair 0.53,
  then 0.46 vs twin 0.50); proof run with deaths counted apart: V vs W hits 3.86 vs 9.05, deaths 0.30 vs 0.83 per course-hour.
  Lantern diagnostic (diag placement 400-675 units from the stake, 24 bodies, 42.8 course-h, 221x the proof run's exposure):
  per-cell opponent head 1.79 -> 0.72 in 30 min, then flat; its 2-frame twin better (-0.009 [-0.011, -0.008]); timing on vs off
  hits per approach 0.525 vs 0.537 (p 0.93). Arena test 2 (entity layer, same placement, 37 min, 7.9 course-h): 188 s/ch within
  300 units (diagnostic 1: ~0), stake arrivals 52/ch, 95 pound-program firings, 29 s on top; timing on vs off hits 261 vs 253/ch
  (p 0.81), deaths 39 vs 48 (p 0.37). E2: Chomp 1-3 s ahead 36.9 px vs constant velocity 97.1, no-change 46.4, belief-cut twin
  37.2 (L-E +0.47 [-1.95, +4.30], n 670). Phase features: hit 1-3 s ahead belief 0.78 vs cut twin 0.92 vs no track 0.83 (n
  11,101 / 207 hits; training bodies 0.9996). WM hour 1 / hour 2 (steps 8k / 18k, step-matched): G2 hit within 20 ticks,
  executed vs foreign chunk, wm-ta +0.08 [+0.02, +0.14] / +0.10 [+0.03, +0.15] (291 positives, 40 bodies): ACTION GROUNDING
  PASSES. MEMORY ABSENT: G1 opponent cells 1-3 s wm 0.678 vs no-change 1.015, cv 1.609, but 1-wm/t0 +0.3% / +0.2% [+0.0, +0.4];
  G3 remap g_twin -0.047 / -0.017. PRE-FIX (s36447, 35 min of the 19:00 mix: remap share 0.3, arena x6): G1 +1.3% [+0.9, +1.7],
  G3 -0.087 [-0.100, -0.075] (wm 23.5 px vs t0 21.6), G2 at 20 ticks -0.004 [-0.074, +0.081]. Memory probe (linear probes):
  time-since-lunge-onset bucket from all 18 state tokens 0.40 (majority 0.47) vs 0.75 from the raw 15 s entity track (n 2,500);
  Chomp radial-motion sign AUC state 0.59-0.61, t0 0.58, raw current record 0.79 (n 1,578): the state holds less of the present
  than its input; the remap stick class is in the state (0.32 [0.28, 0.35] vs pad x foot oracle 0.33, t0 0.20, n 1,341) but the
  foot head does not use it; attention reaches back (55-74% beyond 2 s); 2-frame memory cut: grid 1.6% worse, foot 6.7% BETTER.
- CAUSE AND FIX: every head had a shortcut to the raw present (decoder query and residual x0, the entity head's raw current
  record with velocity, a displacement foot target): the state was never the only path to any target. Fix on s4-wm-mem (4194389,
  f5e4b7f, e9ddbdb; not yet merged; tests pass): BLIND intervals (half the windows replace the last 1-30 frames' grid by a learned
  token and zero foot/entities/events, pads kept; anchors inside also lose x0 and the raw entity record), heads read all 18 tokens
  through a readout initialised as the old slot selector (exact resume, max |delta| 0), entity targets also out of view, ent
  weight 1.0. Resumed 19:39 from wm s36447 / t0,ta s25065 (launch_mem.sh; 8 min lost to an optimizer-resume crash); TA frozen at
  s25964 (action-blind by construction), t0 alone on cuda:1; 20:03 wm step 41,450, losses finite.
- OPEN PROBLEM: no predictor of the opponent has beaten its 2-frame twin (per-cell O1, entity E2, phase features, the WM); the
  tracks carry the phase (0.75), the trained state drops it; whether blind intervals make the state carry it is unmeasured. On
  the course the Chomp is seen ~130 s in 150 course-h; arena placement is a diagnostic, never a result.
- DISTANCE TO THE BAR: no star in any S4 run; the controller has never had a memory that carries an opponent, so "wait, then
  go" has no predicted value and the harm value learns to stay away. True by morning or the fix dies (kill at hour 6): G5
  (memory gate, being built): since-onset from the state well above 0.40 (track 0.75), G3 g_twin > 0, G1 wm-t0 > 0, G2 wm-ta > 0.
Next: (1) hourly gates with G5 on the resumed lineage; (2) once they pass, the actor-critic in the WM's imagination (cuda:1), then
the 40-body fleet from power-on, 8 h: W = WM scores the pool + actor proposals + timing through the WM vs C = today's hands;
kill W at 3 fleet h if its hits+deaths/ch exceed C's with CI90 > 1; (3) merge s4-wm-mem into s4-int once G5 passes.

MORNING 2026-10-21 (session S4, 10-20 17:00 - 10-21 07:00; Fable commanding, Opus 5.5 builders; everything in runs/s4:
DECISIONS.md = the owner's directives + the boss-fight decomposition (addendum 20:50), FULL.md = the full-system spec + W3
addendum, VERDICTS.md = every verdict with numbers, PLAN.md BRIEFS A1/A2/B1/B2/B34/C/D, full/run = the proof run (funnel.txt,
curve.txt), evalprep, sense, proposal/REPORT.md, full/W4; owner 21:00: "build the complete system before you train or spend
compute; the architecture that will play Bloodborne and fight its boss"). ZERO stars; 0 ground pounds on the stake in any S4
run. What is now true:
- BUILT: the full system S1-S7 as one 10 Hz loop on branch s4-int (head a18fdb8; integration 83b795c + 1d5a572, 355 tests,
  4-body smoke clean). S1 senses from the whole frame into the Store: HIT, DEATH, WET, FADE, EXIT, ENTRY, ARRIVE, plus the DEALT
  bit and `ms` (milestone) column with no dealt detector behind them. S2 the CRL world model (couch/agent/crl.py; 15 s belief,
  remap adaptation kept) with value heads u = (death, hit, dealt, milestone) by n-step TD and horizon heads. S3 the proposal
  head `crl.Prop` sampled into the planner's pool (--prop 64, PROP flag, exact replay), trained inside scripts/crl_train.py on
  the priced planner's picks and imagined targets. S4 practice in imagination (scripts/imagine.py: remembered moments before
  sensed outcomes, search in the model's own rollout, ensemble-agreed solutions -> imagined.bin; no game stepping). S5 the
  thinker's reflection loop with experiments (scripts/route.py --reflect --every 90 --install 1; route v1 -> v4 in the proof
  run). S6 one trainer per lineage + a shuffled-outcome twin with equal compute, hot-reloaded into play. S7 the proof harness
  (scripts/funnel.py --curve/--regions, crl_vgate.py, crl_adapt.py, s4_summary.py, runs/s4/full.sh, runs/s4/eval_full.sh).
- PASSED with controls (held-out FORCED rows, executed-vs-foreign chunk pair AUC, 90% body CI;
  runs/s4/full/crl/V/gate_ms_0405.out, F s692057 vs twin Fs s691733): the death value ranks chunks u_death 0.73 [0.65, 0.83] vs
  twin 0.44 (31 positives; worth_death 0.733), the hit value worth_hit 0.61 [0.56, 0.66] vs 0.45, F-Fs [+0.07, +0.23] (41
  positives); hit-in-chunk 0.85 vs 0.46. First time a value trained on own play ranks action chunks (FAILED's 10-17 rule).
  Imagination (W4, runs/s4/full/W4/gate_F_Fs.out, 16,419 rows, 30 units): the executed chunk's real outcome ranked 0.70 [0.67,
  0.73] vs a random-chunk control 0.505, F-Fs [+0.015, +0.083]; adverse rate 3.69% in imagination's worst quartile vs 0.55% in
  its best (n 2,924 / 901); measured on the P2-lineage checkpoint crl_F_s766247, re-gate on the M lineage that plays. Proposals
  (W3, runs/s4/proposal/REPORT.md, 3,037 held-out rows, 9 bodies): 64 samples beat 256 random candidates in the planner's own
  cost, -2.06 [-2.61, -1.66] vs twin -0.36: search efficiency only. Senses vs telemetry (scoring only): hits 0.86/0.82 (hurt8
  gate, runs/s4/sense/gate_hurt8.json), live 0.92/0.91 on n1 (n 444/828), 0.89/0.84 in the proof run (n 232/394); deaths
  precision 1.0, recall 0.95-0.99 (n 36-79) after the fade back-dating fix and the false-leave check (917b523); backfill of S3
  stores runs/s4/ev/backfill.json (deaths 0.94-1.0 / 0.93-1.0 on x1K/x3A-D, shifted control <= 0.013; x1F 0.21/0.63).
- FAILED (each in docs/FAILED.md): DEALT on this data (Luna confirms 15/240 Qwen yeses; 0/150 enemy hits in n1's uniform
  windows; 0 DEALT sensed in the proof run, so u_dealt has 0 positives); the combined planner cost at chance offline at 85 min
  (0.531 [0.487, 0.557], F-Fs [-0.02, +0.04]; at 04:10 0.570 vs 0.521, CI crosses 0): the state alone predicts hits and deaths
  at 0.88-0.99, the action adds little yet; the milestone head 0.59 [0.50, 0.68] vs twin 0.56 at 64 held-out positives (bar
  100); hz_hit2 INVERTED (0.325 vs 0.493, F-Fs [-0.31, -0.07]) and it sat in V's danger term; proposals' press-timing AUC 0.49 =
  twin; the hybrid pointer (student vis AUC 0.46); B1 pause-menu restart (approaches 0.284 vs 0.284 per body-hour, re-entry 386
  s); route v2 (the reflection removed working waypoints: far east 0.19 -> 0.5); the goal-pixel brake.
- THE PROOF RUN (runs/s4/full/run, 23:45 -> ~06:15, 40 bodies by parity, 133 course-h at 05:30; V = the full lineage priced by
  real sensed outcomes, W = its shuffled-outcome twin, both from crl_M_s537703; telemetry scores only;
  runs/s4/full/run/curve.txt): V vs W per course-hour: telemetry hits 4.1 vs 8.7 (diff CI [-6.9, -2.2], perm p 0.0025), deaths
  0.32 vs 0.80, approaches to the stake zone 0.16 (11) vs 0.39 (25) (diff [-0.37, -0.08], p 0.022), zone 40 vs 72 s in all, post
  (<300 units) 1.6 vs 15.6 s, far east 0.74 vs 0.34, program firings 0.44 vs 1.03 (p 0.0075); 0 pounds and 0 stars in both; no
  slope separates (p 0.38-0.64). V halves hits and deaths and does not engage. Mechanism (timidity): until 04:10 the price was
  harm only (P_d 93,807 and P_h 362-2,215 own ticks; P_dl 0 because nothing was dealt; P_m 0 before admission), and harm is
  densest where the goal is (Chomp zone ~1,900-2,800 hits+deaths per course-hour vs 3-5 in the far east,
  runs/s4/evalprep/regions_gbN_gbR.txt), so the cheapest plan sends V to the safe far east. The arrival milestone (ARRIVE = a
  Luna-confirmed waypoint arrival as a positive, 52bd3e3, 735 positives in the stores) was admitted provisionally at 04:10
  (a18fdb8 gate; kill rule V deaths > 2x W, not fired; live P_m -24,857): one V window of 0.705 approaches (5 visits, 18 s in
  the zone), then 0 in the next two.
- SUPPLY at the stake is the binding limit: n1 11 approaches in 6.5 h; G-B route gbR 0.77 vs gbN 0.16 approaches per
  course-hour; the proof run's 40 bodies 36 approaches / 37 visits in 133 course-h, 24 visits end on the low field within 10 s,
  1 of 93 fence lives reaches the zone within 60 s, 17 s within 300 units in all, 0 s on top; re-entry after a death median 322
  s.
- THINKER AND JUDGE: Luna confirms the thinker's arrival phrases 32/709 on route v3's tightened phrases (n1 on v2: 111/349);
  NEAR recall 0.30 vs Qwen 0.66; the account serves 10 Luna calls/min. The chain starved (7 advances in 2 h); after v4 (04:30)
  advances bridge_entrance 27, chomp_path_crest 20, bridge_deck 17, bridge_far_landing 6, chomp_gate_front 2, stake_jump_base 0,
  post_center 0. The reflection loop (runs/s4/full/run/route: chain_v1-v4, rationale_v*.txt, notebook.json, meter.jsonl) read
  its own counts and rewrote the route three times in the night. Paid cost of the session: ~7 Sol calls (51-117 s each: route
  v1, reflections on gbR, n1 x2 and the proof run at 01:27/02:58/04:30), Luna's live confirms and ~105 DEALT audit calls; the
  Codex meter stayed at 1%; Qwen is free.
- REMAP LINEAGE: the P2 lineage used by the first trainers (runs/s3/crl/pv2/crl_P2.pt, remap-weight 0) had LOST in-context
  adaptation to unseen controller mappings (g_twin -0.49 [-0.70, -0.33], g_swap -0.04) while crl_M_s537703 keeps it (+0.18
  [0.09, 0.26], +0.27 [0.15, 0.37]; 122 onsets, 3 bodies; runs/s4/evalprep). Trainers restarted from crl_M_s537703 at 20:45
  (runs/s4/crl2); the proof run's lineages (runs/s4/full/crl/V, W; trainers pids 3853663/3853919, --minutes 420 from ~02:18)
  start from it with remap-weight 0.5.
- PROGRAMS vs LEARNED SKILLS: the pound and the hop-then-pound at the stake (chain waypoints stake_jump_base, post_center) are
  thinker-written programs, i.e. bootstraps, never reported as learned skills; they fired 0.44-1.03 times per course-hour and
  produced 0 pounds on the stake. Learned and accumulating in weights: the senses (hurt8), the world model, values, horizons and
  proposals; on disk: the thinker's notebook and chain. Hand-set knobs still in the loop: NEAR hold 30 ticks, cadence 5, eps
  0.10, Luna cap 9/min, the price rule and the admission bars. Audit 20:40: no SM64 noun or coordinate in agent code outside the
  telemetry scorer.
- MORNING EVALUATION: MORNING EVAL (runs/s4/full/eval/SUMMARY.md, frozen weights, 16 bodies x 25 min from power-on each, telemetry scoring only): UNDERPOWERED at the hard spot (course-hours per eval 0.3-4.9; F_end 0.57: the harm-priced lineage stays out of the course; approaches 0 in every lineage eval except h0 0.41/ch; hits per course-hour h0 13.2, F_h2 15.4, F_end 1.8 (1 hit in 0.57 ch), Fs_end 8.9; real-time F_end 8 bodies 0.37 ch, 2.7 approaches/ch). REMAP RETAINED: F_end on held-out mappings g_twin +0.27 [0.17, 0.35], g_swap +0.38 [0.24, 0.48] (122 onsets, 3 bodies; ref bodies +0.26/+0.49): the night's training kept in-context adaptation (the P2 lineage had -0.49). Regions: too few events for a claim (F_end 1 event).
- WHAT BLOCKS THE BAR: no positive outcome the agent senses at a rate that trains (DEALT 0; milestones through a rate-capped
  judge at ~1% of rows), so every priced value turns timid; supply at the hard spot is 0.2-0.4 approaches per course-hour; the
  heads rank chunks on death and hit but the combined cost does not beat its twin; timing (chained, precise presses) is learned
  by nothing yet.
Next, in order (the boss-fight decomposition's missing pieces, DECISIONS.md addendum; SM64 tests):
1. Damage-dealt examples: the thinker's experiments at the stake and on the enemies on the way (stomp, punch, kick, throw) run
   as armed variants with controls, so DEALT positives exist; then the whole-frame DEALT detector (Qwen first look, Luna audit;
   gate >= 100 held-out firings at precision >= 0.8). Without a sensed positive the values stay harm-only.
2. Opponent-conditioned hit horizon: fix hz_hit2's target and sign and condition it on the opponent's motion in the screen
   tokens; SM64 test: the Chain Chomp's timed lunge, hits within 2 s ranked on forced rows vs the twin, before it re-enters the
   danger term.
3. Proposal training on priced picks over several rounds (search -> proposals -> search finds longer chains) with the twin;
   gate: press-timing AUC above the twin and a best-cost gain that grows per round; re-gate W3/W4 on the M lineage.
4. Supply: arrival phrases Luna can confirm (the thinker writes them from frames Luna confirmed) or a learned confirm policy (a
   head distilled on own frames, Luna auditing a sample), so the chain advances and the milestone head gets >= 100 positives per
   night; admit milestones at chunk AUC > 0.55 with >= 100 positives.
5. The King Bob-omb fight as the boss test (grab from behind with B, carry, throw x3, avoid his grab and the rim): DEALT and
   MILESTONE from his own reactions on the screen, same code, no per-boss code.

MORNING 2026-10-20 (Opus-only stars session S3, 17:35-07:00; everything in runs/s3: LOG.md is the timeline, astra/review.out.md
the independent review; owner's bar in memory feedback-the-bar-2026-10-19-night: intelligence = speed of learning, world
model + planning, novel, general). ZERO stars. What is now true:
- Mining (runs/s3/MINED_SYNTHESIS.md): the Chain Chomp post had never been exercised (21.7 s within 300 units in 146 body-h);
  the free lock-step fleet with exact-reset course spawns gives ~50-76 body-h per wall-hour at zero tokens.
- The free fleet now navigates: a thinker-written chain (runs/s3/chain/chain.json) pointed by the 10 Hz step student with
  timeout advance (G1b: plank crossing 35% vs 2-3% for every earlier thinker-off system, the first thinker-off Chomp-zone
  and post visits; Qwen loop 6%). Bodies reach the post area but never stand on top (0 top ticks in all S3 runs).
- CRL (couch/agent/crl.py, scripts/crl_train.py, gates scripts/crl_gate.py): one recurrent world model (Dyn-warm action
  rollout + belief GRU + heads + ensemble) trained on ~400 body-h of own play: action-dependent prediction established
  (logged chunk -72% foot loss vs shuffled; pooled-token prediction +15%); held-out raised-landing error 43.8 -> 26.4 px
  over the night; the counterfactual button effect is NOT established (model disagreement only; Astra). The belief adds
  nothing on unmapped play (G-C3).
- Planning with the CRL (couch/agent/scorer.py, arm K) vs the same planner with buttons shuffled across candidates (S):
  raised landings per course-hour 1.74x [1.48, 2.07] (body bootstrap), mostly from more attempts; K FAILED its guards
  (deaths 1.51x C, course share 0.72x C). Paired randomized experiments with no-button controls (from 01:38): A kept vs
  zeroed -> airborne 92% vs 5%: clean causal data now exists.
- Running at 07:00 (zero paid tokens): the controller-REMAPPING adaptation test (runs/s3/remap/PREREG.md): fleet x2M plays
  under 48 random mappings (8 stick symmetries x 6 A/B/Z orders; 8 held out, bodies 5,17,29 only), lineages M (belief) and
  M0 (no belief) train on it; primary: M's prediction error 2-4 s after an UNSEEN mapping's onset >= 25% below M0 and a
  shuffled-history control (in-context speed of learning). Read scripts/crl_adapt.py output in runs/s3/remap/adapt/ first.

EVENING 2026-10-19 (owner: "Use the same world-model learner design, but test it directly on SM64"; the paid-thinker
distillation and DAgger line is closed, see FAILED). runs/vrl/design/R11.md, build11/, exp/world11/ (Astra): an
action-conditioned latent world model (causal attention 256x4, 15 s context, open-loop 150-tick rollout at 10 Hz, fixed
own-screen features: pre-f1 Dyn encoder 512 + 5x5 DINOv3 + foot5), trained on f1-f4 bodies 0-9 (33 body-hours) for
4,000 updates (273 s, learned state kept: attention4k/step004000.pt), frozen, then scored once on the sealed run f5.
Real future pads beat permuted pads at 2/5/15 s: visual512 MSE -1.9/-2.2/-2.0%, foot -12/-15/-18%, level-change/black
log-loss -6 to -18%, all body intervals above zero; action-blind control similar. But most of it comes from later pads
chosen after seeing later screens: swapping a randomized 1 s onset prefix costs only 1.4/0.3/0.1% (screen), 7.8/0.4/0.1%
(foot). Verdict: prediction learning exists, the W1 gate (2% at 2 s, randomized-prefix effect at every horizon, admitted
events) is NOT passed; W2 (rewards) and W3 (practice in imagination) stay closed. Screen feedback (W2, Fable): only
level change is reliable; HUD health/death/coins, falls, water fail, free Qwen cannot read the HUD (FAILED, Perception).
Next (R12, Astra): action-grounded dynamics (more randomized pad segments, real time works in any game) and reliable
game-feedback targets. Zero paid tokens; a one-time per-game labelling spend goes to the owner first.

AFTERNOON 2026-10-18 (owner: "RL with what we already had like VLM could work"; "rely on Astra, and Fable if needed"; work as
one team). VLM + RL team under runs/vrl/ (BRIEF.md, LOG.md = the team's running record, memos/, design/DESIGN.md + RUN2.md):
GPT-6 Astra leads research and builds, Fable 5.1 owns evidence/verification/evaluation, Opus operates. Measured: Luna as the
PLAYING thinker fails supply even with the grounder (v0: 4/12 bodies in the course in 60 min, 0.6 bridge attempts per
body-hour vs f5's 7.4; it walks back out of the lobby), at ~0.1 pp of the weekly window per body-hour; Sol+Astra lanes cost
~0.9-1.2 pp per body-hour. Luna as the JUDGE works with the v2 prompt (13 ordered frames incl. a before frame -3 s, explicit
already_true / vague fields, "entering counts"): blind audit 43/45 achieved correct, live 0.86 on concrete intents, but
vague intents ("open grass beyond X", ~40% of live intents) get paid by walking. `drive.py --rt 1` plays on the real-time
fleet (0.46% late decisions with the full agent). `--outcome` (couch/agent/outcome.py, commit 86bedcb) trains a selector
over the hands' candidate chunks from verified thinker intents with exact propensities and an L/P placebo in one fleet.
First pilot r1 (60 min): a null, see FAILED (credit spread over 2-tick segments; vague-intent rewards; 2 min of plank).
EVENING: the thinker now names concrete destinations and is told to practise what keeps failing (commit cd5aa99); judge
v3.2 admitted on two held-out audits (settled precision 75/77, failure accuracy 371/377, 87 positives; 10 "at the foot /
beside" positives unsettleable). Run 2 (1 s credit windows, neutral continue, window critic) stopped at 20 updates on its
preregistered flat-policy kill (L moved as little as P). R4 (runs/vrl/design/R4.md, Astra): exact off-policy evaluation on
4,173 judged attempts says re-weighting the hands' pick/keep choices changes verified success by +-1-2 points, inside
noise, except a slight gain from trusting the native planner more; option firing time, maneuver delay and the thinker's
repeats carry no signal either (Fable, LOG 21:15). Exposure to the hard spots is tiny (run2: 42 s of plank across the
fleet). 10-19 morning (owner: "RL need dense learning signal", "NO CHEATING" = never place Mario anywhere), offline only:
the dense signal that exists is the next visual consequence of a controller prefix (36,000 transitions/body-hour):
Study replay with randomized rows vs a permuted-action control adds +0.07 nats of within-state motion information on a
held-out run (F0 already ~1 nat; Fable 08:00), a 1 s visual-successor critic +0.29 nats (Astra R5); the earlier "Study
got worse" probe used mismatched targets (retracted). No signal at the hazards: Study's support label counts a fall into a
dry trench as dry, randomized hazard prefixes are ~5-15 per body-hour, and 15 s imagination is no better than an
action-blind model. runs/vrl/design/R5.md: the missing ingredient is consequence data at the hard spots, gathered in
natural play (no restores); 200 randomized hazard prefixes would take 13-37 body-hours at today's exposure. Meter 32%.

2026-10-18 (owner: "95% of a $200 Codex plan and NO star: we are hyper-optimizing scaffolding, the agent is not learning;
RL is the missing ingredient, not off-the-shelf; work as ONE research team with Fable 5.1 and GPT-6 Astra"). A research
team (3 Fable 5.1 + 2 GPT-6 Astra via `codex exec`, Opus coordinating) was formed; everything is under runs/rl/ (untracked):
BRIEF.md (mission, rules, facts), memos/ (round 1 study, round 2 working session: 13 memos), LOG.md, design/DESIGN.md (the
joint design of record: decision record D1-D10), design/INTERFACES.md (+ INTERFACE_CHANGES.md), build/<component>/ (built,
independently verified and fixed: policy = belief/proposal/selector/V on Dyn with exact selection likelihoods and the
attempt-level learner; harness = TaskFleet/ledger/store columns/transition detector; verifier = temporal evidence +
admission; eval_contract = real-time driver/validator; eval_score = curves/sheets/funnel/constants ledger). Key measured
facts: the local Qwen cannot verify outcomes (course entry 84.8%, plank 49.3%, rim 90.3% precision); Luna can (98.2% /
75.0% / 100% on the same sealed sets, 507 calls); the live screen-side transition detector caught 57/57 fades, 9/9 course
entries; groups are optional (a state critic removes 12.7-18% of outcome variance, natural groups 0-5.7%); thinker off, the
agent has ~0 supply past course entry, so the first curve is family A (re-enter the course) on the lock-step fleet.
DeepSeek-V4.1's lesson adopted: standard algorithms, the verifiable task pipeline is the product. The team used ~2% of a
Codex week. Next gates: E1 integration smoke -> G0 (thinker-off supply + natural-rate admission audit of family A) -> R1
(first controlled learning curve) or R1' (teacher-in-the-loop RL with Luna/Qwen candidates, evaluated thinker off).
Morning 2026-10-18 results: E1 integration passed (exact selection likelihoods, 0 set mismatches, bit-exact resume, real-time
2-body validation). G0 (runs/rl/exp/g0, thinker off, frozen prior + pointer head + search): 35 course entries = 1.51/body-hour vs 0
for both controls (old thinker-off 0.03); only 6/16 are first entries from a new game (3 bodies in 2-3 min), the rest painting-room
re-entries after deaths (RESULT.md). G0b (48 bodies, new seed): 169 entries, 32/48 bodies. Family A's two-evidence verifier (live
fade detector kind + Luna six-image verdict) ADMITTED on the pooled natural-rate audit: 204/204 precision (lower 0.979), recall
0.877, 0 false positives, 38 bodies, 986 sheets reviewed blind (record pooled-7827c2f2feb7b5d6ec10a179). Luna alone would have paid
7 act-select->course-start fades; the detector kind stopped them. R1 (runs/rl/exp/r1, PREREG.md) started 09:11: the first run in
the project where verified outcomes train the policy (L, 24 envs) against a placebo lineage (P, 24 envs, outcomes permuted), 30-min
cycles to 1,000 resolved course attempts or 4 GPU-hours (operator.sh), then frozen-checkpoint cells on the real-time adapter
(C0/250/500/1000 x L/P/F, thinker off). Codex use so far today ~3% of a week.

NIGHT 2026-10-17 (20:30): ZERO stars. Where bodies stop, measured (runs/hands/understand2/*, five analysts + a critic who
re-ran every claim; telemetry for scoring only): the gate to every Bob-omb Battlefield star is the wooden plank bridge.
f3: 87 bridge attempts, 15 crossed, 49 fell off the side; f4: 17 crossed, 34 fell. Of ~76 real plank falls in f1+f3, our
own forced experiment chunks caused 19 (a forced chunk triples the 1 s walk-off hazard: f1 0.36 vs 0.13, f3 0.35 vs 0.20,
f4 0.41 vs 0.14, holds with the danger flag off), Goomba knockback 15, off-plank steps 17, thinker-allowed jumps 9. Of 53
bridge-top visits 47-49 end back on the low field; fence jumps cross 25/35 when Mario already moves toward the fence vs
3/28 away. The ditch lift: 133 top rides, 35 get-offs (51% from the east edge vs 13% elsewhere; often no goal in the 0.6 s
at the top). The Chomp post: 6 bodies ever within 300 units, one 1-tick stand on top (f3 b11), 0 ground pounds within
1,321 units in any run. Two wiring defects, fixed in 07a534b: a go answer's 1-tick "then" replaced the thinker's A-then-Z
program (f3 b11 on the stake top), and Z exists on dry ground only inside thinker programs (the then-program on arrival is
now the pound's channel). Results tonight: the 10 Hz step student made no difference in play (f4 within-run A/B at 60
game-min: falls 162 vs 164 per course-hour, CI [-26, 23]); a ledge-fall sense from P(stand) failed its forced-row gate on the
plank (FAILED; the foot head's airborne class is right 45% of the time); hops fired at once fail (randomized delay: 2-3% vs
10-17% after 10-15 ticks in f3 AND f4; they leave at running speed, 25% while airborne) -> the maneuver bandit
(`--bandit`, Thompson over hop delay / hold / run-up, lifetime counts runs/hands/bandit/life.json seeded from f3).
f5 (20:27-22:57, runs/hands/f5/PREREG.md + amendment): eps 0.03 without the danger boost -> bridge crossings 47% of
attempts (103 vs 116 falls; f4 33%, f3 17%), every body crossed; castle entry slow (10 thinker failures in the first 5 min,
bodies in the course at 4-74 min) so Chomp-zone time stayed low (384 ticks); 0 pounds, 0 stars, 56 deaths. The bandit gave
nothing (FAILED) and was removed. A design panel (runs/hands/panel/panel.json: model-based descent forecast, maneuvers as
options, fast perception) and its judge found the real blocker for the post: in fast mode a go's then-program fired only on
the grounder's done (0 of 191 post intents in f5), because the grounder's step replaces the go point. Fixed by ARMED
OPTIONS (commit 7c36335, `--options 0.5,0.25,0.25`): ready (the step prompt also asks whether Mario is at the spot where
the thinker's expected move begins) / uniform (random tick, yoked) / current, all logged; reviewed by three critics and
run end to end on CPU. Of 21 Chomp-zone arrivals 18 came up the lift, 3 over the bridge.
STOPPED at 23:00 on budget: the Codex weekly window is at 95% (resets 2026-10-24 15:40; the account has paid credits).
12-body fleets burn ~10% of the weekly window per hour. Ready to run when the owner decides:
1. p1, the post diagnostic (diagnostic only: diag binary, 12 bodies placed 300-500 units from the stake, options on, 45
   game-min): `~/venvs/gpu/bin/python runs/hands/options/post_diag.py` (pre-registered in runs/hands/options/PREREG_p1.md;
   dry-tested on CPU with runs/hands/options/dry_post.py). ~8% of a weekly window.
2. If it passes: f6, natural play = f5's command + `--options 0.8,0.2,0` (kill at 40 min as f5).
Also open: grounder prompts say "Mario" (the brief's avatar field is unused: needed for other games); lift dismount
position; Goombas on the plank; a timing head conditioned on state.

EVENING 2026-10-17 (after the owner's question "why can't it just play?"): the answer was that nothing turned outcomes into
better decisions and the 10 Hz hands could not see the screen; understanding ran at 0.1 Hz. The FAST STEP LOOP (commit
7f1d578, `--fast 2`) puts the local VLM's eyes into the fast loop: Qwen3.6 on the PRO 5000 answers each body's next step as
soon as its previous answer lands (~0.5 s at 12 bodies, ~1.3-2.4 decisions/s per body): a point on safe ground ~2 s ahead
toward the thinker's intent, a jump flag and done; the planner executes at 10 Hz between. f1 vs m7 at 55 game-min (same
everything else): 11/12 vs 5/12 bodies in Bob-omb Battlefield (8 by 12.5 min), 365 vs 171 course body-min, water 5.8% vs 35%,
Chain Chomp zone 158 vs 4 ticks; hits and deaths per course-hour equal; no climb (max y ~1,500). Body 10 reached the stake
and was bitten off it into the trench (runs/hands/f1/sheet_b10_stake.jpg). PASS (3 of 4 pre-registered criteria).
- RL: a step-level RL design (Q over step cells, teacher-anchored) was reviewed by three critics and DROPPED before any code
  (runs/hands/rl_design.md): a step lives ~5 ticks so it does not own its outcome, perturbations sit inside the VLM's own
  jitter, forced-row gates for landing and water exit already failed, hits are scene-determined at matched danger, labels
  are weak, harm-only objectives turn timid. RL goes where the decision sets the outcome: a MANEUVER BANDIT (randomized,
  logged firing delay of jumps/hops/pounds; success = the grounder sees Mario at the intended place at +2 s and +10 s;
  learn P(success | state, delay) on those rows only). Data collection is in the tree (commit 6949e48).
- Thinker memory: an attempt ledger (tries / reached / gave up / replaced / hurt per intent) shown at every decision and
  reflection (f1 sent 184 lift intents in the course while its notebook said the lift loops back to the trench).
- Students: a 10 Hz aim head distilled from the 1 Hz grounder reaches 23 px of it at 50k labels (improving ~3 px per
  doubling; shuffled phrase 2.5x worse); a step student on the fast loop's answers is being trained (runs/hands/student).
- Running: f2 (f1 + ledger + maneuver experiments) from 18:08 for 150 min; read runs/hands/f2 first.

AFTERNOON 2026-10-17 (session "hands and latency"; evidence runs/hands/understand/*.md; designs, A/Bs and verdicts under
runs/hands/; FAILED.md has every verdict and, new, "The rule these entries teach"). Read this, then FAILED.md's rule.
- The night's diagnosis: bodies stood still 72% of ticks (65% waiting for the thinker); deaths standing = base rate; the
  lift took 26% of body-time; the thinker never aimed at the cheapest star.
- Thinker side, built and working (commits e010a5a..17c8fb6): Sol FAST (effort low, short baseInstructions, compact schema;
  ~5.5 s); a local grounder (Qwen3.6 on the PRO 5000; local VLMs point in RELATIVE 0-1000 coordinates) that re-finds the
  thinker's intents on fresh frames ~1 Hz and walks a queue of up to 3 intents per answer (wait share 65% -> 17-20%);
  OBJECTIVES + per-body assignment at reflections (the thinker now sends bodies to the Chain Chomp star by itself); thinker
  lanes (`--lanes gpt-6.1-sol,gpt-6-astra`, `--inflight 4` per lane: the account answers only ~5-7 concurrent turns PER
  MODEL; bursts above that hang every call for ~30 min); hits reported to the thinker.
- System 1 (the owner's direction at 14:00: the VLM will never be real time; improve the system that acts while it thinks):
  WORKED: the planner may press A/B/Z while afloat (`--afloat A,B,Z`; thinker off water 50% -> 6%, castle 4/8 -> 8/8);
  planner hysteresis (`--keep 8`; the hands had dithered 11-15 stick changes per 3 s since at least 10-16, blending plans;
  now 5, arrivals equal, water/deaths lower n.s.); GPU chunk sampling; a damage sense (`couch/agent/sense.py`: whole-frame
  hit detector distilled from Qwen labels of own frames, precision 0.83 / recall 0.73 vs telemetry; scene danger AUC 0.91).
  FAILED (all for one reason, see FAILED's rule): support/dry cost (hand-set and priced), hindsight harm map, TD safety
  value, jump timing, and earlier time-to-goal: heads trained on logged play know the scene, not the choice.
  BUILT for the fix: forced experiments (`--eps`, x5 in dangerous scenes) and random firing delays (`--jitter`), logged in
  <run>/experiments.jsonl; runs/hands/cf/train.py trains and gates on held-out FORCED rows (within-state test: executed
  chunk vs the state's mean over 64 random chunks). Verdict (runs/hands/cf2): water ENTRY is ranked by the live Study
  Dyn's P(dry) on forced rows (see FAILED's amendment; my first reading leaked); exits and landings are not.
- Runs: m1-m4 collapsed on the concurrency limit; m5 43% water; q1 Qwen as player 0/8 (FAILED); m6 (lanes, afloat): 7/12 in
  the course in 70 min, one body in the Chomp area, 49 hits per course-hour, water 35%, 0 pounds; m7 (+hysteresis, sense,
  experiments) from 15:47 for 4 h: read runs/hands/m7 and its score (tools/score.py) first; x2 thinker-off experiment fleet.
- Next, in order: (1) more forced data, then train the dry channel and a categorical landing head on forced rows and A/B
  them thinker-off and thinker-on (gate: within-state gap on held-out forced rows); (2) a horizon beyond 2 s for water exits
  and edge falls (K=40 labels, or a value trained by TD on forced rows only); (3) the 10 Hz aim head (runs/hands/aim, distilled
  from the grounder's logged answers) once it passes its gate, so the VLM leaves the inner loop; (4) the castle moat and
  the BoB trench are where bodies lose most time; the Chomp stake has not been reached alive yet.
- Tools: runs/hands/tools/{score.py, sheet.py, ab.py, keep.py, probe_sol.py}; runs/hands/cf/train.py.

MORNING 2026-10-17 (the night of 10-16/17, owner away 21:20-05:20 with full authorization, goal "multiple stars, no
cheating"): ZERO stars. The record of the night is the paragraphs below; the verdict in one place:
- What ran: the couch player (System 2 plays, its own notebook, controller as hands) in fleets couch4..couch17; the last
  two, `couch16` (249 min) and `couch17` (214 min), 8 gpt-6.1-sol bodies each, 16,433 thinker calls at p50 8 s, Codex
  weekly 27% after one reset credit. Every one of the 16 bodies entered Bob-omb Battlefield by minute 30-34 and spent
  70-93% of its time inside; every body died at least once (bob-ombs, the Chain Chomp, boulders at the trench exits,
  falls) and re-entered on its own through the castle, the painting room, the star-select screen and the dialogs; two
  bodies reached the Chain Chomp area; none reached the mountain trail, the summit or the King. The thinker's answers
  were about the rotating lift in the trench 4,271 times of 16,433 (it never boarded it reliably), the bridge, the
  trench, the cannon clearing and the pale slope; "summit" 173 times, "king" 253 times (plans, not sightings).
- What the agent does now that it did not at 21:00: reaches the course with 8 of 8 bodies in 30 min (3 of 8 at 86 min
  in couch1), comes back from a death by itself, writes a correct map of the castle grounds, the lobby, the painting
  room and the lower battlefield in its notebook (891 and 853 words, 405 and 466 notes), carries the game's own hint
  (the pink Bob-omb: cross the bridge, go left up the path) as its plan, uses then-programs on arrival and cycles for
  strokes, reaches 88% of the targets it sets.
- Fixed tonight (this session, commits 215343f, 019ef60, 501af15, b5fca6d, 8585eca; sessions 6cb645e, ab05a3d/eff08b7,
  dce7e47): program asks timed into the program, stale targets dropped or edge-walked, the thinker's `use` list masks
  the planner's buttons, no random pad at the tick a walk ends, braking planner, arrival when blocked or afloat,
  painting-entry programs honoured, integer `cycles`, outcome reports accumulate, hung calls re-asked, no crash at the
  ladder's end, camera cuts (token change then a stable view) drop targets and stale answers, grabbing with B and
  dialog A named to the thinker, never idle beside an enemy, 60 s per-call timeout with turn/interrupt, `--model` /
  `--reflector` / `--effort`; the end-game diagnostic harness (WARP/SETPOS diag binary, `runs/motor/worth/diag`).
- Detours that cost the night: the client-side "abandon after 30 s" spiral (22:06-23:05) and the Sol throttle that
  followed it (23:00-01:18, Sol unusable at any concurrency); Luna as the player (no sense of place: 0-1 of 8 bodies in
  the course in an hour); local VLMs failed the player gate. About 2.5 h of the 8 ran without a working Sol fleet.
- What blocks the first star, as the films show it: (1) precise platforming is open-loop: boarding the rotating lift
  takes a timed jump the thinker can only attempt blind with 8 s between looks, so bodies spent hours at it; (2) the
  hands avoid nothing, so bob-ombs, the Chomp and boulders wear a body down to a death every 20-30 min and the climb
  restarts from the painting; (3) the thinker finds the trail only by mapping dead ends at 8 s per decision, and 4 h was
  not enough for the lower level; (4) the summit fight (grab from behind with B, three throws) was never reached, and
  the diagnostic showed the loop losing bodies off the arena rim before the fixes.
- Distance to the bar: unchanged in kind. The thinker-as-player loop works as an agent (it maps, plans, re-enters,
  learns the controls) but it is bounded by its decision latency and by hands that have no learned value: nothing in
  the loop gets a timed jump or a hazard right by itself, and no number tonight rose with compute except the map.
- Next: (a) closed-loop precise maneuvers: an ask the tick a body arrives next to the thing (no calm wait), programs
  that stop on a visible outcome, and practice of a maneuver the thinker names (board the lift) with the controller's
  own attempts scored by the thinker; (b) a hazard value from the store's deaths (278k rows of course play with
  telemetry deaths for scoring only) so the planner's chunks avoid bob-ombs, the Chomp and rims; (c) the notebook as a
  map: kept frames tied to places and the plan's next waypoint chosen among them; (d) keep Sol at 8-9 concurrent per
  fleet and never re-ask a call that is still running server-side.
Data: `runs/motor/worth/couch16` (41 GB) and `couch17` (35 GB) stores and films, their notebooks, `diag/` (sheets,
telemetry), earlier couch* runs (couch4, couch6-15: purge after reading); night1's 61 GB store is still there.

Owner's decision 2026-10-16 evening (AGENTS.md): the agent learns a new game like a person on a couch; System 2 is the
PLAYER and may keep its own written memory; priors are wanted. Built and launched the same night: the couch player
(`couch/agent/player.py`: `Player`, `Notebook`, prompts `PLAY` / `REFLECT`, the JSON schema; `motor.Program` runs button
programs; `play.drive` takes "go (then program)", "program" and "edge" answers; `scripts/drive.py --point 1 --notebook`).
gpt-6.1-sol (Codex) watches 4 frames per body (15, 10, 5, 0 s ago), says what happened against its last expectation,
decides a pixel target with an optional button program on arrival, an immediate program (up to 8 steps of stick, tilt,
buttons, ticks), or an off-screen edge; writes a note when it learns something durable and may keep the frame; every 10
min a reflect call rewrites the shared notebook (MAP, CONTROLS, OBJECTIVE AND PLAN, WORKED, FAILED, OPEN QUESTIONS) and
prunes kept frames. Model ladder: gpt-6.1-sol until the Codex weekly budget reaches `--weekly` (95%), then gpt-6-luna
until 99%, then the distilled reflex pointer (`motor.Head`, instant, no budget), per body also after three failed
answers; the thinker is told when a body ran on the reflex. The notebook persists under `<run>/notebook` and continues across runs with `--notebook`; the
controller's skill persists in `dyn.pt` and the store. Smoke (2 envs, 6 min): 37 calls, 0 failed, p50 6.8 s; first
note at 2.5 min ("the sandy clearing connects to the castle's front lawn by following its wall to the right", frame
kept) and a first notebook. A 52-agent adversarial review of the loop found 40 defects before launch; the crash and
logic ones were fixed (robust answer handling, targets no longer dropped while the thinker thinks, START reachable so a
game over does not strand a body, asks timed to land as an instruction ends and only when the camera is calm, 10 s edge
walks, then-programs at a near timeout, controller outcomes reported back to the thinker, film pieces every 15 min,
kept frames that survive reflections). The overnight run is `runs/motor/worth/couch1` (8 envs, real time 10 Hz, from
19:25 CDT 2026-10-16 for 9 h; `runs/motor/worth/couch.sh`; Codex budget cap 95%, read 66-67% at launch). Read its
notebook (`couch1/notebook/notebook.md`, `notes.jsonl`, `places/`), `route.json` (telemetry stars and
death-free stage, scoring only), `s2_raw.jsonl` and the films before believing anything. couch1 at 86 min (owner's
check): 0 stars, 3 of 8 bodies in Bob-omb Battlefield climbing toward the summit star the thinker chose, 5 on the
grounds mostly swimming the moat; 66 notes, 8 reflections; budget 67 -> 72% in 81 min; 434 of 935 targets placed on
stale frames. Stopped cleanly at 20:51 CDT and restarted as `couch2` with the same notebook and couch1's `dyn.pt`
(160k Study steps) plus the model ladder. couch2's first 23 min (contact sheets of bodies 1 and 7, `s2_raw.jsonl`) showed
two interface defects: the next program was asked for 1-2 ticks after a program started, so every program decision was
made on frames from before the previous program had any effect and bodies idled 3-5 s in the water between programs; and
86 of 216 go targets were placed from stale frames and the fallback walked Mario to the raw pixel in a changed view,
straight into the moat (7 of 8 bodies in the moat at minute 15; body 1 climbed out six times in 15 min and walked back in).
Fixed 21:15 CDT (`couch3`) and 21:25 CDT (`couch4`; same notebook, `dyn.pt` carried forward from couch2's 45.6k Study
steps, until about 06:25 CDT 2026-10-17): a program may `repeat` (cycle until the next answer lands, at most 30 s); the
thinker is asked 3 s into any program and `lat` ticks (its measured median latency) before a go instruction ends; a go or
edge answer clears a running program; a target whose carried point left the screen becomes a 10 s edge walk toward that
side; a target whose points were lost is dropped and reported so the thinker decides again from fresh frames; the thinker
names the buttons the hands may use on the way to a point (`use`, normally none), so the planner's candidate chunks carry
no random camera, punch or pound presses during a walk (couch2 films: C_LEFT/C_RIGHT on 4% of ticks, B and Z on 3%, the
thinker's `reach` had been ignored). The owner left at 21:20 CDT for 8 h with full authorization and one goal: stars
without cheating. Those fixes changed the game: at minute 41 couch4 had 7 of 8 bodies inside Bob-omb Battlefield (one at
the Chain Chomp), against 3 of 8 after 86 min in couch1. A second Sol fleet `couch5` (own notebook copy, seed 6105) ran
from 21:32; the Codex weekly budget (78% at 22:00) is covered by the account's three free full-reset credits
(`account/rateLimitResetCredit/consume`), to be consumed when it passes 90%. A 42-agent adversarial review of the loop
(six lenses, every finding refuted or confirmed by a second agent) confirmed 23 defects; the ones that matter for stars
were fixed at 22:00 (commit 019ef60): the tick a walk ends sent one random full-tilt chunk pad (33% with a button) at the
chosen spot; the planner never braked (candidates 89% full tilt, cost only at ticks 5/10/20), so momentum carried Mario
past bank-side targets; arrival needed the foot head's "standing" class within 12 px, so a body blocked by an object or
afloat never arrived and its then-program waited for the 20 s timeout; a go whose arrival program was written in
`program` instead of `then` lost it silently (19 of 321 couch4 gos, the painting and door entries among them); a hung
thinker call parked a body for the 120 s timeout plus a 100-tick backoff; the budget ladder past its last model raised
an IndexError that would have killed the run; outcome reports overwrote each other; the notebook was capped at 450 words;
every restart idled each body 15 s for a full frame ring. couch5 was restarted on that code as `couch6` at 22:06 (same
notebook and checkpoint; couch4 kept running unchanged as the control). A local-VLM thinker (Qwen3.6-35B-A3B-FP8 and
Gemma-4-26B on the PRO 5000 through vLLM) failed the player gate (FAILED.md); the effort knob (`scripts/drive.py
--effort`) exists but is untested. An end-game diagnostic (`runs/motor/worth/diag/summit.py`: bodies warped into the
course by the bridge's WARP command, a throwaway notebook copy, never merged) measures the summit fight and the after-star
flow; its findings go into the loop, never into the agent's notebook. Its three runs (summit path, course entrance,
plateau beside the King; 4 bodies x 15-20 min each; `runs/motor/worth/diag/*/summary.json`, sheets, films) gave 0 stars,
0 grabs: on entering the arena the camera cuts (yaw jumps 120-150 degrees in a tick) while the carried target keeps its
screen position, so every body walked to what was now the rim and fell; a body idles 8 s per decision, and the King
grabbed one after 4.5 s idle beside him; the thinker read the King's own dialog ("pick him up from behind and throw him")
but never pressed B (2 of 212 answers mention grabbing; the prompt's then-examples never named it); after a death nobody
climbed back within 17 min (the field's bob-ombs and boulders kill bodies that stand waiting). Fixed 22:58 (commit
501af15): camera cuts are detected in the agent's own tokens (per-tick cosine change of the PCA tokens > 0.35, about 2
per body-hour on couch4's store) and drop the held target and any answer decided on the old view, with a report and a
fresh ask; a free body is asked after at most 2 s even if the camera has not settled; the prompt names grabbing and
throwing with B and pressing A at a dialog among then-programs and says never to leave a body waiting beside an enemy,
on a ledge or in water. The Codex weekly meter was reset from 85% to 0% at 22:58 with one of the three credits (two
left). couch4 (100 min, 8 of 8 bodies in the course at some point, 8 deaths, 0 stars) was stopped at 23:01 and restarted
as `couch7` on that code with the thinker at effort "low" (latency test against couch6 at "medium"; same notebook
couch1/notebook, couch4's `dyn.pt`). That restart exposed an incident of my own making: the review's "abandon a pending
call after 30 s and re-ask" (019ef60) re-asked while the old turn kept running on the server, and with pools of 2*envs+1
the in-flight turns compounded (couch6 p50 7 -> 14 s, p90 14 -> 56 s, failures +8 per min; couch7 the same from its
first minute). Fixed at 23:05 (b5fca6d): no client-side abandon; play calls carry a 60 s timeout that interrupts the
server turn; a timed-out body is re-asked at once with no backoff, no tier demotion and no restart streak; pools back to
envs+1. Both fleets restarted at 23:06 as `couch8` (couch6's notebook and `dyn.pt`, effort medium) and `couch9` (couch1's
notebook, couch7's `dyn.pt`, effort low). Those two ran at p50 30-50 s per call from their first minute: a probe with the
fleets stopped showed gpt-6.1-sol on this account answering 4 concurrent trivial calls in 2.3 s but 8 concurrent in 40 s
with 2 of 8 answered (6 of 8 at effort medium), while gpt-6-luna answered 8 concurrent in 1.8 s at either effort; earlier
in the evening Sol had taken 18 concurrent at 7 s, so the Sol lane changed after the reset credit. Switched at 23:28
(8585eca): Luna plays, Sol rewrites the notebook at reflections (`--model`, `--reflector`); the cut detector now needs
one big token change followed by a stable view (the two real arena cuts in the diagnostic films measure 0.46 and 0.49,
camera swings give runs of 0.37-0.45, and the one-tick rule had fired 41 times in 16 min on couch8). Fleets `couch10`
(couch5's notebook lineage, couch8's `dyn.pt`) and `couch11` (couch1's notebook lineage, couch9's `dyn.pt`), 8 bodies
each, p50 5.4 s per call with 4 frames. At minute 17 Luna had 0 of 8 (couch10) and 1 of 8 (couch11) bodies in the course
against Sol's 5 of 8 at minute 14 (couch4); the films show Luna's bodies wandering the lawn without heading for the
castle (FAILED.md's "Luna no global direction", again). A 3-body Sol fleet (`couch12`, 23:48) timed out at 60 s on 17
of its first 30 calls, so Sol is unusable on this account tonight at any concurrency. couch11 and couch12 were stopped;
`couch13` (8 bodies, Luna at effort high, a snapshot of couch1's notebook) runs beside couch10 (Luna medium) as the
effort A/B; Sol is re-probed at every check and gets a fleet back the moment 4 concurrent calls answer in under 10 s.
At 00:30 Sol still answered none of 4 concurrent trivial calls; couch10 (Luna medium, 62 min) never entered the course
(4 bodies reached the castle, 4 deaths) and Luna called bodies on the castle lawn "Battlefield field"; couch13 (Luna
high, 32 min) had 1 body in Bob-omb Battlefield and 1 in the painting room. couch10 was restarted as `couch15` at effort
xhigh (its notebook lineage couch5/notebook) beside couch13 at high. At 01:18 Sol answered 4 and then 8 concurrent
trivial calls in 2.5 s (recovered after about 2.5 h; the collapse looks like an account-level throttle that followed the
22:06-23:00 burst of abandoned turns); `couch16` (8 Sol bodies, fresh snapshot of couch1's notebook, couch13's `dyn.pt`)
started at 01:21 and couch15 was stopped (at matched minutes xhigh equalled high: 1 body in the course, 2 at the castle,
at twice the latency); couch13 (Luna high; 2 bodies in the course, 7 deaths at 80 min) keeps running beside it. Read
`couch16` and `couch17` first: `route.json`. At 01:52 couch16 had 8 of 8 bodies in the course by minute 30 (couch4: 7
of 8 at 41) at p50 7.7 s with 1 failed call in 1,208, so couch13 (Luna; 4 of 8 in the course after 114 min) was stopped
and a second Sol fleet `couch17` (couch5's notebook lineage) started at 01:55. At 02:45 both fleets were healthy (p50
7.5 s, 36 calls/min each, no throttle at 16 Sol bodies), all 16 bodies spent 60-90% of their time inside Bob-omb
Battlefield, and the films showed them working the lower level (the trench lifts, the cannon area, the pale slope at the
mountain base, the barred gate) and dying of attrition to bob-ombs and the Chomp before finding the trail up; the
notebook lists the dead ends it confirmed. No loop defect visible; nothing changed. At 03:40 (couch16 141 min, couch17
107 min) the same: no star, no body at the Chomp area in the last hour, the rotating lift in 120 of couch16's last 200
answers; the notebooks now carry the pink Bob-omb's own hint (cross the bridge, go left up the path past the cannon and
the Chomp) as the plan and a FAILED list of the lower level's dead ends; Codex weekly 16%. At 04:40 (200 and 167 min):
no star, one couch17 body at the Chomp area in the last hour, couch16 still on the lift (91 of its last 200 answers);
p50 8 s, 8 deaths per fleet, Codex weekly 23%.
(telemetry stars and death-free stage, scoring only), `s2_raw.jsonl`, the notebook and the films before believing
anything; `runs/motor/worth/watch.py <run>` is the health report the overnight watcher session (Sonnet) logs to
`<run>/WATCH.md` every 20 min, with alerts in `<run>/ALERT.md`. The earlier plan below
(time-to-goal as planner cost) failed its gate the same evening and stays as the record.

The owner's verdict tonight: the tree as of ce82d6e cannot take 120 stars at any compute. A panel (three blind designs,
four adversarial reviews, a synthesis, and gpt-6.1-sol through Codex; files in the session scratchpad `panel/`) agreed on
the blockers (next section) and on ONE object to build: a goal-conditioned time-to-goal on the controls model's own
latent, scored on the planner's candidate chunks, learned by hindsight from everything the agent ever played. It is in
the tree (`motor.Dyn.psi/far/reach/rollout`, `motor.Store`, `motor.Study`, `play.drive` frame goals, `scripts/drive.py
--store --study`). Offline it learns time between frames (gate a passed); as a planner cost it is still directionless
at the 2 s scale (the diagnostic below); the first closed-loop return gate (G2) is the number to read first:
`runs/motor/worth/g2_a1/summary.json` (fit A) and, if it exists, `g2_c1` (fit C with goal matching). Then work the open
problems in order. Run: `~/venvs/gpu/bin/python scripts/drive.py --run runs/<new> --envs 24 --hz 0 --point 0 --head
runs/motor/propose/head_final.pt --store 1 --study 1 --study-dev cuda:1 --dyn runs/motor/worth/reachB.pt` (thinker off,
records every tick and trains the controls model from the whole store on the second 4090; the fleet renders on GPU 0,
move it with `gpus` in scripts/drive.py when the PRO 5000 is free). Always a new run name and seed.

## Distance to the bar (2026-10-21; the 10-16 list is in git at a18fdb8)
1. No positive outcome sensed at a usable rate: DEALT 0 in 133 course-h; milestones only through a judge capped at 10 calls/min
   (32/709 confirms). A value priced on harm alone is timid (proof run V vs W).
2. Supply at hard spots: 0.2-0.4 approaches per course-hour at the first stake, 0 s on top; re-entry after a death 5-6 min; the
   game's restart (B1) did not help.
3. Precise timed chains: proposals learned search efficiency, not timing (0.49 = twin); the combined cost is at chance vs its
   twin; hz_hit2 predicts danger from the state, not the chunk (not inverted, O4); imagination ranks real outcomes (0.70)
   but has not yet trained chains over several rounds.
4. Opponent model: no hit horizon conditioned on the opponent passes; no memory carries the opponent (every predictor = its
   2-frame twin; evening entry); the boss test (King Bob-omb) has not been run.
5. Hand-set pieces that stay as written with more compute: hold/cadence/eps knobs, the Luna cap, the price rule, admission bars,
   and the thinker's stake programs (bootstraps).
6. Measured at one spot of one course; generalisation across regions and to remapped controls on the playing lineage is the
   morning evaluation.
Closed since 10-16: deaths are episode boundaries (sensed 1.0 / 0.95+); experience accumulates in the lifetime store and one
resumed lineage; values beyond 2 s exist and rank chunks for death and hit; remap adaptation is kept in the playing lineage.

## The architecture in the tree (changes tonight in bold)
- Experiments (`motor.Chunks`), heads `Foot` / `Flow` on DINOv3 PCA-64 tokens, online hindsight labels (`motor.Labels`,
  the foot 1-20 ticks ahead carried back into frame t by `Flow`), System 2 pointing (`review.Pointer`), the distilled
  pointer (`motor.Head`, `Proposer`): unchanged (described at ce82d6e).
- **Controls model with a goal (`motor.Dyn`)**: `init(tok3, prev, foot3, tokg, footg)` now also sees `match()`: where the
  goal frame's tokens (and the 3x3 cells around its foot) match on the current screen; `goal(tok3, foot3)` encodes the goal
  frame to 256-d; `reach(h, psi)` gives log-spaced horizon bins (10..2560 ticks + never) from any GRU state h, so
  `rollout(..., psi, tokg, footg)` returns, per candidate chunk, the cost min_j (j + E[ticks]) with never = 2 x 2560.
  `Planner` uses that cost for frame goals and the pixel cost for System 2 pixels. `drive` accepts `("frame", tok3_g,
  foot3_g, limit)` answers and judges arrival when the predicted time is under 1 s for 3 ticks.
- **Lifetime store (`motor.Store`)**: append-only env-major files under `<run>/store/` (tok int8 15x20x64, foot, pad, the
  finished waypoint labels y at k 5/10/15/20, flag = fleet reset, HUD counters, tick), one row per env-tick at 10 Hz,
  19.2 KB per row (24 envs x 8 h = 133 GB; 3.2 TB free; purge after the verdict). Written from `Labels`' ring with a
  21-tick delay so each row carries its own labels; reopened by `--resume`.
- **Study (`motor.Study`)**: learner thread on another GPU training `Dyn` from the store: the pixel loss on the stored
  labels plus the time-to-goal loss on hindsight pairs (anchor t, goal t+k, k log-uniform 1..2560 ticks, within the same
  fleet episode; labels max(k-j, 1) for every GRU step j along the logged pads); syncs weights to the play copy every 100
  steps; `deaths=False` until a trustworthy death signal exists (then death-straddling pairs become "never").
- Lab (runs/motor/worth): `reach.py` offline trainer and gates, `diag.py` candidate-ranking diagnostic, `g2.py` return
  harness, `prep_*.py` data (tokens, foot, flow-carried labels, HUD reads for b1, b2, dv1-dv6), `g1.py` (the superseded
  tokens-only temporal distance + waypoint head).

## Measured tonight (held-out envs; telemetry scores only)
- Offline fit A (`reachA.pt`, 30k steps, b1+b2 envs 0-17 + dv1-dv5, no goal matching, no death labels): time-to-goal vs
  elapsed ticks Spearman 0.70 (b1), 0.65 (b2), 0.68 (dv6) against a DINO token-cosine baseline of 0.40 / 0.38 / 0.42
  and a label-permuted twin at 0.00; vs true 3D distance 0.39 / 0.35 (elapsed time itself 0.40 / 0.43); the logged
  20-pad chunk ranks in the lowest cost quartile of 255 random chunks 36% (b1) and 38% (b2) vs 30% with a wrong goal
  (chance 25%), and 58% vs 51% on directed play (dv6); pixel head 21-23 px vs 27-43 px for `f2_full` on the same
  flow-carried labels (no regression). The hazard gate is uninformative on random play: at matched 3D distance the true
  time to the goal is no longer from the water than from land (b_water_true_slower 0.44-0.49).
- Diagnostic (`diag.py`, fit A, b1 held-out, goals in view by telemetry projection): across 256 candidate chunks the time
  cost varies (CV 7-15%) but its rank agrees with the pixel cost toward the goal at Spearman 0.01-0.03 at every k
  (20-2000 ticks); predicted ticks fall along the logged pads at 72% of steps for k 20-60, 55% beyond. The learned cost
  knows scene-level time, not local direction: as a planner cost it is noise at 2 s. Fit C adds `match()` (goal tokens
  matched on the current screen) for exactly this; its diagnostic is in `diagC.log`.
- Smoke (4 envs, 5 min, fit A as both model arms): reach 9/23, same-model twin 7/23, random pixels 7/24, wrong own goal
  1/16, oracle pixel 17/23: too small to mean anything but the harness works and a wrong goal steers away.
- G2 return gate run 1 (`g2_a1`: 24 envs, 30 min, seed 7001, frozen fit A vs the permuted twin; goals = own frames 10-60 s
  old at 800-3,000 units, arms drawn per attempt within each env, arrival < 300 units within 60 s): crashed at tick 6,121
  on a harness bug (fixed) after 167 attempts: reach 12/36 (33%), permuted twin 13/34 (38%), random pixels 6/36 (17%),
  wrong own goal 7/26 (27%), oracle pixel 20/35 (57%). The time-cost planner equals its label-permuted twin: the goal
  is not used, as the diagnostic predicted.
- G2 run 2 (`g2_l1`: 24 envs, 30 wall-clock min, seed 7002, frozen fit L = fit A's recipe + goal matching + Lift, 1,042
  attempts, arms per attempt within env): Lift path (subgoal by the time metric over the last minute's frames, Lift pixel,
  pixel planner) 48/217 = 22%; time-cost planner 59/219 = 27%; wrong own goal through the Lift path 38/169 = 22%; random
  pixels 58/217 = 27%; oracle pixel of the goal 132/220 = 60%. Every learned arm is at the level of random pixels and of
  the wrong-goal control (env-bootstrap CIs all through 0: lift-wrongown [-0.11, +0.10], lift-random [-0.11, +0.02]).
  FAILED. The oracle arm shows the planner executes when told where to go; the learned "where" does not survive closed
  loop at 800-3,000 units. Offline, Lift is right for goals up to 2 s away (15-23 px on directed play vs 57-63 px wrong
  goal); which link of the chain fails in closed loop is measured in `g2_probe/probe.jsonl` (subgoal distance to now and
  to the goal, Lift error against the telemetry projection of the chosen subgoal).
- TV-only death detection (needed for blocker 3): the k1 HUD reader's lives digit gives precision 6% at a 3-tick
  agreement and about 50% at 30 ticks (recall about 50%); black frames mark 7 of 432k frames; token discontinuities
  follow 7 of 71 deaths; health reads never drop before a death. No usable death signal tonight (FAILED).
- Codex weekly budget read 63-66% all day; the route runs' 500 calls each did not move it visibly.

## Open problems, in order (each with its gate)
0. The probe (`g2_probe`, 12 envs, 2,320 probes on lift attempts) names both links: the time metric's subgoal is a ring
   frame a median 444 units from Mario (quartiles 113-1,168) and lies between him and the goal only 61% of the time (chance
   50%); on the chosen frame, Lift's pixel is 50 px off (p75 93) against its 15-23 px in-range error, close to "stay". So the
   metric has no resolution inside one scene and Lift is used beyond its 2 s label range. Fix in this order: give Lift
   labels beyond 2 s (chain the carried labels through intermediate frames, or train Lift on the pixel planner's own
   arrivals: when it reached a pixel, the frame it arrived at is a Lift label for every earlier frame of the approach),
   then test the chain with the oracle subgoal (telemetry picks the ring frame) to isolate the metric.
1. Direction at the 2 s scale. The planner needs a cost that ranks 2 s chunks toward a goal seconds to minutes away.
   Gate (diag.py): Spearman of the learned cost with the pixel cost toward an in-view goal > 0.3 over 256 chunks, and
   the logged chunk in the top quartile > 55% on directed play with a wrong-goal control near 25%. Candidates in order:
   goal matching on the current screen (fit C, built), a direct "where is the goal on my screen" head trained on the
   carried labels for k <= 20 and bootstrapped from it, hierarchical subgoals (a ring frame m minimising D(s,m) + D(m,g)
   with D(s,m) within a few seconds; search on the store, as in SoRB), a per-step consistency loss in linear ticks.
2. A trustworthy death and star signal from the screen: retrain the lives and star digits on System 2 labels of own
   frames (the owner's whole-frame rule), or classify respawn cuts with System 2 offline; score against telemetry only.
   Gate: precision and recall above 90% on b1/b2. Then `Study(deaths=True)` and the star frame as a goal.
3. G2 pooled over two seeds with the best cost: reach >= 40%, >= wrong-own-goal + 10 points with env-bootstrap CI > 0,
   >= 2x the permuted twin, within 10 points of the oracle pixel planner on in-view goals; deaths per attempt reported.
4. Accumulation: the overnight store-filling run (thinker off, Study on); frozen G2 with the 1 h / 4 h / 8 h `dyn.pt`
   against the offline fit, same seeds; the gate for "improves by itself" is a monotone gain with CI > 0.
5. System 2's pixel lifted to a frame goal (one cost for both legs), buttons through the same cost (the pound), the
   star counter as the only reward, Doom.
6. Earlier open problems (swimming target perception, practice design, courtyard and key-door traps) stand as at ce82d6e.

## Data, heads and scripts (runs/ is gitignored)
- `runs/motor/worth/night1/store` (54 GB, 24 envs x 2.25 h of head-driven play at 10 Hz, `motor.Store` layout) and `night1/dyn.pt`:
  the accumulation run stopped at 19:25 for the couch run; use for offline fits, then purge.
- `runs/motor/worth/`: `b1_y.npy`, `b2_y.npy`, `b2_foot.npy`, `dv{1-6}_tok.npy` + `_meta.npz` (foot, pad, first, y),
  `*_hud.npz` (reader outputs), `*_disc.npy`, fits `reachA.pt` / `reachB.pt` (100k steps) / `reachC.pt` (goal matching)
  / `reachShuf.pt` (permuted labels) with `.json` gate histories, `g1_b1.*` (tokens-only Worth), `g2_*` runs (films,
  attempts.jsonl, summary.json), `smoke_drive` (first store written by `drive`).
- `runs/motor/b1`, `b2` (SM64 experiments, 24 x 18,000 ticks, tokens in `replay-*/tok.npy`), `d1` (Doom experiments +
  PCA), `labels/` (track, me, foot, flow, dyn2), `water/`, `value/c2`, `point/`, `propose/` (distilled head, 2.9 GB of
  films per run r1-r4), route runs `rt3`, `dv1`-`dv6`, practice `l1`, `l2`, swim `c2`-`c8`.
- Lab scripts: `babble.py`, `dbabble.py`, `common.py`, `frames.py`, `f1.py`, `o0.py`, `reach.py`, `reach4.py`,
  `ledge.py`, `perc.py` import the lab copies `labels/{flow,dyn2,foot}/*.py`; `worth/*.py` import `couch.agent.motor`.
- CoTracker3 must be reinstalled (clone facebookresearch/co-tracker, record commit and checkpoint) before new tracks.
- `runs/k1/hud` (SM64 HUD reader), `runs/n5/start.pt` (SM64 token PCA), `runs/m1`, `m2`, `n1`-`n4` (legacy).

## Kept facts
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` breaks cuDNN on this box; do not set it.
- A pad first moves the frame two ticks later in both `fly` and `drive` (checked live: `runs/motor/check/timing.py`).
- Background learner threads must start after the encoder's CUDA graph is captured (about tick 50).
- Never `pgrep -f` in a waiter whose own command line contains the pattern; wait on PIDs or files.
- `test_close_sends_quit_and_releases` (SM64 adapter) is flaky, about 1 run in 6.
- The 10 GbE controller crashed twice on 2026-10-16; `sudo modprobe -r bnxt_en && sudo modprobe bnxt_en` restores the
  link. `/tmp` is wiped at boot: keep everything that matters under `runs/`.
- Disk: the legacy `replay.Replay` preallocates its whole `--cap` at launch (46 KB per env-tick) and reserved 623 GB per
  run; `motor.Store` grows as data arrives at 19.2 KB per env-tick. Purge every store after its verdict.
- A fit of `Dyn` on 23 GB of int8 tokens held on the PRO 5000 runs at about 110 steps per second (batch 256); the
  consequence test needs chunking on a 4090 (3.9 GB at 256 anchors x 256 chunks).
