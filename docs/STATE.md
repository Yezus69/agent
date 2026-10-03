# State (2026-10-02 evening CDT)

## c6 RESULT (2026-10-02 18:05 CDT): the run never reached the course; it tested nothing about the chain or the star
CAUSE (c7, measured 22:20): best_1546 cannot get from the castle grounds into Bob-omb Battlefield on its own. Every run that reached the course
had the frozen navigator r5a driving off-course (1a5eb3d: all of it; 4c356b7: half the lives, --base r5a --own 0.5); a548601 deleted --base
and c6 was the first run without it, and chain_strip has no step that pays for reaching the course. Frozen, thinker off, 12 envs, seed 92001,
9000-tick episodes, course = level 9 in telemetry: best_1546 alone 0/48 (c6 code, 5 buttons, chain_1527), 0/48 (full pad), 0/48 and 0/48
(c6's chain, either pad), 0/36 (m1's code f482f50, no base); best_1546 + base r5a own 0.5 on m1's code 16/27 (the 1546 eval's 28/44 was this);
r5a alone on c6's code 21/30 (median 250 s to the course). The full pad is a second, smaller fault: C_UP at bias -4 puts Mario in first-person
look mode 6-8% of ticks; it is not why the course was never reached (0/48 with 5 buttons too). The c6 hypothesis list below (pad, chain) was
wrong; I gave "neither" 5%. Looked at (pad5_old e01_00001): Mario swims the moat for minutes, drowns, enters the lobby, stands at the Bob-omb
painting for ~70 s and never jumps in. Next, the owner's call: any rerun must start from a policy that reaches the course frozen with the
thinker off (check it in 10 min before launching), either by putting the navigation back into the one network (distil r5a's off-course play
into the learner, or a chain whose first condition is reaching the course so PPO is paid for it) or by restoring the frozen base.
Stopped at ~5.3 h per arm on the owner's request (the session that launched it ran out of usage; its watcher died at 14:38). Telemetry
(scripts/score.py on eval_trace): arm a 96 episodes, arm b 114: Bob-omb Battlefield entered 0 times in either (castle 38/96, 43/114);
0 pounds, 0 releases, 0 stars; the sink clips paid 0; the last PPO update (315 min) had return 0, sil_n 0, gold_n 0, kl_on 0.002: no
signal ever reached the learner. The parent best_1546 frozen with the thinker off (runs/eval/off1546) entered the castle 36/44 and the course
28/44. Broken from the first episode (castle ~40% at every episode index), so a launch difference, not forgetting. Seen in the traces:
first-person look mode (ACT_FIRST_PERSON) 5.7% / 9.5% of ticks with 2,796 / 4,943 entries (parent 0) and 60-75% of ticks swimming in the moat.
Two launch differences from every run that reached the course: (1) --buttons dropped, so Policy.upgrade added C_UP and C_DOWN at btn.bias -4
(sigmoid 1.8% per tick + floor 0.002: C-Up about every 5 s); (2) chain_strip's first condition is the red coin, not "stands on the grass where
Bob-omb Battlefield begins", and the condition text is the policy's goal input. The frontier floor is not it (it needs stage > 1).
Codex went ~63% -> 70%+ of the weekly meter on this run; the Codex app-servers leaked ~174 node_repl processes.
c7 (launched 21:34 CDT, runs/c7/all.sh): frozen thinker-off 2x2 pad (5 vs full) x chain (chain_1527 vs c6's chain), 12 envs x 25 min each,
seed 92001, snapshot ../agent_run65 (7c14d3c). Expected: pad5+1527 >= 50% course episodes; full+c6 ~0; pad cause -> full+1527 << pad5+1527;
chain cause -> pad5+c6 << pad5+1527. Odds (mine): pad 55%, chain 20%, both 20%, neither 5%. Result: neither (see CAUSE above).

## START HERE (2026-10-02 afternoon CDT): the eight ceilings are closed in the tree; two re-audits, then the ONE run
Bar (owner): given infinite compute the SAME code takes all 120 SM64 stars, no per-star or per-course code, no telemetry or savestates in the
loop. Stars taken by this architecture so far: 0. The 2026-10-02 audit of 6509209 found eight ceilings that infinite compute does not remove;
all eight and the four bugs beside them are closed in commits 11b209d, a548601 and after, each with its CPU check. Nothing below names a star,
a course or an object.
1. Terminal: a chain ends on the achievement itself: a counter rise (the star counter) OR a strong-verified clip of the kept change (a key held up,
   a switch staying pressed, a boss gone). repair() keeps a final clip as the terminal when the author wrote no star counter; a clip terminal pays
   --earn (100) and never fires without verification. The per-save list `taken` (ordered, newest last, with how each was earned: stars/listed/clip)
   is what the author sees as "Already earned"; the prompt asks for THE NEXT THING THE GAME LETS IT EARN. Check: 5 Astra chains with the 32 keyless
   stars listed as earned (runs/c5/author_k*.json): 5/5 name a switch or a boss key, every one ends in a clip terminal repair() kept; FakeEnv
   test_clip_terminal_earns_and_authors_next: the clip fires, enters the list, poll() authors the next chain.
2. Attribution and stall: a counter rise is credited to a name only when the strong NAME look is sure (else counted as an unnamed rise in the
   author's notes); at every course entry the strong look reads the last 20 s for the game's own list of that level's rewards (PROGRESS) and
   rebuilds the list from it (unearned names drop, listed ones enter); at every episode start the newest counted names drop when the HUD count is
   lower; a chain whose furthest reached condition has not advanced for --stall env-hours (48) is re-authored WITHOUT keep (the funnel and the
   unnamed rises are in the notes). Checks: test_star_is_named_by_system2, test_progress_read_rebuilds_taken_and_count_drop_forgets_newest,
   test_stall_reauthors_without_keep.
3. Save desync: at the shard swap the worker compares each env's save in the old fleet's dir with the copy the spare booted from; a save that is
   newer (bytes differ, star bits not lower) is carried and that env alone is rebooted (fleet.sync_saves). Check: test_worker_carries_a_save_
   written_after_the_spare_booted drives _work with a fake game: a save written after the spare booted is the one the next episode plays with.
4. Cross-scene verification: chained() gates on the chain's own progress this life (an earlier condition fired or its object was seen since the
   life began), EARLIER for a clip is the frame at which the previous condition fired (then the first clear view), follows() reads the head OR
   the condition's own firing/confirmation, chains may hold 16 conditions, a chain may start from a previous achievement (its key). LOOK/IDENT/
   RULE/STRIP are byte-identical to 6509209, so the 43 stored pounds re-score unchanged by construction. Check: test_two_area_chain_verifies_and_
   earlier_is_the_previous_fire, test_later_object_needs_an_earlier_object_this_life, test_consequence_clip_follows_its_pose.
5. Box scheduler and the never-seen: the sheet asks "<object> is visible in NOW" for up to 8 pending objects; only frames the sheet calls visible
   are boxed, a false answer is a free negative row; pending objects are served with probability 1/(1+consecutive nulls); conditions whose object
   has no detector are verified by the look itself (IDENT names it) when they are the current step, near the objective, or right after the
   previous step fired; the author is told to begin a chain in another area with the on-screen things on the way. Checks: test_box_scheduler_is_
   not_pinned_by_an_invisible_object (240 budgeted boxes: ghost << seen/3), test_ungrounded_condition_pays_through_the_look.
6. Bounded state: object rows keep JPEG+box only (encoded at fit time), capped per object and dropped once fitted; the store evicts dead-chain
   rows first then the majority class, half the cap stays for negatives, unsaved rows are written first; store/object part files keep the newest
   64; Recorder keeps --retain (40) episodes per env; strong images the newest 500; gold files the gold cap; ck/ the newest 48; recording stops
   below --disk-min GB (10) and the loop never does; an S2 outage already degrades to thinker-off (every answer None); `--resume` continues a run
   from its dir (policy, judge, last chain for the save's key, stores, objects, memory, taken). Check: scripts/bound.py (24 envs, 50 named
   objects of which 14 live, fast fake S2 answering every call at once, 30 min CPU, ~2900 sheets, 50k looks, 33k verifies, 26k boxes):
   RSS 2.8 GB at 1 min, 4.0-4.5 GB from the store cap (minute 2) to minute 29 (4.4 GB at the end); run dir 86 MB -> 1.19 GB, levelling as the
   14 live objects' row caps fill (store 324 MB, objects 863 MB, strong 34 MB); runs/c5/bound/bound.jsonl.
7. Buttons: Policy.upgrade(path, goal, buttons) adds buttons (zero-init input columns, zero output rows with bias -20): the parent's outputs are
   exact on its buttons and the new ones press at ~0; the runner's --buttons defaults to the adapter's full pad and upgrades any checkpoint that
   lacks buttons. Check: test_upgrade_adds_buttons_with_exact_old_outputs.
8. Counter gain: Task reports the accepted uncapped rise (hud "rise") and caps only the paid coins; a counter condition compares its gain to the
   rise. Check: test_blue_coin_rise_reaches_the_chain_uncapped (+5 fires, reward 3), test_counter_condition_uses_uncapped_rise.
Bugs: the KL prior is a snapshot of the learner every --prior-every (50) updates (test_prior_snapshots_every_n_updates) and --base/--own are gone
(the learner owns every tick); every labelled sample carries its own chain's context (test_each_sample_carries_its_chain_context); the strong
look's future rides on the verify future, never an id (test_strong_future_travels_with_the_verify_future); the HUD reader has a referee (the
general form of "the strong model reads the counters"): the strong model reads the first shown HUD of every episode, the first shown HUD after
every course visit, and every frame where the agreed stars/lives reading changes; its value is what the loop sees (Task.hud stars = the confirmed
count, -1 before the baseline read), a rise is paid only when the strong read confirms it, at the original tick (PPO.late, the kept segment ends
there, NAME sees the frame at the rise), and its readings feed --hud-refit (test_referee_confirms_rises_reads_at_starts_and_visit_ends).
Deviation from the audit's wording: no synthetic multi-digit pretraining (the HUD font's geometry would be game knowledge in code; the labelled
frames have no two-digit example anyway); the referee + refit is the mechanism, so a 10+ or 100+ count is read correctly from the first episode.
Round 2 (after a 61-agent adversarial review of the diff, a Codex Astra xhigh audit and an Opus audit of HEAD 1e991f4; commits 1053e7e..e14fdae):
- Achievements are scoped by area ("name (area)": NAME returns where, PROGRESS uses the level it read) and matched tolerantly (same base name,
  compatible scope, punctuation and apostrophes ignored), so two courses' same-named rewards are two entries (Codex ceiling 2).
- An achievement is a revisable belief: the author gives, for a clip terminal, a "kept" frame fact that stays true while the game holds it; every
  6000 ticks per env the strong model is asked on a 20 s strip whether each kept fact of the earned list holds (KEPT), false = forgotten; the
  author may also list "forget" names the game shows it does not hold (Codex ceiling 3, Opus C2). A clip terminal pays --earn unshaped at its tick
  even when the life ended before the look landed (it was a loan through the bank before).
- Unfitted objects keep distinct ids (-2, -3, ...) so chained()/nxt() tell them apart; probes also fire right after the previous condition fired,
  without a fitted object nearby, so a never-seen object's step gets its first look.
- Bounded for real: eviction prefers already-saved rows and dead texts (not dead contexts: kept condition texts keep their labels), writes only in
  the labeller thread with lock taken before saving (a lock-order inversion deadlocked the bound run), store/object part files pruned by rows
  (4x cap), objects of chains no live chain uses retire (200 rows, files dropped; back when named again; objects wanted directly stay pinned),
  look/verify queues capped (evicted verify futures cancel so no pending slot sticks), banks 4000 per text, HUD labels 4000 and reader files 10,
  eval traces 40 per env, logs/snapshots/taken.json never kill the loop on a full disk; samples copy their patch slices (a CPU view pinned the
  whole tick's array).
- PPO.late falls back to the history rows (1024 ticks) and a missed late credit is paid now and kept; the memory loader checks the pad width;
  new buttons start at bias -4 (1.8%, learnable: -20 saturated the sigmoid); carry_save prefers the newer file on equal star bits; --resume
  prefers the run's own policy/judge/chain; the Judge head is published as one tuple; notes() finds its chain by identity; a failed stall
  re-author retries after 120 s; the program avatar head is --avatar.
Round 3 (after the Codex and Opus rechecks of d9d0e25/eb9d747; commits 1053e7e..): the kept-state check is symmetric: every 10 min per env
  the strong model is asked whether the kept facts of the earned list AND the current objective's kept fact hold on a 20 s strip (look-alikes
  excluded); two agreeing reads record the objective (so a once-only change the clip missed is still recorded from the state it left) or
  forget an earned name (so one wrong answer never forgets); kept facts may describe any terminal (a star no longer floating at its place).
  A sure NAME answer that duplicates an earned entry (two rewards shown with one caption in one area) records the chain's own objective when
  that is new; a scoped name upgrades an unscoped one. The referee lowers the confirmed count only on two agreeing reads (a low misread cannot
  pay a false rise) and a failed read retries once per cooldown (no storm when S2 is down). The live program pool is capped at 16 versions
  (per-tick cost bounded); the attempt log is bounded; visits/eval/snapshot/chain writes never kill the loop. A confirmation that lands after
  both PPO rollouts: a terminal is paid now and kept, a chain step is refunded from the bank (no net loss); forgetting re-keys the replacement
  chain so its later stall requests are consumed.
Rounds 4-5 (after the final Codex/Opus rechecks of a49beed; commits e0fba00 and after): a kept fact is admitted only after it read false
  before the achievement and true after it (only admitted facts record the objective or forget an earned name; a fact that reads false twice
  before ever reading true is dropped, the achievement stays: an absence fact cannot record a key that never existed, a translucent re-shown
  star cannot forget a real one). Every change of the referee's confirmed star count needs two agreeing strong reads. Program versions that leave
  the live set retire (sandbox freed, stub kept), so the per-tick scan and the pool are bounded. A scoped and an unscoped name no longer block
  each other (the HUD count reconciles a double entry); the author and the namer add what earns a reward when several rewards of one area share
  a caption; a duplicate sure name credits the chain's objective only in the same area; a condition text reused by a live chain for a different
  object gets the object appended (one Judge column per statement). Prints and strong-look image writes never kill the loop; late-star memory
  is kept at the star's tick.
Rounds 6-7 (Codex Astra's fresh audit of 5627034 found NO CEILING but six bugs; the Opus auditor kept C2 open on timing; commits 36f4b00..7fd53f5):
  kept reads of the objective are event-driven: when the step before the terminal fires, a FLIP read compares a stored EARLIER frame of this life
  (an earlier step's fired frame, else the object's first clear view) with NOW in one strong read (false then true arms and votes), then NOW reads
  at +10 s and +60 s give the second vote; the arming and the objective's votes clear at every visit end; kept replies carry the request's chain
  and visit and stale ones are ignored; an earned name's fact is admitted only after two agreeing true reads. A retired program version no longer
  breaks the Coach (compact skips it, retirement records in their own file, a pool index for top/live); a failed name answer counts as an unnamed
  rise instead of crashing; error prints never throw on a full disk; a confirmation beyond both PPO rollouts still reaches the archived segment's
  returns; a referee change rejected by the cooldown or answered without the counter is retried.
  Auditors' last verdicts on this tree: Opus (three rounds): NO CEILING FOUND at 7fd53f5 (C4 not a star ceiling, a placement issue); Codex Astra (fresh thread, three rounds): NO CEILING FOUND at 5627034, rechecked through 57afbab; its last launch blocker (the flip read's baseline shadowing the batched before frames) is fixed in 107b595 with a regression test. pytest: 187 passed.
- Declined: the stall clock resets on any counter rise (Astra agrees); the referee reads lives changes too (Astra agrees); program versions are
  not bound to the chain they were written for (Astra agrees; the pool index bounds the cost). Known remaining per-game piece: the HUD reader's
  prompt and scene schema (couch/agent/hud.py READ, SCENES) are SM64's; both auditors agree it is not an SM64-star ceiling; it breaks AGENTS.md's
  placement rule (adapter + brief only) and the fix is a move into couch/configs or the adapter with no behaviour change: the owner decides whether
  it must happen before the run.
Done next: two independent models re-run the audit on this HEAD. If they find no ceiling: the ONE run below. Not to do: JEV/Clef, new
architectures, replay tweaks, hand-edited chains, anything in "Not to restart".
LAUNCHED 2026-10-02 12:37 CDT as runs/c6 (snapshot ../agent_run65 at e110973; runs/c6/launch.sh; arm a = permanent memory on PCI GPU 2, arm b = --shuffle-memory on PCI GPU 1 started 15 min later; runs/c6/watch.py every 10 min writes runs/c6/watch.jsonl and STOP files on kl_on > 0.3 x3 or disk < 12 GB; the 2 h kill criteria below are judged from its two-hour row). Old runs' films/traces/saves were deleted first (29 -> 49 GB free). First attempt (12:33) stopped at 7 min: the chain's object names ("Chain Chomp's wooden tethering post", ...) matched none of the loaded detectors ("the wooden post the Chain Chomp is chained to", ...) and the P3 judge has no heads for the new texts, so no probe could fire; fix (7c14d3c): at start a chain whose object names are not known detectors is reconciled by System 2 (attach keeps the author's name unless the same thing is already a detector); relaunched 12:48 from snapshot 7c14d3c (arm b 15 min later). The Judge still cold-starts on the new condition texts (labels from sheets and probes, refit every 10 min).
NEXT RUN (pre-registered; owner decides the budget): two arms x 24 envs from runs/p3/b/best_1546.pt (upgraded to the full pad) with
runs/c4/chain_strip.json, the m1 launch flags (runs/m1/launch.sh) minus --base/--own/--buttons, plus --stall 48 --retain 40 --disk-min 10; arm
B --shuffle-memory. Expected: the loop's OWN paid counts for the three sink clips >= 5 per arm-hour and the first self-credited release; kill at
2 h if the sink clips paid 0 with >= 5 telemetry pounds on the post, if a second strong look rejects > 30% of sink pays, or kl_on > 0.3. Judge by
frozen-weights play on new seeds with the thinker off (scripts/play.py --no-s2) and LOOK at the films.

Goal and rules: AGENTS.md. History in git; tags `pre-coins-2026-09-29` (the deleted screen-point stack), `pre-trim-2026-09-28`,
`pre-map-2026-09-25`, `pre-cleanup-2026-09-20`, `couch-final`. Stars taken by the general architecture so far: 0.

## Harness/JEV assessment and the fixes it led to (2026-10-01 evening)
Owner asked whether JEV/Clef decision models should be System 1 and whether ARC-AGI-3 harness ideas (retained reasoning, Schema's executable
world models) transfer. Verdict (16-agent review + file checks; memory harness-jev-assessment-2026-10-01): JEV is never System 1 (every demo
decides over RAM state with harness-made options, frozen weights, image decisions zero-shot, ~0.2-0.35 s per decision on a 4090); the ARC gains
belong to games that wait. Facts found on disk: the Coach sent all program versions every call (889 KB; 6 of 65 calls died input_too_large);
every P2/P3 launch had --teach-w 0; the brief's "Z then A = backflip" was never tried in 745,589 attempt ticks; 12 telemetry releases, none
credited by the agent's own loop (the gate breaks 7-9 s after the release trigger, during a cutscene; the live clip look spans 2 s).
Fixed/built (968d0e8 and after): (1) ppo.keep(i, n, back, tier): a kept segment ends at the EVENT tick (late confirmations used to archive the
20-45 s after the event, i.e. Mario leaving the post); successes paying >= 8 go to a permanent tiered memory (<run>/memory/*.npz, loaded on restart,
cap 256, the last 256 ticks each) and self-imitation draws segments in proportion to pay; --shuffle-memory is the control (same windows moved
before the event). (2) Coach: compact payload (sources only for live/best/newest versions), one retained System 2 thread per run (6 turns, then a
fresh thread seeded with the model's own notes, persisted in program/notes.json). (3) Clip verification: the look (and the strong look) sees a
4-frame strip (first clear view of the object this life, 6 s ago, 3 s ago, now) instead of a 2 s pair; a null strong answer is dropped (it was
committed as a negative label and counted against the condition's precision: 28 of 208 strong looks in P3). (4) scripts/oracle.py: telemetry-
scored offline test of a clip condition on stored decision frames around events vs near-objective controls.
Measured offline (Astra, the 11 stored releases vs 100 near-post controls, runs/oracle): frames within 2 s of the trigger 0/11 confirmed;
4-frame strip over 9 s 7/11 confirmed, 0/98 false; pair 9 s apart 6/11, 0/98. The misses: the gate out of view in the last frame.
Frozen eval of runs/p3/b/best_1546.pt with the thinker off (12 envs, 50 min, runs/eval/off1546, telemetry): 44 episodes, 28 in the course, all 28
within 300 of the post, 170 near-post ticks per course episode, 54 pounds near the post, 0 ON it, 0 releases, 0 stars: the program era's pounds
did not reach System 1's weights at a detectable level (thinker-on P3 was 0.09 per course episode; 0 in 28 is within Poisson noise of that, so
the honest reading is "no transfer shown", not "transfer refuted").
Review of the day's diff (two Opus readers, fixed in f482f50): the shuffled control's 600-tick windows never fit its non-overlap check (it stored
nothing); program-win segments could end before the credited row; a 0 pay could reach the replay sampler; --pipe off-by-one in the win rows;
no-anchor strips were out of order. Both arms were restarted on the corrected snapshot ../agent_run64 (f482f50).
A/B (from 23:30/23:40 CDT Oct 1, ../agent_run64; launch runs/m1/launch.sh; watcher runs/m1/watch.py): permanent memory (runs/m1/mem, GPU 2) vs
shuffled control (runs/m1/ctl, GPU 1), both from best_1546 + chain_1527 + P3's program pool, --frontier 0.2, --revise 0, programs on.
KILLED at 3 h by the pre-registered rule (02:50 Oct 2): telemetry pounds ON the post per course episode 3/43 = 0.07 (memory) vs 6/47 = 0.128
(control), 1 release each, 0 stars; kl_on 0.03-0.09 both; near-post ticks ~304 per course episode both; memory arm sil_adv 8.7 (the replay had
a strong signal: 43 tier-32 'stands on top' segments, 43 tier-18 red-coin segments, 2 'beside the star') and it still did not pound more; the
memory arm stood under the star in 7 course episodes (parent eval 2) and never jumped high enough. Thinker-off evals of both 3 h policies (12 envs x 50 min,
new seeds, telemetry): parent 28 course episodes, 0 pounds on the post, stands on top 2, on-top episodes 6, 170 near-post ticks per episode;
memory 39 course episodes, 0 pounds, stands 7, on-top episodes 14, 125 near-post ticks; control 33 course episodes, 0 pounds, stands 0, on-top
episodes 6, 91 near-post ticks. The expectation (>= 2x pounds ON the post, a two-pound life by System 1 alone) was NOT met: the memory replay
transferred exactly what it was fed (the tier-32 'stands on top' pose: the sheet shows Mario landing on the post for 1-3 ticks and leaving) and
nothing pounds, because nothing in the chain pays for a pound: the red coin pays for passing through it, 'stands on top' is a pose, and the only
consequence step (the gate) was void. Permanent memory + pay-weighted replay stays (it is cheap and correct) but it is not a success generator;
the missing piece is still an exact credit for the precise interaction itself.
Measured offline afterwards (Astra, the 43 stored telemetry pounds ON the post vs 100 near-post controls; strip = first clear view 10 s before the
landing, 6 s and 3 s before, 2 s after; runs/oracle/astra_pound_*): a single sink is confirmed 31/43 with 0/100 false (corrected prompt 30/43,
3/100; a pair 12 s apart 24/43, 1/99). The live 2 s pair never saw a sink (Luna 0/16). So each pound now has a referee at ~0.7 recall and 0-3%
false positives. Built on that (5f01ed7, and the follows rule): a consequence clip is offered only within 10 s of its pose step's recogniser
firing (`Chain.follows`, walking back over same-object clips to the nearest frame step) and only while the chain's earlier objects were seen
recently (`Chain.chained`); the author prompt now says a clip may take a few seconds to show. Astra then authored runs/c4/chain_strip.json for
this star: red coin +2, stands on top, post sinks to its first position (clip), to its second (clip), flush (clip), gate shatters (clip), head
level with the star (frame), star +1: one credit per pound, which is what every earlier chain lacked.
NEXT RUN (not launched; the owner decides the budget): the loop from runs/p3/b/best_1546.pt with runs/c4/chain_strip.json, --verify --strong
gpt-6-astra --ahead 2 --probe 10 --revise 0, permanent memory on, programs on (P3's pool), two arms x 24 envs (B: --shuffle-memory). Expected:
the loop's OWN paid counts for the three sink clips >= 5 per arm-hour (P3: 0 verifiable sinks in 20 h) and the first self-credited release;
kill at 2 h if the sink clips paid 0 with >= 5 telemetry pounds on the post, if a second strong look rejects > 30% of sink pays (farmed), or
kl_on > 0.3. Odds (mine): sink credits flow 60%; a loop-credited release 35%; a star within 12 GPU-hours 15% (the 'head level with the star'
step needs the backflip, which 'stands on top' + the frontier floor may or may not produce).
Found by LOOKING at the gate strips (runs/m1/mem/strong/*_5.jpg): the gate detector fires on castle-grounds fences, so the per-life anchor (first
clear view of the object) is a fence by the moat, and every gate strip/pair is EARLIER = fence, NOW = course: Luna nominated 'gate broken open'
37/41 times per arm (all false), the strong model rejected all, and the one real release per arm was never credited. Half of all verify calls
(3,591 of 6,835) were gate looks. Fix needed (general): an anchor and a probe for an object only count when the object's detection is consistent
with the chain's stage (the object of a later condition cannot be anchored before the earlier conditions' object has been reached this life) and
a look-alike detection outside the objective's area must not set the anchor; the strip then starts at the first clear view AFTER the preceding
condition fired. Expected: memory arm >= 2x control on pounds ON the post per course episode and
the first two-pound life by System 1 alone. Odds (mine): 30%; a first HUD star within 12 GPU-hours: 10% (the backflip under the star still has to
be sampled once). Kill at 3 h if < 2x over >= 24 course episodes each, kl_on > 0.3, near-post ticks per episode halve, or runs/ grows > 2 GB/h.

## Limit audit (2026-10-01 06:00 CDT; owner: "given infinite compute the same code must take all stars, no per-star routes")
Sol xhigh and Astra xhigh audited the tree independently; both: NO. Verified defects and what changed:
- Shaping was not policy-invariant (stage pays per life never repaid, approach ratchet, dwell, coins never repaid): farmable, and coin
  pickups would outvalue any star more than ~64 s away. Now one potential per env: stage bank + approach closeness (gamma*Phi'-Phi),
  paid back when the life ends or the chain switches; coins banked per course visit and paid back at its end. Only the HUD star (and
  the death cost) is unshaped reward.
- Strong-look rejections did not reach training (Luna positives were committed first): held positives now wait for the strong look,
  which commits the frame as 1 or 0 and records it in the condition's precision history.
- The frozen base owned all off-course control (no goal input), so the learner could never learn to reach another painting/door:
  now the learner also drives off-course in a random half of lives (PPO with the strong off-course KL), the base drives the rest.
- taken stars were never persisted (now <run>/taken.json); the 65th detector crashed a fixed array (now grows); objects stopped
  sampling after 3,000 rows (now until fitted); program versions were ranked by any payment (now by reaching the best tier any
  version reached; HUD star wins of a program are distilled); the star reader had 2 slots (now 3, migrated) but its second slot sits
  on blank HUD space: reading >= 10 stars still needs an online reader refit from System 2 labels (open).
- Deleted: advice, options, kicks, paid stays, dwell, ratchet, world-model return controller and its runner harness.
- Approach potential: each next object's closeness is worth its first remaining condition's pay share (pay/top), so a visible later
  object (the star) outweighs an earlier one (the released post) and reaching a condition always nets positive.
- When an env's star count rises the strong System 2 names the star it saw collected; taken stars are per env (each env has its own
  save); next chains are authored by the strong model; `--hud-refit 30` relabels the agent's own frames where a reading changed and
  refits the HUD reader, swapping it in only if held-out accuracy does not drop.
- Real time (`--realtime`): PPO trains in a background thread while an actor copy keeps playing (lock-step unchanged).
- Still open for the limit: HUD counters derived from the brief (the reader's schema is SM64's).
- Measured this morning (each in ~25 min from the same snapshots): per-life pay-back made both arms avoid the Chain Chomp
  (5-8x less time near the post); the discounted form gamma*Phi'-Phi with per-episode banks drained (gamma-1)*Phi each tick, a
  cost the value net cannot see (rollout returns -100..-150, KL 0.35-0.55 in 25 min); undiscounted Phi'-Phi with per-episode
  banks keeps KL at 0.08-0.11 (learner in the castle or not: same); a global exploration floor of 0.02 means a random button
  press about every second and cut near-post time 2-5x. Now: undiscounted shaping, per-episode banks (unfarmable: each condition
  pays once per 30-min episode, the star-taking path collects all of them), approach toward the current condition's object,
  floor 0.002, learner drives off-course in half the lives. Kept: runs/p{2,3}/b/averse_0940.pt (the per-life policies).
- 09:50-10:33 (44358ee): P3 4 post pounds, 1 release (e10_00017: after it Mario dropped into the pit beside the pen and rode the
  elevator for the rest of the life, as after every release so far: 4 releases, never within 660 units of the star). The chain
  has no verifiable release step ('gate open, with Mario beside it' needs Mario at the gate first). Both arms then crashed
  together on a game boot timeout when their episode rollovers coincided; boots now wait 300 s and the arms start ~15 min apart.
- System 2 logging: Codex app-servers log errors only (RUST_LOG=error) into ~/.codex-s2-sqlite, which drops its log DB past 2 GB.
- 10:40-12:25 on chain3 (Luna's chain): P3 10 post pounds, releases #5 and #6, Mario again never went to the star. Asked fresh from
  the brief, the strong author (Astra) writes a consequence chain instead: beside the Chain Chomp, beside the post, the post sinks
  (above half / below half / completely: clips), the gate breaks apart (clip), beside the star, stars+1 (runs/f1/chain_astra.json);
  after 'sinks completely' the next object is the gate. Luna confirmed sinking clips with no pound on the post, so the strong look
  now also checks clips (EARLIER/NOW pair) paying >= 32. 12:25-13:35 both arms on that chain: stands on top 24 -> 1-5 and post
  pounds 10 -> 0-2 (it has no 'stands on top' step, which is the step System 1 reaches; my morning prompt edit had told the author
  to prefer consequences over poses). Author prompt now asks for both (poses into the interaction, then its visible changes);
  revisions show the strong model a contact sheet of the agent's furthest lives from their furthest condition onward.
- Running from 13:40 (code e89f452, ../agent_run60): both arms on chain3 with System 2 revising it every 45 min (--revise 45).
- 14:00-14:40: P3 6 post pounds and releases #6/#7 in 35 min. After #7 (e04_00027, release at tick 5498) Mario fell into the pit,
  climbed out, wandered and at tick ~10500 walked into the white-walled pen and stood under the star (x/z within 15 units;
  the star floats ~430 above the ground there, out of a single jump's reach). First time the agent reached the star.
  P2's first film-informed revision (Astra): uses the red coin on top of the post (coins +2, HUD-verified) as the on-top step,
  then the pound pose, the post visibly sinking (clip), beside the star beyond the broken gate.
- 14:40-16:20: P3 4 more releases (#6-#9); after #8 (e00_00028) Mario walked through the broken gate into the pen 217 ticks
  after the release and stood under the star (xz 11 units), wall-kicked once (y 841) and left: the star is out of a jump's reach
  there. System 2's 45-min revisions churn (15:27 had the gate-break clip and the star step; 16:12 dropped both: its films pick
  lives by furthest verified condition and no release was ever verified). Revisions now every 90 min. P2 stalled on its own
  state (0 pounds in 70 min) and restarts as a fork of P3's state (policy, judge, programs, chain; its own seed). 16:25.
- Eval fact (decomp levels/bob/script.c): the Chomp star floats at (1550, 1200, 300), 432 above the enclosure floor (y 768) and is
  there before the gate breaks (so the star detector's hits near the post are real); a single jump does not reach it, a
  backflip or double jump under it does. That last move is System 2's to discover (chain step 'beside the star', programs).
- 16:25-17:45 on System 2's revised chains: pounding fell (P3 4, P2 1 in 65 min; P2 KL 0.24); the most productive stretch was
  the unrevised chain3 (13:55-15:30: 10 pounds, 4 releases, 2 reached the star). Timed revisions swap the goal texts S1 is
  conditioned on and reset recognisers; a revision must be gated on evidence and keep reached texts. 17:50: both arms back on
  chain3, --revise 0. Releases so far: 11; three reached the spot under the star (e04_00027, e00_00028, e05_00032).
- 19:15: P2 runs frontier exploration (--frontier 0.2, code 04c470b, ../agent_run61): an env at the furthest chain stage any env
  has reached samples with floor 0.2 (elsewhere 0.002), so Mario under the star tries random A/Z combinations (a backflip
  reaches it). Release #12 (P2 e14_00039) came within 256 of the star. P3 control without it.
- 19:40: both arms had degraded (P3 0 pounds in 65 min on chain3 after the revised-chain hours). Restarted both from P3's
  15:46 snapshot (ck/policy_0110 -> best_1546.pt, its most productive stretch) with the chain it had then (System 2's 15:27
  revision: red coin +2, on top, gate breaks (clip), beside the star), no revisions; P2 adds --frontier 0.2.
- 19:50 owner stopped the session: 0 stars. Every arm stopped (state saved). Best snapshot: runs/p3/b/best_1546.pt with
  runs/p3/b/chain_1527.json. Unsolved: the higher jump under the star (3 visits, never tried).
- Disk filled to 0 bytes at 08:15 and crashed both arms; episode frames of finished runs and an old learn cache were deleted.
- Releases so far (eval telemetry): 3 (P2b e08_00011, P3 e05_00007, P3 e19_00010); after each Mario never came within 660 units of
  the star (drops into the pit, learned route back up). Relaunch with lookahead 2 so the star's condition/potential is live once seen.

## Success-generator session (2026-09-30 22:00 CDT on, Opus 5.5 + GPT-6.1 Sol + GPT-6 Astra)
Panel (Sol xhigh, Astra xhigh, 4 Opus angles, blind): all agree the precise step is retaining contact on the post; System 2's sanctioned
code capability (AGENTS.md) is the strongest prior generator; claims only for frozen S1 with the thinker off.
- Telemetry (eval only, E32-E36): a ground pound started within ~45 units of the post axis lands on it (3/3); 48-110 units bounce off
  (0/~180). Airborne windows within 45 units above the top: 42 in 255 course episodes, 32 of them one tick. Stands on top last a
  median 1 tick and always end with a jump off; after all 8 real pounds ever, Mario left within 2-6 ticks (0/8 second pounds).
- `--floor 0.25` was the main saboteur (red team): uniform stick noise and C buttons ~40% of near-post ticks. F1b (floor 0, no advice,
  from E35a): 3 pounds on the post in 24 course episodes (~6x E35a), stands 8, windows 10 in ~30 min.
- G0 (offline): Luna's single-frame 'Mario stands on top of the post' precision 0.54 (airborne-above frames look the same); the S1
  Judge head on its labels reaches no threshold (AUC 0.61-0.77 vs telemetry); ~40% of stored positives are other objects.
- Built: System 2 exploration advice per condition (`--advice`, only 'hold still' conditions apply; `--option` tries it at random near
  the objective: F1a3 0 post pounds, dropped), paid stays (`--stay-pay`), per-env restart when the HUD is unseen (`--restart 300`;
  69/96 E35a episodes sat on game-over screens), live eval tally in eval_milestones.jsonl, tape explorer deleted.
- System 2 practice programs (`--program`, couch/agent/program.py + coach.py, built by Sol): System 2 writes a sandboxed closed-loop
  program over S1's detectors/avatar head/facts/HUD and the raw pad; CEM tunes its PARAMS on verified credits; Sol revises every 20 min
  from a best/worst contact sheet; program ticks are imitated and their shadow actions on S1's states teach S1 (DAgger). P1 (from E35a,
  F1b's loop + programs) running on GPU 1 beside F1b.
- System 2's next chain after the Chomp star (runs/f1/chain_next.json): King Bob-omb (the mountain has never been climbed).
- Perception check (telemetry-scored): S1's own feet head + post box in screen space cannot tell on/above the post top either (best
  precision 0.25, recall 0.42 on 12 positives in 1,467 near-post frames). Every real pound so far was followed by Mario walking off
  (0x440 walk -> 0x88C freefall) or a Chain Chomp knockback (0x8B0, health -3) within 2-5 ticks.
- Program loop facts (P1/P1b/P2b, 02:00-03:30): System 2 (Sol, Astra) writes and revises controllers from traces and contact sheets
  and fixes its own bugs (inverted stick axis once the API stated the convention; stale-stage triggers; detector look-alikes). Both
  models independently converged on 'repeat whole jump+pound cycles in place before re-aligning' once the brief said perception of
  contact is unreliable. Program ticks must NOT be imitated wholesale (P1: KL 1.23 from E35a in 13 min, approach lost); only verified
  wins are distilled (--distill 30). Attempt score = furthest verified step (sums were dominated by 'next to the post').
- Harness bugs found by looking (all fixed, tested): advice double-cleaned from file (every 'still' false: F1a3 and F2 tested nothing),
  advice applied to every condition (a2: 'avoid Z' near the post), programs acting on castle-grounds trees (detector look-alike),
  F2's Z-kick firing on every Z press near the post (cost arrivals), ledge hangs counted as stands in the tally.
- Running (03:30): P1b (System 2 = gpt-6.1-sol) and P2b (gpt-6-astra), each 24 envs from F1b's policy, --program --rho 0.8
  --revise-program 15 --distill 30 --ahead 1, floor 0. F1b baseline: 5 post pounds in 60 course episodes, never 2 in one life.
- Later (to 03:00 Oct 1): attempt films showed the Chain Chomp biting Mario in most attempts (61/80 attempts lost health); an S1
  Chomp detector was fitted from System 2's boxes (runs/s2/spot/chomp_v1.pt, held-out F1 0.915 vs those boxes); revisions now get
  per-attempt damage, health in traces and per-object near/never damage and win rates; System 2 can name objects for S1 to learn;
  weak program versions retire. rho 0.8 hurt (0 pounds), back to 0.5.
- FIRST TWO-POUND LIFE (P2b, Astra's program pool, episode e12_00006, telemetry): pound on the post (top 205 -> 140), stay, straight
  jump + pound (140 -> 75), then Mario walked off before the third. P2b: 2 post pounds in 33 course episodes. P3 = a copy of P2b's
  program pool and policy on GPU 1 (Sol's P1b had 0 pounds in its last 25 min).
- FIRST CHAIN CHOMP RELEASE (P2b e08_00011, telemetry): pounds on the post at ticks 2968/2982/2996 (top 205 -> 140 -> 75, the program's
  14-tick in-place cycle), release cutscene at 2997; Mario then got within 660 units of the star, no star. By 04:45: P2b 4 post pounds,
  2 two-pound lives, 1 release; P3 5 pounds, 2 two-pound lives. Luna's 'gate open' confirmations via --ahead were false (pit, elevator,
  fence); --strong gpt-6-astra now second-checks every verified fact paying >= 32 (rejected 8/8 of those frames). Coach brief now asks
  programs to carry the objective to the reward after the hard step.

## START HERE (previous handoff): build the success generator (owner's decision 2026-09-30 night)
Owner: ALL SM64 stars with ONE architecture that must also suit very different games (Fortnite/GTA Online against humans, hard
single-player action games such as Bloodborne). Multiple stars this session would be the proof; all 120 is the bar. All compute is stopped.
Verdict on the condition-chain loop below (E1-E37, ~26 h on two 4090s): it gets the agent TO the objective but cannot generate success at
a precise interaction. Measured at its best (E35a, 96 episodes): course 91/96, post reached 90/91, ~165 ticks/episode within 300 units of
Chain Chomp's post, Mario on top of the post in 45 episodes, ~3 ground pounds per episode within 300 units, but ~1 pound ON the post per
50-90 course episodes (a release needs 3 in one life). 31/34 'on top' arrivals are passes mid-jump; 45% of near-post pounds start 1-2
ticks after takeoff (what a 0.25 random-Z floor produces): nothing has learned to pound. Standing stays on the post top: 23 in 282
episodes, only 7 last >= 4 ticks. Most of the session went into closing reward leaks (every looser verification rule was farmed by PPO
within ~30 min); see the dated notes below. A design panel (Sol xhigh, Astra xhigh, 2 Opus angles + 2 critics) ranked: held-perch
reward (failed its own supply gate, 7 < 8 stays), counterfactual press labels from an 'under-me' head (~13% overall), retrying option
with S1-advanced phase, recurrent off-policy Q over joint pads; all agree the loop alone gives ~0 stars.
What the next session must build: a SUCCESS GENERATOR, i.e. a general way to practise a rare precise interaction many times with
accurate feedback without savestates. AGENTS.md's sanctioned answer is imagination inside the agent's own world model started from
remembered moments; real outcomes stay System-2-verified single-frame facts; skills end in S1 weights. It must be designed against the
dead ends listed below (a Dreamer/RSSM mind, success-gated planning, backprop through a consequence model, screen-space landing labels
all failed here before): say why the new design avoids each, and gate it with an offline/<=30 min test before GPU hours.
Keep (reusable, measured): object-grounded verification (detector saw the object within 100 ticks + System 2 single-frame look,
description first, object named) ordered by object (chain.py nxt/settle); probes (up to 3 in flight, least-achieved step); approach
potential on the next steps' objects (--pot); frozen base off-course (--base runs/s1/r5a/policy.pt); explorer archive (--explore,
--explore-from); DINOv3 loaded float32 then cast (thread-safe). Best checkpoints: runs/e35/a/policy.pt (+ explore.pt), Luna's
single-frame Chomp chain runs/c3/chain3.json, detectors runs/s2/spot/post_v3c.pt, star_v2.pt, runs/e3x/*/objects (gate, start grass).
Leave System 2 chain revisions off (--revise 0): every revision reintroduced unverifiable two-frame steps. Operations: live runs from
worktree snapshots ../agent_runN (junctions runs/, binaries/ -> this tree; NEVER `git worktree remove`/rm -rf them without deleting the
junctions first: it would follow them into runs/); monitors prune films to the newest 150 per arm; disk guard at 15 GB.

## Start here: one loop for all 120 stars (2026-09-29 night, Opus 5.5 + GPT-6.1 Sol + GPT-6 Astra)
Owner's ask: ALL stars with one general architecture (Fortnite / GTA Online must make sense too), System 2 used to the full, System 1
stronger than System 2 and improving fast with its help. Six independent designs (Sol xhigh, Sol high, Astra xhigh, three Opus angles) and a
git-history red team converged on one loop; it is built:
1. System 2 writes the objective as a CHAIN of visible conditions for the next star (`couch/agent/chain.py AUTHOR`; its own pretrained
   knowledge, route-free brief, no buttons or directions): frame facts, before/after clip facts, counter rises, last = the star counter.
   Prompt is game-agnostic: fine steps at the one precise interaction, every counter change on the way, no conditions true for long
   stretches. First chain (Luna, high effort, runs/c2/chain1.json): grassy start -> beside the Chomp's post -> directly above the post ->
   post sinks (clip) -> Chomp free and gate open (clip) -> Power Star beyond the gate -> next to the star -> stars +1.
2. System 1 learns the conditions: a `Judge` head over DINOv3 patches of now and 2 s earlier, trained on System 2's labels of the agent's own
   frames (numbered sheets + a second look on every positive), refit every 15 min on the growing store; per-condition thresholds for
   held-out precision >= 0.9.
3. Staged reward, once per life (visit): condition k pays 2*2^k (cap 32) when it holds 3 ticks; the HUD star count (reader) pays 100; coins
   1; a lost life 1. Every paid frame is audited by System 2; a condition below 0.75 audited precision is suspended until refit on the hard
   negatives (the lesson of the farmed coin flicker).
   Optional `--verify`: System 2 confirms visual candidates before payment; PPO credits their original tick and trains one rollout late.
   Counters stay immediate. CPU checks only so far; gameplay benefit unknown. Replies beyond the retained rollouts log `late_missed`.
4. The one network (`policy.py`) is told the condition it works toward: its text embedded (local embeddinggemma-300m, fixed projection to
   64-d) is the goal input (`Policy.upgrade`: zero-init goal weights, parent outputs exact). PPO (gamma 0.998, lam 0.97, batched unroll
   12-16x faster) + self-imitation of the 600 ticks before every stage >= 2 payment or star (`PPO.keep`) + an `ahead` head predicting the
   next staged event within 1.5/5/15 s (the owner's ~15 s future). KL to r5a 0.02 in play, 1.0 outside it.
5. System 2 revises the chain every 45 min from the funnel (lives reaching each condition per hour, audited precision). When the star
   count rises the env's taken list grows and System 2 writes the next chain (per save state), so the same loop moves star to star.
Throughput: JPEG round trip on the GPU (plain torch replica of cv2), 24 envs 250 -> 423 ticks/s. Run: `scripts/play.py --task
runs/k1/hud/reader_v6.pt --learn <out> --chain <json> --judge <pt> --stores <dir> --star 100 --death 1`; frozen eval adds `--no-s2`.
Score post interactions from evaluation-only telemetry: `scripts/score.py <run>` (pounds_on_post, released, stars). Parent r5a (64 eps):
49 course, 43 plateau, 18 within 300 of the post, 2 on top, 0 pounds, 0 releases, 0 stars.
Lock-step `--pipe` overlaps game steps with inference using one-tick action latency; CPU FakeEnv tests cover alignment and resets. Throughput and gameplay with it are unmeasured.
Tonight's runs (runs/e1..e6, both 4090s, 24 envs each, from r5a; telemetry only in scripts/score.py):
- E1 (21:37): label supply was the wall: 3,100 labels in 10 min, 0-4 positives per condition (random frames rarely show the post).
- E2 (21:52, --pipe + similarity-focused labels): 423 -> 456 ticks/s per GPU with both running (+40%); 'beside the post' 3 -> 23
  positives in 10 min, still no threshold (2 of 24 held out). Plateau 21/21 and 13/21: the one-tick latency does not hurt the habits.
- E3/E4 (22:15/22:18): 24 System 2 workers, need 5 held-out positives, shared stores, --floor 0.02 on every button. The parent pressed
  Z, C_LEFT, C_RIGHT 0 times in 26,390 recorded ticks, so a ground pound was impossible; but a floor everywhere wrecked navigation
  (E4 plateau 0/16 and 1/12, deaths doubled). Auditor works: 'beside the post' audited 2/6, 'grassy start' suspended at 0.33.
- E5 (22:35): approach potential on the objects System 2 attached (post, Power Star heads from earlier Luna boxes): same wreck (floor).
- E6 (22:58, code snapshot 6233b00 run from ../agent_run so development does not touch live runs): floor only when the current
  condition's object is close (potential >= 1). First 12 episodes: plateau 9/12 (back to habit level), within 300 of the post 4, pounds 0.
- Built meanwhile (ccd8656, not yet in a run): online object detectors (System 2 boxes objects it names, heads fitted at refit).
- E6 contact sheet (runs/e6/near_post.png): Mario reaches the post under the red coin and STANDS IDLE while the Chomp bites: the
  telescoping approach potential saturated at 48 px, so standing beside the post was optimal. -> per-life ratchet over every remaining
  condition's object (never negative), floor 0.05 near the objective (E7), then sticky exploration near it (--stay 0.75, from a GPT-6.1 Sol
  xhigh critique) and SIL on counter rises near it (E8).
- 23:40 the disk filled (label stores saved two DINOv3 patch grids per sample, 0.92 MB, ~22 GB/h per run): E7 crashed. Stores now keep
  JPEGs + labels only (patches recomputed at load); old stores converted 49.7 -> 2.0 GB; a disk guard writes STOP below 15 GB.
- E8/E9: learners committed 45-69 GB each (pagefile 38 GB): loaded samples were numpy views into whole 118 MB chunks, kept alive by any
  surviving positive. Fixed (9120c0e): E10 learners 14.4 GB commit, 7.5 GB resident, flat. Also the approach reward had read boxes at
  Spot.top's topmost cell instead of the detector's trained peak (E8: 1.0-1.2% of plateau time within 600 units of the post vs parent 3.9%).
- Live experiments run from git worktree snapshots (../agent_runN with junctions runs/ and binaries/ -> this tree) so development here
  cannot change a live run. E10 (00:36, ../agent_run5, 9120c0e): all of the above, --pw 6.
- E10/E11 findings: the post detector's box saturates early (the trailing camera keeps the post ~31 px at 1,000-1,500 units and ~70-85 px
  beside it), so approach is now full at 96 px (--ph) and the near-objective gate is on the normalised size (>= 0.5). E11a (01:04, from
  r5a) LEARNED THE APPROACH: within 300 units of the post in 36/45 course episodes at 50 min (parent 18/49), 0 pounds; Chomp bites killed
  it ~2x per episode; near the post Mario mostly walks into it (71% walking, 11.5% airborne).
- Luna-verified payments built (c8c89ef, --verify, Sol): heads only nominate, Luna confirms, credit lands at the candidate tick via a
  one-rollout PPO lag (--rollout 256). E12/E13 (from E11a's policy) looked broken in the castle: a frozen diagnostic showed the cause is
  E11a's drifted castle chain (castle entry median 541 -> 1,745 ticks under PPO), not the new code.
- Frozen base (1a5eb3d, --base): the parent r5a acts outside the objective (not in a course visit and before the chain's first
  condition); the learner acts and learns only where it is trained. E14 (02:46, ../agent_run9): learner from E11a, base r5a, verify,
  a: floor 0.15 stay 0.3, b: floor 0.05 stay 0.75.
- 2026-09-30 night: two core blockers found in E14/E15 traces (telemetry, evaluation only).
  (1) Dwell: Mario was within 300 units of the post for ~200 of ~300k course ticks per run; the once-per-life ratchet pays the first
  approach and nothing for staying. -> `--pot`: holding potential pw*(phi_t - phi_{t-1}) on the remaining conditions' objects (no charge
  at a life end), so leaving the objective costs what reaching it paid (b93ac75).
  (2) False verified payments: E15a paid 'The wooden post sinks lower' 6x and 'directly above' 6x with 0 real pounds (contact sheet: the
  pit's checkerboard elevator pole, signposts) and PPO learned it: 1,351 pounds in the pit in 31 episodes. -> identity checks (fbe1fc0):
  an object-attached condition is a candidate only if that object's detector saw it in the same env within 100 ticks (the post
  detector scores 0.00 on every false frame and fires on ~half of the true 'beside' ones); the look names the object and asks System 2
  to find it first (recheck of E15a's 13 'sinks' confirmations: 2 stay true, both the elevator, both blocked by the detector gate).
  Also: the frozen base is released for a chain whose first condition was never reached in 20 lives (a later star elsewhere).
- E17 (04:5x, ../agent_run12, fbe1fc0, from E14's end policies): --pot + identity gate + base release; a floor 0.15 stay 0.3, b floor
  0.25 stay 0.5. Watch: runs/e17/watch.py (near-post ticks and pit pounds per course episode, post pounds, paid per condition).
  Kill: near-post ticks per course episode not >= 3x E15a's 24 within ~15 episodes, or pit pounds not falling.
  Open risk: no store holds a single TRUE 'post sinks' positive (0 real pounds ever), so the Judge may not nominate the first real
  pound; if telemetry shows a post pound that was not paid, nominate from System 2 near the objective instead of the head.
- E18-E21 (05:00-07:00): --probe N (System 2 checks the next object-tied condition near the objective every N ticks, no head needed).
  --pot from E14a's policy cancelled the approach (E18a within 300: 9/23) but from E14b it doubled dwell over an hour (E18b near-post ticks
  per episode 9 -> 43). A per-tick dwell reward (--dwell) with the ratchet did worse (E19a 3/22). Every leak got farmed within ~30 min:
  System 2's revision named 'the wooden gate swings open' (no detector yet), Luna confirmed it twice (2 x 32), E18b's pit pounds went
  10 -> 238 per episode. Rules now (all general): a visual condition pays only if its object has a fitted detector that saw it within
  100 ticks AND it is one of the next two object-grounded conditions from the stage (E20a was paid 'next to the Power Star' 32 while
  never within 223 units: depth misjudged behind the closed gate); object-less conditions steer as goals but never pay.
  E20 (from E18b's 40-min checkpoint, before the leak): 18/22 and 15/23 course episodes within 300, 35 and 28 near-post ticks per
  episode, pit pounds 1.5 and 7.5, pounds near the post 8 and 7 (two within 52-82 units of its axis), post pounds 0.
  E21 (1d1ec17, ../agent_run16) = E20 continued with the ordering rule.
- 07:00-10:30: approach target = the next two grounded conditions' objects (a revision's 'grassy starting patch' object saturated
  closeness at the spawn; the star through the closed gate pulled Mario to the fence). Consults (Sol xhigh, Astra xhigh, blind): Astra
  found that a verification returning after a death was dropped (a pound then a Chomp bite = no pay; fixed 216ab99); both proposed
  search over own experience near the bottleneck. Sol built `--explore` (34d843e; review fixed a pad-width crash): archive of own
  8-30 tick near-objective pad segments, replay of mutated copies from similar starts, explorer ticks imitated by SIL but kept out of
  PPO ratios. E24b (explorer 0.1) vs E23a (same policy, no explorer): pounds within 300 units of the post 0.89 vs 0.25 per course
  episode, closest pound starts 52/69 vs 106 units from the post axis; still 0 on the post. E24b crashed at minute 50: a share refit
  loaded DINOv3 lazily in the labeller thread and transformers' bfloat16 load flipped torch's global default dtype under the main
  thread (fixed ac54d92: encoder warmed in the main thread). Label-store lists trimmed to recent stores (20 -> ~10 min startup).
  E26 (ac54d92, ../agent_run20): explorer on both arms (a from E25a at 0.2, b from E24b at 0.1).
- 11:00-13:40: FIRST REAL POUNDS ON THE POST (E26a, E26b, E27b; telemetry post top 205 -> 140), none paid: 'post sinks' needed
  'beside' verified first in the same life and its 2 s clip window closed before any check. Fixes: all grounded steps about the current
  object pay in any order; clip conditions are verified against an anchor (first clear view of the object in this life, >= 0.8 size;
  lives reset the course) so a pound stays verifiable; probes pick the furthest step 70% of the time; the change rule says judge height
  against fixed things, not screen size (E28b paid one anchored 'sinks' on a camera-distance difference). E28 collapsed after System 2's
  45-min revision turned step 0 into a coin-counter step: stage >= 1 handed the castle grounds to the learner (83%/56% of time there,
  course 21/24 -> 6/24), and PPO had been training on the base's castle actions with the learner's log-probs. Now the base drives
  everywhere off-course unless the chain is released, and PPO rows are on only where the learner acted (11ad49e). Pounds on the post so
  far: ~1 per 24-48 course episodes per arm with the explorer. Restarting every ~45 min to ship fixes has kept any run under ~1 h of
  continuous learning; E29 (11ad49e, ../agent_run23, from E28's start policies) is meant to run for hours.
- 14:00-19:30: MEASURED on the 4 filmed real pounds: Luna confirms 0/16 two-frame 'post sinks' pairs (camera, Chomp, Mario hide a one-
  third height change) but 'Mario stands on top of the wooden post' on 3/4 pound frames and 0/12 before/after/control frames. -> AUTHOR
  rule: prefer facts one frame shows; Luna re-authored the Chomp chain (runs/c3/chain3.json: next to post -> on top -> ground-pound pose
  above -> lands crouched on post -> gate open -> next to star -> stars+1). Also: releasing the base on 'no progress on step 0' handed the
  castle to the learner when a revision made step 0 undetectable (release now needs no progress on any step); DINOv3 loaded lazily in
  bfloat16 in a thread flipped torch's global default dtype (load float32 then cast); one pending check per env with ~12 s latency hid
  the 1-2 s on-top moments (probes: up to 3 in flight, least-achieved step, every 10 ticks); Luna answered true against its own reason
  ('crouched beside the post') -> the look asks for the description first (recheck: pose-above 47 -> 18 true, lands-crouched 4 -> 0).
  E34a (best so far): course 51/54, post reached 51/51, 166 near-post ticks per episode, on top in 27 episodes, 101 pounds near the
  post, 1 real pound on it. E35 (507d759, ../agent_run28) continues E34 with the reason-first look. Disk: unused HF models deleted
  (~65 GB), monitors keep the newest 150 films per arm.
- 19:30-22:30: E35a (96 episodes): post reached 90/91 course episodes, Mario on top in 45, 295 pounds within 300 units, 2 real pounds
  on the post. 31/34 'on top' arrivals are passes over the top mid-jump (~2 ticks above it); pounds mostly start 100-300 units away.
  Less exploration near the objective hurt (E36b floor .1/stay .3: on top 1/27, 26 pounds near vs floor .25/.5). System 2's 90-min
  revision again reintroduced a two-frame step ('post visibly driven lower', paid 5x vs 2 real pounds) and 'gate open' (2x, no
  release): revisions are off (--revise 0) until a revision cannot add unverifiable steps. A shadow cue in the look did not
  discriminate near misses (1/12 vs 2/12). E37: both arms from E35a, fixed chain3, explorer 0.2 / 0.3.
- Built but not run in-game: `--explore RATE` archives and mutates 8-30 tick near-objective segments, replays them without PPO ratios, and retains them for SIL; CPU tests only. The old frontier duration flag is now `--frontier-explore`.

Known dead weight: the world-model `Return`/`Frontier` path substitutes actions and records the policy's log-prob (wrong behaviour
policy for PPO); do not combine it with --learn.

## This session (runs/k1; every run stopped)
- Phase 1 (17:36-18:00 CDT, runs/k1/real, control): REAL (own coin increments) and CONTROL (shuffled coins) from runs/t1/real/policy.pt,
  24 envs, 9,000-tick episodes, reader v4, coin 1 / star 50 / death 5. Purpose: first learning + frames for the reader. Found by looking
  (runs/k1/hud/sheet_k1.png): reader v4 misread 8 of 30 in-course frames (labels had 1-14 examples of most digits) and the agent spends
  nearly all its course time in the brown elevator pit the s1 rounds taught the habits, which holds ~5 coins.
- Reader v5 (runs/k1/hud/reader_v5.pt): +716 late in-course frames labelled by System 2 (rule-free sheets), fit on 2,244 frames: 29/30 by
  eye on random in-course frames (v4 22/30; System 2 itself 28/30). Held-out coin value 79%, dominated by label noise (System 2 writes
  coins 0 where no counter is drawn) and the rare glyphs 6-9; refit as the agent's counts grow (hud.py sample --course, label --plain, fit).
- Phase 2 (18:00-18:45 CDT, runs/k1/real2, control2): from the phase-1 checkpoints (runs/k1/ck/*_p1.pt), 18,000-tick episodes, reader v5,
  System 2's weights from the route-free brief (runs/k1/objective.json: coins 0.1, star 10, life -1 -> normalized coin 1 / star 100 /
  death 10; entry 5 once per episode), paid increments capped at 3 per agreed reading. Seeds 22001/22002, 24 envs each, one GPU each.
- Phase 2 at 30 min: REAL2 visits are long now (p90 8,877 ticks: reader v5 holds), 128 pickups in 96k course ticks (0.5-1.0 per
  course-minute; the phase-1 "3-6 per minute" was inflated by flicker-short visits), max coins per visit 6, course_y_max median 510: the
  agent stays at the pit entrance with coins in view and does not walk to them (runs/k1/hud/sheet_real2.png). CONTROL2 degenerated (0 envs
  in the course at 30 min, 48 moat deaths vs 24): stopped; the frozen parent is the control from here.
- FRONT (18:33-18:45 CDT, runs/k1/front, GPU 2, seed 22003, same phase-1 checkpoint as REAL2): PPO on coins as REAL2 plus the world-model
  frontier (return with commit 8 to rarely visited remembered cells within quasimetric 40 after 30 s in the course, 150 ticks of random own
  chunks, System 2 choosing among thumbnails once new cells exist; the course gate is the reader's own flag). The frontier's pads are
  recorded as the policy's own samples, so PPO pulls the policy toward returns that pay coins.
- REWARD EXPLOIT FOUND AT 45 MIN (18:45): REAL2 visits with 197 and 80 paid increments while the count never passed 6 and no star came.
  The reader alternates 6/0 or 2/3 at particular spots (env 16: 222 changes in 668 readings) and the Task's rule "the baseline drops after
  30 ticks of a lower reading" re-paid every rise, so PPO learned to stand where the reader flickers (the standing-still frames in
  sheet_real2.png). Fix (4d15ea1): the baseline never drops inside a visit; a rise above the cap (3) is accepted only after 30 ticks. Every
  coin-trained checkpoint (t1/real, phase 1, phase 2) is suspect, so phase 3 restarts from the habits.
- Phase 3 (from 18:52 CDT): REAL3 (runs/k1/real3, GPU 1, seed 23001) = PPO on coins from runs/s1/r5a; FRONT2 (runs/k1/front2, GPU 2, seed
  23002) = the same plus the world-model frontier and System 2 chooser. Same reader v5, weights, 18,000-tick episodes.
- Reader v6 (runs/k1/hud/reader_v6.pt, 19:12): +570 frames at reading-change points of the phase-1/2 runs labelled by System 2. On those
  hard frames it agrees with System 2 87% (v5 65%) and changes its reading between consecutive frames 38% of the time, the rate at which
  System 2 says the count truly changes there (40%); v5 62%. Held-out coin value 83.5% (label noise remains).
- Phase 3b (from ~19:20 CDT): REAL4 (runs/k1/real4, GPU 1, seed 24001) and FRONT3 (runs/k1/front3, GPU 2, seed 24002) continue from the
  phase-3 checkpoints (runs/k1/ck/real3_end.pt, front2_end.pt; 12 min each) with reader v6, all else as phase 3.
- FRONT3 had been launched on the 2080 Ti by a shell-chain mistake (the export reached only the first background job); relaunched as
  FRONT4 on the free 4090 (19:40).
- REAL4 at 45 min (20:25): 38 visits up to 15,170 ticks, 224,000 course ticks, 0 coins, 15 deaths in 24 episodes: the agent stands still
  against a grassy wall for whole visits (runs/k1/hud/sheet_real4.png). The death weight System 2 chose (10 coins per life) made the
  "avoid dying" agent again (the 09-27 lesson, then at -20). FRONT4 at 40 min: 65 pickups in 132k course ticks (0.25-0.40 per course-
  minute), max 8 coins per visit, course_y_max up to 1,457, 30 deaths in 24 episodes, ~10 frontier trips and ~10 System 2 choices per
  minute; it also latches false course visits while swimming in the castle moat (reader course flag on the power meter).
- System 2 revised its weights from that outcome (runs/k1/objective2.json): coins 1, star 10, life lost 0.1, "reduce the life penalty so
  exploration beats hiding". Phase 4 (from 20:35): REAL5 (runs/k1/real5, PCI 1, seed 25001, from r5a) and FRONT5 (runs/k1/front5, PCI 2,
  seed 25002, from FRONT4's checkpoint) on those weights, reader v6.
- FRONT5 (from FRONT4's checkpoint) never reached the course (0 of 24 envs at 15 min, 2-8 in the castle, the rest on the grounds): 45 min
  of PPO under the 10-coin death weight with frontier pads recorded as own actions had destroyed the castle chain. Stopped at 21:05. The
  frontier line restarts from the habits when a GPU is free.
- Coin head (runs/k1/hud/coin_v1.pt, scripts/object.py): System 2 boxes "the nearest coin" on 994 own frames (random in-course frames: 6%
  have a coin; frames 1-3 decisions before an own pickup: 19%); 140 boxes; held-out F1 0.77 at threshold 0.15, median box error 3.6 px
  (runs/k1/hud/sheet_coinboxes.png: the boxes are right, and the pit floor holds coins the agent walks past). Fires on 0 of 30 random
  frames (conservative).
- APPROACH (from 21:07, runs/k1/appr, PCI 2, seed 26001, from r5a): REAL5's recipe plus the approach term (play.py --approach: 0.05 per px
  of growth of the nearest coin since the last pickup, at most 8 px per tick; the s1 mechanism).
- Killed by the owner at 21:35 (all runs stopped, no game processes left). Last numbers: REAL5 at 31 min 0.24 pickups per course-minute,
  max 8 coins per visit, one episode to y 2,345 (above the remembered 2,140), 8 deaths in 12 episodes; APPROACH at 13 min, too early.
  No frozen evaluation was run. Stars: 0.
- Owner's questions and the answers given (21:20-21:40): with infinite compute the code as it stands gets at most the 100-coin star (and
  only with the reader relabel loop automated); the five precision stars have no success generator. What changes that: (1) return that
  works at any range (graph over remembered cells with measured hop reliabilities, hop controller practised on its own trips; the one
  number: arrival at any remembered cell, target 60%+), (2) an archive of every new cell with the trajectory that reached it, explored by
  return-then-explore, so first successes (on the post, holding the King) are new cells kept for being new, not events anyone labels,
  (3) the policy trained on its own archive (self-imitation to cells) plus PPO on the counters, (4) the reader relabel loop automated.
  Other games: nothing per game in the loop; damage numbers play the role of coins; hard parts are real-time-only experience, tick rate
  against humans, non-stationary opponents.

Frozen evaluation: runs/k1/eval.sh <gpu> <seed> <minutes> <reader> name=policy ... (12 envs per arm in parallel, 18,000-tick episodes,
visits by the reader; hud.py score has System 2 read visit-end frames; stars from Milestones).

## Facts still true (measured earlier, details in git)
- Habits r5a reach the course ~85% of episodes; course entry median 1,600 ticks; ~0.6 deaths per 4,500-tick episode; memory tops at y 2,140
  (summit 4,242); nobody has climbed the mountain in 49 game-hours of habit play.
- World model + quasimetric return (couch/agent/world.py, runs/w3/new/world_dyn.pt --commit 8): return to a remembered view 800-4,000 units
  away 42.0/37.8% vs habit 16.0/18.7 vs shuffled 10.2/11.8 (compass ceiling 62%); far arrivals 4-7%; one round of own practice gave no gain
  over a same-seed refit. Frontier by local novelty explores no more than habits; goal-directed travel explores 2.5x more.
- System 2 (GPT-6 Luna via Codex): names visible targets (precision 0.92 with a second look), reads HUD digits off whole frames, cannot judge
  height, landings or progress in terrain, cannot navigate.
- The one-star hand-written recipe (09-26) took 33/288 stars in real time; rejected by the owner as memorisation; the real-time fleet
  (RtFleet --warm, p99 45 ms) and its lessons stay.

## Not to restart (measured dead ends; details in git history)
Dreamer/RSSM mind, view graphs, route replay, maps/SfM/relocalisers, VLM progress rankings, RND/novelty rewards, PPO on self-set drill
rewards, hindsight goal imitation, S2-labelled landing heads, success-gated planning, VLM direct motor control, NitroGen, head-spread
exploration, dynamics backprop through a consequence model, screen-space raised-landing labels, AWR policy extraction from undirected data,
frontier by local novelty, the screen-point goal stack as a whole (M + actor plateaued at 13-17% go hits, 0 post pounds, flat learning curve).

## Artifacts (runs/ is gitignored)
Policies: runs/s1/r5a (habits), runs/t1/real (26 min coin PPO), runs/k1/* (this session). Reader: runs/t1/hud/reader.pt (v4), labels
runs/t1/hud/labels*.json, frames runs/t1/hud/frames.npz. World: runs/w1/prep, runs/w3/new/world_dyn.pt, runs/w2/critic.pt. Feet head
runs/s2/spot/mario_v2.pt. Caches for the world model: runs/s3/cache, runs/e2/learn/cache, runs/a1/cache.
