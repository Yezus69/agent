# Idea queue

Ideas that arrive while a question is protected, whether from the owner, an agent or a paper. Add one entry per idea: the date,
who raised it, two or three sentences, and the `scripts/lab.py prior` hits that look related. When an idea arrives, answer in at most five lines: the
idea in one sentence, the top `scripts/lab.py prior` hits, whether it bears on Q1 (if it improves a card not yet launched, it is
an amendment, not a queue entry), and the date it will be discussed. The queue is read at every verdict (each new R### row) and
when the window closes.

- **2026-10-26, owner request (after D018): a learner that changes how the agent moves from its own outcomes.** Proposal in
  `lab/proposals/2026-10-26-foothold-critic.md` (evidence and the three designs in `runs/lab/proposals/2026-10-26-motor/`): a
  contrastive "foothold" critic trained on forced 2-s pad chunks, labelled by where the own foot head next stands, scoring the
  planner's chunks. Odds by its authors: offline pre-check passes 0.4, primary rises 0.15, visible BoB progress at most 0.05.
  Prior hits: GCSL (8 tries), x1K scorer K, cf2 landing head, R006, the 10-17 forced-row rule. Closed 10-26 by the owner after
  its offline pre-check failed (R052 VN); no live run.

- **2026-10-26, owner: GPT-6.1 Terra as Q3's thinker** ("the sweet spot between luna and sol"). Listed by Codex as
  `gpt-6.1-terra` the same day. Not mid-C0-a: C0-a is the frozen arm's read on Sol (D021). After C0-a, a head-to-head on
  C0-a's own recorded prompts (same frames; answer age, failures, agreement with Sol, sense of place on a looked-at sheet),
  about 1 point; the owner picks the thinker before C1. Prior: Luna as player had no sense of place (FAILED.md); no Terra rows.

- **2026-10-26, owner: two papers.** (1) DITTO (arXiv 2302.03086, Oxford 2023): fit a world model, roll the policy out inside
  it from expert start states, and reward each step by latent closeness to the expert's trajectory; matches experts on Atari
  offline. Expert demos are H2-forbidden; the legal form imitates the agent's own successes in imagination. Prior: RSSM "mind"
  (imagination AC + SIL, 0), imagination of rare events (raised goals p 0.005 vs 2.5% real, 09-28), SIL never imitates what is
  never paid, Dyn never modelled air, contact or water (R008); the dense latent reward overlaps the hindsight reach head R in
  Q3-body-learn2. (2) Spiced self-play (arXiv 2606.19370, CoRL 2026): PPO self-play with a sparse goal reward plus a KL penalty
  (lambda 0.075) toward a behaviour-cloning policy fit to 30 min of human driving; at-fault collisions with human replays 2.1%
  -> 0.6% after 20B self-play transitions. Human data is H2-forbidden; the legal anchor is a KL toward the thinker's commands
  or the agent's own earlier policy (prior: D2-D4 parent anchoring kept the castle 23/24, 09-28). Neither changes the running
  card; read at its verdict.

- **2026-10-26, owner: biological learning for a persistent general game agent.** Primary-source synthesis and reuse audit in
  `docs/BIOLOGICAL_LEARNING.md`: recurring functions are closed-loop sensorimotor control, selective credit, several memory
  timescales, and preserved adaptability; no complete universal biological learning algorithm is known. The narrow candidate
  is to repair the measured local action-credit bottleneck while retaining the world model, search, thinker and one continuing
  learner; research does not amend Q3 or launch a card. Prior hits: credit 50, world model 30, replay 41, novelty 32;
  eligibility/plasticity have no literal hits, which does not establish novelty; especially R010, R019, R020, R052 and R073.
  Read at the next verdict; no run or verdict date was scheduled by this research. Owner permits deletion only of paths the
  owner names with an override; no paths were named and nothing was deleted.
  Read at R087 (10-27): persistent state already repaired; retained-play audit identifies disconnected sensory/choice learning,
  broad delayed grades and candidate/execution mismatch. AUC instrument repaired; no new learner or gameplay run launched.
  Follow-through at R088/R091: executed-prefix learner path passes synthetic/integration checks, but exact visual target/body
  triplets fail and complete RT action intervals are unavailable. Real updates/control stay disabled; no new fleet run.
  Follow-through at R105/R106/R107: retrospective visible-body/fixed-reference sense passed the larger four-body audit;
  native history retained every pad and duration through queued input and dropped images. Real-label motor fitting failed
  held-body improvement despite low training error and changed choices. All diagnostic states retained with gates off;
  original lifetime unchanged. No learner fleet or new architecture is queued; online sensing/duration-aware control and
  useful-action generalization remain unestablished. Exact result and trace are in `runs/lab/Q3-motor-local/20261027-114414`.

- **2026-10-27, owner: Genie 4 and prompt-created robot practice environments.** Read the official announcement today:
  https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/ . DeepMind reports more realistic interactive
  simulation, native audio and a Gemini-directed humanoid simulation, while listing complex physical interactions, spatial
  accuracy and long-term consistency as unresolved. The engineering opportunity is broad scenario generation; visual quality
  alone does not establish policy transfer to real robots. Prior: `lab.py prior consequence`, `Dyn`, `continuous`; R010's
  predictive gain without useful control and the earlier RSSM lineage. Relevant to the long-term simulator supply, not a change
  to Q3 or permission to import gameplay/teleoperation pretraining. Discussed today; reviewed alongside the continuous-learning
  instrument verdict. No simulator switch, model import or new game is proposed by this entry.
  Read at R114 (10-27): direct future-token prediction trained from own action consequences failed all three seeds against
  frozen and action-shuffled copies. More convincing rendered futures would still need an independent test that actions cause
  the right outcomes; visual quality is not the missing evidence supplied by this result.
  Read at R118-R121 (10-27): a real action-duration defect is repaired, but isolated forward prediction and inverse motion
  probes remain negative. The next diagnostic checks whether adjacent-frame motion preserves action effects erased or
  confused by endpoint correspondence; no simulator import or new direction follows from these negatives.
  Read at R123/R127 (10-27): adjacent motion exposes a repeatable action effect, and a compact forward learner generalizes
  to938 fresh clips on eight new bodies (1s rank0.64136 vs frozen0.5, shuffled0.49811..0.53135). Useful game control and robot
  transfer remain unestablished. Read at R126/R128: production checks and full native source/continuation audit pass; all2361rows trace to own pixels and applied pads. Control remains off; no game-skill or robot-transfer claim.

Read at R131/R133/R134 (10-27): biological-learning follow-through now reaches executed pads and retained updates without grades. Realized remembered-motion error falls11.0percent vs frozen and22.8percent vs matched action-shuffle, but no7→12minute gain, no registered full-curve pass and no useful-gameplay/retention pass. Prior navigation achieves2/8castle entries vs0/8motion arms. The remaining goal-preference gap is explicit; no new architecture, simulator, rule or protected-question change was launched. All old and new learned state remains.

Read at R137/R150/R152/R153 (10-27): independent goal alternatives now receive exact own-attempt feedback, change actual pads and persist across provider changes/restarts. Frozen water rates88.72prior,92.68middle,95.66final,98.27shuffled/hour do not demonstrate improvement; allstars0. Onlytwo original negative outcomes supplied nonzero learning. Local/Claude progress probes did not repair feedback supply, and a held-body completion predictor failed against context-only/shuffled controls; none of those diagnostic weights or new labels were promoted. Explicit objective-credit wiring is repaired and tested, but no actual positive objective has validated it. The surviving inference from the biological synthesis is still the distinction between consequence prediction, goal executability and useful objective value. No new architecture or direction follows automatically from these negatives; all state and evidence remain.

Read at R183/R184 (10-28): the biological-learning and action-effect proposals still do not supply a complete solution. An action-conditioned posterior target inflated the current command-classification diagnostic; an observation-only replacement improved future prediction after200 full updates but failed its short-horizon gate, and actual frozen gameplay regressed (castle24/32parent versus14/32visual,15/32shuffled). This does not establish a common biological learning algorithm, object interaction, better control or a star. No new idea is queued automatically; no question or charter change. All weights and clips remain; candidate training has ended, and existing defaults/baselines are retained.

Read at R186–R189 (10-28): the core prerequisite loop now sends own visually confirmed local outcomes into shared motor weights and actual later pads. R189 supplies12clean acquisitions/20body-minutes and an exact causal-prefix/hold-learning trace; this passes its instrument supply gate only. Frozen programs-off gameplay is the next test. The biological synthesis still does not establish objective utility, reliable skill chaining, general transfer or a star. No queued paper or proposal changes Q3 or the charter.

Read at R190 (10-28): frozen programs-off gameplay rejects a useful final advantage despite R189 feedback-to-pad trace. Final12local judgments versus shuffled15, castle2/8 versus original7/8, allstars0; local attainment is often undone. Every condition-event arm is under20events, and one clear semantic judgment error is audited. No paper, new architecture, question change, promotion or longer run follows automatically. All evidence and learned states remain; no experiment is running.

Read at R191/R192 (10-29): the owner supplied a motor-preparation/null-space video. Primary sources and the distinction
between preparation, execution and learning are recorded in docs/BIOLOGICAL_LEARNING.md. Prior hits include R119/R120 timed
recurrence, R152 completion sensing and R190 failed prerequisite learning. The concrete amendment is retirement of an attained
goal plus rejection of stale prepared plans; no new learning architecture or rule follows from the analogy. A null-memory
exception broke the first read; the clean rerun preserves all weights and has castle 3/8 versus control2/8 and navigator6/8,
all stars0. Useful-player requirement fails; small effects unresolved. Retained-data action swaps remove no Q accuracy, and
negative outcomes do not reach motor gradients. No queued idea authorizes more training or changes Q3/the charter.

- **2026-10-29, owner request after R218: one learner, one reward.** Proposal `lab/proposals/2026-10-29-one-learner.md`: delete the
  add-ons built since R177 (hands, practice engine, chooser, wander, drives), rebuild R177's learner from aad2d05e, and replace the
  farmed new-scene reward with a progress sense trained on gpt-6.1-terra's pairwise judgements of the agent's own frames (reward =
  progress difference, so loops pay zero; the policy's own high-reward frames re-judged). Step 1 is a ceiling test of Terra's
  in-course progress judgement on recorded own frames (bars fixed in the proposal); no build if it fails. Prior hits: A31/T43
  (castle 263/1,401 vs 5/1,164, AWR credit defect), A33 n1 (power-on to the Chomp, 776 pounds near the post, 2 hits), FAILED.md
  "S2 as a dense judge of clip pairs", "Potential-ranked frame goals" (0.17 inside Bob-omb), "Rewards from a learned reader or
  verifier without guards". Awaiting the owner's decisions listed in the proposal.

- **2026-11-02, review of one (claude-opus-5-5), after the owner restated (16:30) "Planning by search is needed ... wm should have
  long horizon that actually helps and matters given our compute".** Search in one barely chooses: across R354/R356 the 64 imagined
  futures differ by 0.002-0.011 pay units, under the planner's fixed 0.05 floor, so the search half mostly replays its policy
  (R350's search gain, frontier 7 vs 5 of 32, was measured before the floor existed). Next, one change at a time after O3-run's
  verdict: (1) search selects on the critic's own advantage scale instead of a fixed floor, read as frozen search vs policy on the
  same checkpoint; (2) imagination as long as the world model stays accurate (executed-vs-shuffled AUC 0.89 at 5.1 s now);
  (3) hand-set pieces cut where a learned one does the job; (4) M live (the learner is replay-ratio-bound at 4.1 of S's 11.6
  updates/s). Prior: A32 MuZero-style search (10-04), A42 64-proposal planner without a policy (10-20), A05 imagination AC (08-18);
  R323 search worse than habit; R351 floor added. Read at O3-run's verdict.

- **2026-11-02 night, owner (after R359/R361): search inside training as in AlphaZero/MuZero; practice at the frontier; precise
  acts; past and future information; all stars; the infinite-compute bar.** His words: "planning and search needs to be part of
  the training. search improves results, look at muzero or alpha zero"; "death going down is not a good metric"; "for chomp star
  you need to do precise actions and you need to plan for that. our agent needs to learn fast and practice at frontier as much as
  possible. planning needs past info and future info"; "Given infinite compute to our system, it should get all stars". Dig on
  O3-run's recorded play (runs/lab/O3-run/20261102-160902/post_dig_{learn,control}.json, telemetry for evaluation only): 0.11% of
  course time within 300 u of the post (control 0.07%); visits 0.6 s median, 657 of 681 end by walking away; 3 of 412 course
  deaths within 300 u; 109 s from course entry to the post; ground pounds 48 per course-hour but none within 60 u of the post and
  one within 150 u; 30 stake-top landings of 0.2 s, 28 fell or walked off; Terra named Z in 468 of 1,243 button answers, but one's
  planner cancels its suggestions by importance weights unless the world model already scores them higher (plan(): w = softmax(f
  + corr)), and the model has never seen a pound on the post. Prior: T45/A32 MuZero-style slice (10-04, killed at 30 min on a
  model gate, code lost); v3 already searches every move and trains the policy toward the search's choice (AlphaZero's loop
  without a tree, reanalyse or search-bootstrapped values), 20 live minutes so far; R328-R335, the only five pounds on the post,
  came from Terra's buttons carried out at the post on a frozen habit; T03/T23/R214 return-then-explore variants. Bears on Q4
  directly: the frontier cannot climb while practice there is 0.1% of play. Discussed 11-02 night.

- **2026-11-05, claude-opus-5-5 (from O13-train's pads): the policy turns the camera on most ticks.** Press rates per tick at
  the end of O13-train: C-left 0.21, C-down 0.19, C-right 0.15, C-up 0.07 (A 0.24, Z 0.13); the contact sheets of post-top stays
  show the view swinging and zooming while Mario stands on the top. In SM64 the stick is camera-relative, so constant turns change
  what every stick press means, and frame-based senses (progress, own pay) move with the view - R182's novelty drive paid views
  made by turning. Test before any fix: credit to C presses minus no press in the advantage and own pay (R273's hack meter) on
  O13-train's replay; then, if camera presses are paid, an effort prior on presses for every button (general, no per-game rule).
  Prior hits: R182 (view-turning hijacked novelty), R195 (button-contingency sense), R273 (hack meter stayed negative in squirrel).
  First check (11-05 14:50, O13-train's replay, evaluation only): own pay is not paid for camera turns - 3.9 camera presses in
  the 1 s before own-pay rows vs 4.9 before any row (own pay is small and frequent: 20 percent of rows). The turns look like
  unsuppressed noise, not a hack; the open question is what they cost precise control.

- **2026-11-05, claude-opus-5-5 (after R413): give the policy its own recent presses (an efference copy).** The policy cannot
  tell standing on the post top from flying above it (P(Z) AUC 0.49), and letting self-imitation and inverse dynamics shape the
  trunk did not change that in 40 minutes (R413): the trunk memorised the vault's ~120 step windows. "A was pressed 0.2-0.5 s ago"
  is the same cue in every instance, so a rule learned from rare successes would carry to new moments instead of being memorised;
  every game with jumps, combos or dodge timing has the same need. Cost: the policy head is called in 12 places, so this is a
  deliberate change with its own offline test (P(Z) AUC on never-imitated moments, as R413), not a run-night edit. Prior hits:
  R052 (chunk critic memorised), R413, R168-R170 (self-imitation of own randomness).

- **2026-11-05 night (claude, from building star progression, D056) - name the star a body took from its own screen, not from
  its milestone.** Thinker.took() records as held the star of the body's milestone when its star counter rises; a different star
  taken by accident (a red-coin star while working on the Chomp) would be filed under the wrong name, and that body would be sent
  back to a star it holds (re-taking a held star never raises the counter). The life that ends at a star already gets Terra's
  first zoom (priority 1e6), and the game shows the star's name on screen, so the zoom can return the star's name at no extra call;
  until then the milestone's star stands in. Matters once bodies work on more than one star at a time.

- **2026-11-06 08:00, owner - SAM 3 + Terra names.** In training, Terra names what is on screen and SAM 3 turns the names into
  masks. Masks and names train the agent's own heads, including an outcome sense of which object an action changed (e.g. the
  post sinking after a pound). Frozen play uses neither Terra nor SAM 3 (H7). Prior art: OWLv2 entity tracks found 0 of 1,215
  real on-top ticks at confidence >= 0.3 (A45, 10-22); body/object masks + SLAM were built and deleted the same day (A47). Both
  were run-time inputs or hand rewards, not distilled targets. First test, 0 Codex, offline: SAM 3 on about 200 stored frames
  around post pounds (does it segment the post, the Chomp and Mario, and does the post's mask shrink?), plus a DINOv3-token probe
  of a sunk vs a raised post. `scripts/lab.py prior SAM segmentation masks objects`: 0 hits (A45 and A47 are in
  runs/review_2026-10-25/CATALOGUE.md).
  11-06 10:45 update, R431: the agent's own DINOv3 tokens already read on the post top vs beside (0.973) and in the air vs standing
  (0.911) on full frames; finer DINOv3 adds +0.01-0.02. Perception is not the gap for these facts, so SAM 3 is not needed for them;
  its only open use would be an effect sense (what changed), which the agent's own world model on these tokens should try first.
- **2026-11-08, claude-opus-5-5 (after R484): a sense of persistent world changes the agent causes, as pay and as credit.** Rare
  pays (stars, once per learner-hour) only choose; skills need dense own signals. Every step toward the Chomp star changes the
  world for good (the post sinks 65 u per pound, the Chomp leaves, the gate breaks), as do most of the 120 stars and Bloodborne's
  bosses and shortcuts. The release is plain in the agent's own tokens (R477: AUC 0.99 position-matched, 3 lives); a raw
  same-place token distance does not fire on it (1.00 vs 1.11 between frames 3 s apart), so the sense must learn what persists
  in a familiar place. An oracle pound pay doubled pounds (R468). Prior: curiosity paid for new views was hijacked (R193-R198),
  button contingency fired on jumps (R195). First test offline on R431's full-frame capture: fires on pounds, release, coins,
  not on camera turns or new places.
- **2026-11-08, claude-opus-5-5 (after R484): learn 'bring what I see to me' by hindsight from all own motion.** Every time a
  visible thing ends up next to Mario, the pushes before are a reach example (thousands per hour); the one-shot star memory
  (net.fast_star) then only picks the target, replacing the hand-written reflex. Prior: learned stick servo 58-60 percent of
  1-s motion within 45 degrees vs random 34-37 (09-24, 10-16); image goals +5-7 points; target pixels switch identity (R088).

- **2026-11-08 night, owner: the core truth of how life learned without a teacher, turned into code.** His words: "think of the
  very first biological structure ... It didn't had any teacher superior than it ... figure that core deep truth ... out and
  convert that into code for our game playing agent." Answer (claude-opus-5-5): nothing is taught; whatever keeps existing,
  exists; Price's equation (the change of an average trait = its covariance with copies left) needs heritable variation,
  selection by the real consequence of whole lives, and copying of the winner. The agent had none: 32 identical bodies (Fisher:
  fitness rises at the rate of its heritable variance, ours is zero), credit only for the 33 s before a pay, no copying of what
  succeeded. Built (3e9009ad): per-body genomes (4 low-rank rules on policy logits, planner proposals and practice move values),
  copied only by stars the body reads off its own HUD; control copies random bodies. Prior: `lab.py prior evolution population
  PBT genetic neuroevolution fitness darwin` 0 hits; the 50-architecture catalogue has no population selection; BIOLOGICAL_LEARNING
  (10-26) said an outer evolutionary loop should wait until an inner loop learns (the coin learner now does, R473/R474). Running
  as O67-evolve (11-08 19:44) and its continuations O68-O71; the frozen population read after the night is the read.

- **2026-11-09 morning, claude-opus-5-5 (after R495-R502): the act at the post needs its own outcome; the star's precursor
  cannot supply it.** Measured tonight: bodies reach within 300 units of the post in 72-76 percent of course lives (median
  ~48 s after entering) and stay a median 3 s; the own-star precursor (held-out AUC 1.0) reads 0.09 while they pound the post
  before a release, 0.55 just after, 0.84 before the star - it values the result, not the act - so steering by it (R495),
  paying it (R497, hacked) or ranking practice by it (R499) all failed. Two facts point at the next link: its sudden rises are
  the agent's own release detector (18 of 18 telemetry releases found, 18 of 21 events on one), and the post's sinking is in
  the agent's own tokens (R431, R477). Proposal: an instrumental loop at the post - the practice engine keeps bodies there
  (cheap retries), the outcome is sensed at the act's 1-3 s scale (post sank / release jump), and credit goes to the move that
  preceded it. Any learned sense used as a learner's pay must keep re-learning from current play (extinction: states the
  learner pushes into without the reward become zeros), or the learner games it (R497).

- **2026-11-09 afternoon, claude-opus-5-5 (after R508-R513, owner D061: the Summit star) - pooled generations of rarity-paid
  learners, then a capability at the mountain's foot if they stall.** Rarity of place (standardized trunk state, R505) paid to
  the learner is the only drive that moved the agent toward the summit (R510/R511, two seeds, reaches the foot), but one learner
  stalls there (R512) and the weights alone do not keep it (R513). Running: O90-gen1 and O91-extra (six learners: 1x/3x/10x pay,
  trust region 1-3, with and without rarity steering, longer practice). Next: merge the six over O90's start (merge_write.py,
  merge_novelty.py), weight the winning lever, chain generations, frozen-read each merged net. The same drive should carry the
  boss (holding King Bob-omb or a star appearing are rare states; a touched star pays 50). If two generations do not climb,
  look at the foot's sheets before building: a policy capped at logit RMS 1-3 over fixed features may not express the move that
  leaves the foot. Prior: R250 (white slope, 65 percent slide back), R256 (generic practice families hold no climb), Q4's one
  spiral-path crossing in 680 lives (R232-R238).

- **2026-11-09 evening, claude-fable-5-2 (after R516-R522, D062) - three builds the held-decision learner needs next, in
  order.** (1) Deep consolidation: the learner is a linear layer with a bias on a frozen trunk (net.fast_w, fast_w2, fast_b,
  fast_h); its trust region (3.0 RMS in all) is a ceiling, and the trunk's features were fit on dithered play. Move what the
  layer learned into the pi head and trunk by distilling on own states while subtracting it from the layer, so the played
  policy does not change at the hand-over; then let the trunk's own losses run on held-decision play. Prior: R336-R343 (eight
  defect classes of the joint learner), R413 (self-imitation memorised), the 11-02 feedback 'never freeze a learned part'.
  (2) A world model at the hold level: the old Dyn imagined 0.3-s chunks under a policy that re-drew every chunk, so candidate
  futures barely differed (R323, R449-R452). A hold of 1-3 s has a consequence large enough to model; fit it on held-decision
  play (which this evening's runs record as pads and frames, not trunk states - add a state dump first) and search over
  candidate holds at each switch. (3) Variability when nothing pays: a body long without pay keeps drawing from the same
  habit; raising the stick's temperature with time since the last pay is the run-and-tumble rule at the scale of minutes.
  Not built: each needs its own offline check first. `lab.py prior` on persistence, empowerment, options, METRA: 0 hits.

- **2026-11-10, claude-fable-5-2 (after R530-R542; the fork is answered for the lower mountain, R538) - what the pay sense
  still owes, in order.** The pooled learner with the far critic climbs what it is truly paid for; every pixel place pay
  so far is farmed through the first-person look (R539, O108-new), because nothing the agent senses says a look-around is
  not travel (R536, R542). Three routes, none built: (1) a reachability comparator in Savinov's sense - novelty only when
  no remembered frame of this life is within k seconds of own action, the comparator fit on own play with the pads as
  input, so that 'C-up then stick' is learned as staying; prior: R020 and P059 (temporal-distance novelty unfarmable but
  undirected, fresh-init PPO), R505/R518 (time-only positives destroy an embedding - a comparator with the Place sense as
  its place prior is the difference). (2) Own displacement as a sense: an inverse model from two frames and the pads
  between them to 'did the ground move under me', fit where the still rule gives certain zeros and long straight runs
  give certain non-zeros; the pay then integrates displacement, not view change. (3) The thinker as the judge of where a
  life got (Q4's ratified design, R237) feeding the new learner - H7 allows a teacher in training, D062 set it aside; the
  owner's call. Beside these: a deep actor fit centrally on the recorded states with the far critic's advantages, because
  the linear layer reaches its 3.0 cap within two hours of true pay (O109-told2).
