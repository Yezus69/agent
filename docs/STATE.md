# State (core, 2026-10-29): R192 no useful-player pass

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; these are C0 instruments, not B1/H5 passes.
No experiment is running. No learned policy has taken a star. No new checkpoint is promoted. All evidence/state remain.

## Owner request and evidence

- Owner requests a complete, sample-efficient general learner, exact learning-signal tracing, short first windows and no
  long buggy training. Supplied motor-preparation video is a research source, not a new rule or a discovered learning rule.
- Biological synthesis updated in docs/BIOLOGICAL_LEARNING.md with primary motor-preparation/input-driven-control sources.
  Preparation/null-space geometry describes execution; it does not supply plasticity, useful goals or causal action credit.
- R189's prerequisite learner retained245 rows/1960 updates;21 rows positive. Successful prefixes teach the shared motor;
  negative outcomes train a separate Q only. On real negative row790 every motor gradient is None.
- Retained R190 audit:868 known frozen windows/64 positives; Q AUC actual0.6676 vs action-swapped0.6696;
  action-advantage AUC0.49595. Final647/775 windows bypass Q. More Q influence or training is not supported by this audit.
- Goal swaps change median motor stick TV0.00324 vs0.23066 for feature swaps; this diagnoses sensitivity only.
  The judge's fixed visual reference is still absent from motor/Q inputs. Useful causal execution remains unestablished.

## Repairs and frozen gameplay

- scripts/experience.py gives each adopted goal an identity. An accepted matching completion retires active execution;
  revision checks reject plans/search prepared before completion. Old same-text goals cannot retire a later adoption.
  The retained navigator acts while the next goal is prepared. --retire-completed 0 supplies the historical comparison.
- R191 BR: initial frozen pair exposed pre-existing null judge replies poisoning future plan-memory formatting.
  Remaining programs-on read stopped immediately. Raw unknown replies are retained; presentation now handles non-dict
  evidence safely. Real failure records1280/1283 reach the planner with the fix and fail with old code.
- R192 VN instrument: clean full rerun,8 bodies x5 game-minutes/arm, seed951029; frozen weights/no admissions.
  Arms: retire/control/programs_on/legacy. Castle before first death3/2/3/6; painting1/0/1/5; course0/0/0/1; stars0 all.
  Local completions10/719,9/777,8/703; coverage227/719,223/777,227/703. Retire-control rateCI[-.20,.225]/body-minute.
  Water exits/hour exposed90.65/66.33/71.74/40.74; exposure15.223/18.995/15.053/5.892 water-minutes.
  Retire-control water-rateCI[-44.24,109.72]. Higher recovery rate does not establish reaching farther.
- Nine/five retirements in retire/programs_on, all stop same-goal execution at consumption; no reinstatement.
  Only8 expected stale-job rejections, no null-memory/runtime failures. Full and selected weight hashes unchanged.
  All4 gameplay sheets and14 retired clips inspected. Program-on1314 falsely calls an outdoor courtyard an indoor room;
  raw8 remains; sensitivity7. No human correction is fed to the learner. Some exits disappear2-3s after attainment;
  goal retirement arrives13.5-26.6s later. Fast attainment and reliable skill chaining remain absent.
- R192 misses the registered useful-player/retention requirement. Small effects remain unresolved in this eight-body
  pilot; it is not a powered learning negative. Paced lock-step is not H5. No new training run is justified or queued.
  R191 meter21to24 before stopped extra arm; R192 meter24to29. No question or charter changed. Owner pushes commits.

## Retained states and exact evidence

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt; lab/baselines.json keeps it.
- Unpromoted R189: runs/lab/Q3-experience-actuation/20261028-225904/learn/experience.pt plus .json/.words.pt.
  All models, optimizers, replay, immutable birth, shuffled twin, snapshots, notebook and saves remain untouched.
- R190: runs/lab/Q3-experience-frozen/20261028-232130; earlier failed frozen learning curve.
- R191: runs/lab/Q3-experience-retire/20261029-023457; complete pair and censored programs-on evidence.
- R192: runs/lab/Q3-experience-retire2/20261029-024439; read_result.py/read.json, gameplay.json and four sheets.
  read.json matches first3000 ticks for legacy; its raw3001 ticks remain. The snapshot commits are retained in git.
- Reviewer: runs/reviewer_20261029/experience/action_dependence.json; control_path_review.json;
  retirement_plumbing.json; null_memory_replay.json; Q3-experience-retire2_20261029-024439/review_summary.json.
  One builder and one independent reviewer; two review rounds per verdict; no toy learning test or new model training.
