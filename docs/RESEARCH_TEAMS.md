# Competing architectures for one embodied learner

**The first required game result is a new, persistent star from a blank save.** A useful mechanism
must also explain what changes after a failed attempt and what carries over to a different approach.
Follow [AGENTS.md](../AGENTS.md). Read the [previous failures](FAILED.md) and the
[paired blank-save evidence](BLANK_SKILLS.md) before spending compute. Work only in SM64.

## The transfer question

A family wants French omelettes in an unfamiliar kitchen. What remembers who wants what? How does
the learner discover usable ingredients, recognize a missing tool, infer how the equipment responds,
and recover when its prediction fails? Can it use what it learned with a different pan? In another
game the surprise might be an unfamiliar move or a changing opponent. These are design questions.
A game result alone cannot establish transfer to physical manipulation or safe operation in a home.

## Teams and decisions

| Program | Claim to test |
| --- | --- |
| Physical prediction | Predictions about body motion and contact help select a correction despite camera changes. |
| Foundation model transfer | General pretrained knowledge materially improves the first attempt and can be revised through experience. |
| Learning to experiment | Learning from a deliberately chosen intervention improves the next decision at equal cost. |
| Memory and reasoning | Earlier evidence changes an appropriate response to an ambiguous observation while the original request persists. |
| Independent challenger | A rival account can explain or improve on the strongest result with fewer assumptions. |

The [program definitions](../scripts/star_programs.py) rotate authors across rounds. Each program owns a
hypothesis about the complete learner and one decisive implementation test. All start from the same
packet of prior evidence. No proposal has tools or another current proposal in its prompt. A separate
reviewer receives the sealed prediction and a competing perspective. When available the review also
receives the competing proposal. The reviewer identifies a counterexample, control and revision.

A build uses a fresh workspace and an assigned GPU. A lead challenge in
`round-NNNN/lead/build-PROGRAM.md` can release a build once its proposal is complete. An outstanding
peer review still goes to the builder and the selector. A locked test remains unchanged. The
selector must compare the surviving results, credit complementary discoveries and can reject every
candidate. Give the integrator the decisive prediction, executable artifact and negative evidence.
Compare an integrated candidate with its best individual contributor at matched experience and include
a memory or correction ablation. Record which prediction or decision changed through collaboration.
Count all proposals, attempts and shared data when comparing team cost. A larger team by itself
does not demonstrate improved research efficiency.

One field integrator holds the only game lease. It can change the execution architecture. It must
record the learner's own decisions, compare against a credible baseline and keep real-time decisions
separate from repeated commands. No game-specific controller, authored route, placement, old save
or model playing the game. Only verified unassisted practice may be used in training. Do not use
controls, exams, or held-out approaches to fit or promote a learner. A distinct evaluator sees
the raw batches first and writes `first_read.md` before access to the current field narrative. File
names can reveal conditions, so report any unblinding. A closing synthesis informs the next
question. Free prose is evidence. It cannot change the schedule, permissions, prices or launch code.

## What the player learns from a paid teacher

The research models design experiments. Only the lead can ask Gemini Helium or Claude Sonnet
to review the player's own training observations. Keep the player's objective separate from the
effect it expected on this attempt. Say when an input was random or the expectation is unknown.
Ask what changed, what would have continued without intervention, which prerequisite failed,
and what evidence would overturn that interpretation. Never request a route or controls.

1. Capture a short training batch with `stride=1`. Keep the original actions, wire, observations and
   verification records. Exclude controls, selection data and exams. Review lineage before export.
2. Use [teacher_frames.prepare](../scripts/teacher_frames.py) on a new evidence folder under
   `runs/lab/autonomy/paid-training`. Each clip stays inside one start. It retains the whole native
   image at every 100 ms decision, with numbers outside the image. The intervening pad follows its
   picture. No last pad appears without a subsequent observation.
3. Use [teacher_request.review](../scripts/teacher_request.py) with the objective, recorded activity, precise uncertainty
   and manual on the lead host. Reuse a verified answer to the same question. Never reissue a failed
   or incomplete request. Verify the receipt, page order, timeline and cited observations against the
   images. Review overlays and transitions at full cadence before accepting any temporal labels.
4. Report all calls, body-hours, cost and exclusions in the handoff. Keep responses out of the motor
   and of frozen evaluation. [Distillation](../scripts/distill_scenes.py) accepts only agreed categories
   from the two independent reviews in its annotation format. A diagnostic narrative requires separate
   verification. No teacher judgement establishes causation or earns a reward by itself.

For an active movement trial, show the same manual goal across different approaches. Include both
the consequence and the next opportunity to respond. [The action update](../scripts/learn_approach.py)
can use six signed retrospective estimates over 24 consecutive observations. Ask for visible object
evidence in the first picture only. Missing evidence and unjudgeable outcomes are explicit abstentions.
Never ask for a future input. The [player](../couch/brain/approach.py) learns an object query and the
estimated change in access for a candidate action. It uses a camera-relative ray, relative monocular
depth and the motion components along and across the ray. This model assumes a camera-relative stick
as described by the manual. It has no estimate of what lies behind an occluder.

Freeze the weights before collecting matched attempts. Apply the learned change before drawing the
action. Check the first difference in transmitted controls against the same preceding observations,
random draws and initial policy. Report the unmodified player, the true update and shuffled outcomes
on every launch. Keep the recorded outcome separate from a model's estimate of progress.

## Reading the campaign

The [dashboard](http://100.126.86.116:8765/) shows the roster and recoveries. Use the owner's
private network. The most recent recording may come from a prior round. The supervisor publishes
the field recording after it settles. Report frozen paced gameplay, new seeds, retention and latency
before any claim of competence. A practice result is a diagnostic.

The campaign lives in `runs/lab/stars/blank01`. Each round has a frozen `baseline.md`, a
`competition.json` roster and a public direction. The director can add a question under
`lead/JOB.md` before a downstream job starts, and record findings in `lead/debrief.md`. Keep
issues and evidence separate from instructions. The director can use a numbered `review-NN.md`
in an active builder's directory before a study is locked. Never change a locked protocol.

Each job has independent state, `attempt-NN` directories, original public responses and receipts.
For guarded Claude jobs, a returned public final answer is copied to
`runs/lab/autonomy/review-archive` before checking the receipt. The archive is outside the teams'
workspace and cannot supply a result to the supervisor. It contains no reasoning stream or tool log.
A rejected receipt records the failing check. A process interrupted before a final answer arrives
may leave no response to recover. Only verified deliveries go to the team. Delivery recovery
precedes any retry. The canonical experiment report and usage are published once. A failed attempt
may get one recovery. The old attempts remain. When gameplay already started, automatic field
recovery can only inspect it and produce a report in a fresh directory. It gets no executable.
Finished branches do not repeat when another fails. Missing or rejected evidence never proves a
gain. See [star_evidence.py](../scripts/star_evidence.py) for candidate lineage, ordinary reboot,
independent acceptance and evidence-bound rejection.

## Operations

- `agent-stars-watch.timer` checks work locally about every 30 seconds. `agent-stars-watch.service`
  uses a nonblocking supervisor lock. Job services have separate memory limits. The worker logs,
  `state.json` and `watch.json` distinguish active work, waiting, retries and unresolved failures.
- Claude Fable and Opus request a single tool-free Max research turn. The CLI can report additional
  turns. Preserve the reported count and verify completion, model identity, subscription, usage,
  permissions and absence of tools before accepting a response. An isolated, verified Sonnet refusal
  supplies no training data and does not halt unrelated jobs. The old tool-enabled Claude hold stays in place.
  Max preflight is a reserve check. Account credit settings are unchanged. Neon uses the signed-in
  Google plan with credits disabled. It implements, tests and audits in isolated workspaces. Model
  calls for research are separate from the player's inference.
- The timer checks capacity before dispatch. Leave at least 150 GB free and the existing subscription
  reserves intact. Work waits on unavailable capacity. A failed provider can be replaced on a text
  task. An integrity error holds collection. An entire round without any verified delivery requires
  investigation. The owner can pause new work with `blank01/STOP` or `runs/lab/autonomy/PAUSE`.
  Preserve active evidence. Never remove a hold just to make a status indicator green.
- Tests run without launching paid models. Use `PYTHONPATH=.:scripts ~/venvs/gpu/bin/python -B -m pytest
  -q scripts/test_star_*.py scripts/test_lab_*.py`. Avoid timing tests during real play.
