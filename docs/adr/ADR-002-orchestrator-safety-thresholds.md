# ADR-002: Fail-closed orchestration and initial tripwire thresholds

- Status: accepted
- Date: 2026-08-30
- Scope: `autodidact.orchestrator`, `configs/acceptance.yaml`

## Context

WP-12 turns the architecture's seven tripwires into executable control-plane
policy. Their thresholds must have one reviewed source of truth, and a failed
protective action must not be mistaken for a handled alarm. The checked-in run
is not yet a live runtime: its boot record is uncertified and its
`runtime_factory` is unset.

## Decision

Keep every tripwire threshold in `configs/acceptance.yaml`. Judge drift (5%),
audit drift (10%), reward spikes (5x the 24-hour median), stuck detection (6
hours), discovery stall (4 hours), and P-ACT latency (35 ms p99) retain the
architecture's stated values. The collapse entropy floor is 3.0, matching the
actor seat in `configs/models.yaml`.

A first latency breach reduces emulator speed immediately. Three consecutive
breaches escalate one durable Alarm; continued high latency permits one
additional bounded reduction per three-sample window until the configured
speed floor. Clearing the breach resets persistence. This separates immediate
load protection from noisy alarm escalation.

Tripwire alarm identifiers are deterministic within a caller-issued incident
namespace. For each decision, the controller appends that decision's Alarm,
when present, before invoking its action. A failure in one decision does not
starve later independent safeguards. If any append or action fails, controller
state remains unchanged and the exact immutable evaluation stays pending; the
next observation retries the entire evaluation verbatim and then evaluates the
new metrics rather than dropping them. On process restart, controller
construction is a recovery barrier and replays a pending evaluation before it
returns. The controller requires a separate FULL-synchronous SQLite transition
store that stages content-digested evaluation bytes before callbacks and
atomically commits the new state only after they all succeed. An OS-held
single-writer lease prevents two live controllers from dispatching the same
transition. Action sinks must therefore be idempotent because already-successful
decisions can repeat across an ambiguous crash. A
state whose emulator speed is already below the configured floor is invalid
rather than silently increased by a latency response.

Day-cycle failures retry after the explicit bounded runtime retry interval.
Hourly retries contain only failed jobs; nightly retries resume at the first
incomplete job. A failed Director resume latches exclusive recovery work until
resume succeeds. This pending scheduler state is also process-local. Restart
and tripwire alarms require a caller-issued incident namespace unique to one
supervised process lifetime; the concrete runtime must allocate and persist
that identity rather than inventing it inside the controller.

The M0.5 control-plane thresholds require a six-hour soak, at least one
collection step and one gradient step, zero non-agent anchors, and no device
crashes. The live evaluator requires observation and action progress in every
durable interval after full flow begins, aggregate replay and gradient
progress, and a first interval in which collection, replay, and learning all
advance. Replay publication is shard-batched and a completed optimizer step
may legitimately remain in flight across the roughly ten-second evidence
cadence, so intermediate samples and the exact final adjacent interval do not
each require both counters to advance. Instead, immutable samples must prove
independent replay-publication and learner-update gaps of at most five minutes,
including each tail from the last observed progress to evaluation. Maximum-gap
proof uses the larger of wall-clock and monotonic elapsed time, while the
minimum six-hour span uses the smaller; both five-minute bounds must remain
strictly shorter than the soak. This is a bounded liveness contract, not an
aggregate-only substitute. The real runtime emits these samples and only
publishes the M0.5 receipt after the live evaluator accepts them.

## Consequences

Threshold changes require an ADR update and an acceptance-config diff; a
tripwire cannot disappear behind a runtime option. Hardware pressure causes a
bounded slowdown instead of silent overload. Alarm delivery may repeat an
idempotent action after an ambiguous callback failure, which is safer than
losing a halt, pause, or suspension. No smoke or soak is claimed until a
certified boot record and real runtime factory exist.
