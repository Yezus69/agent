# AUTODIDACT CI guards

Run every invariant check from the repository root:

```console
python -m ci_guards.check
```

G1, G2, and G4 guard the new architecture under `src/autodidact/**`. G3's
external-data rule is intentionally repository-wide for first-party production
Python under `src/**` and `scripts/**`; `vendor`, `extern`, `third_party`,
`generated`, build, test, and fixture trees are explicitly excluded. G5 reads
`configs/acceptance.yaml` and acceptance test modules under `tests/`. New
architecture code cannot import `sm64rl` except from `autodidact.device`; this
is a migration boundary, not a legacy-code exception.

The guards use Python syntax trees, resolved imports, exact URL hosts, and
normalized dependency names. They do not use broad text searches. Unparsable
guarded Python fails the command.

## Extension contracts

- G1 requires the canonical four-field `Observation`, Pydantic's
  `extra="forbid"`, and adapter `read()` methods annotated with and returning
  that exact import. Adapter classes are identified by a device/adapter role,
  the device interface method set, or a device base class; unrelated readers
  are not observation boundaries. Every return and implicit fallthrough is
  checked, including local variables and conditional values.
- G2 treats all `sm64rl` APIs as emulator-internal. New device-internal modules
  can either live under an `_internal`, `_privileged`, `memory`, `native`, or
  `telemetry` path segment, or declare `__ci_privileged__ = True`. Imports of
  those modules and exact memory-read symbols are rejected outside `device`.
  Device code binds privileged imports privately; public and transitive facade
  re-exports fail. Literal `importlib.import_module` and `__import__` calls are
  resolved too. Public adapter classes may encapsulate private native imports.
- G3 freezes `EpisodeSource`, blocks dataset/media acquisition dependencies,
  static/dynamic imports, and external-gameplay hosts. `pyproject.toml` is
  parsed as TOML. Replay writers expose an explicit `*_shard` ingest entry
  point whose caller-supplied value must be validated, whose validation errors
  cannot be swallowed, and whose validated result must flow to persistence.
- G4 treats WP-10 as a hard phase boundary. Before
  `autodidact.culture.reward_registry` exists, any actor/world-model reward
  consumer fails. When WP-10 adds canonical `RegisteredReward` and
  `RewardRegistry` types, exact constructor/type-flow checks activate. Learner
  modules cannot acquire or invoke issuing capabilities through
  `RewardRegistry.issuer()`, legacy `RewardRegistry.resolve()`, or
  `RewardIssuer.issue()`; they can only aggregate registered rewards or
  materialize checked tensors through the canonical registry. Names such as
  `fake_reward_registry` carry no authority. Replay remains storage and is
  guarded by G3.
- G5 requires acceptance bounds in inferred build-plan test modules—including
  prefixed and split files—to originate from
  `ci_guards.acceptance.threshold(section, key)`. Operator polarity separates
  acceptance limits from domain checks such as `latency >= 0`.

## Static-analysis boundary

The guards fail closed on the explicit architecture APIs above, but they do
not pretend to prove arbitrary Python execution. Computed dynamic-import names
and runtime monkey-patching are outside G2's static model. G3 recognizes replay
persistence calls with write/save/dump/commit/publish semantics; a future
opaque native sink must be added deliberately. G4 recognizes canonical reward
classes and parameters annotated in the same function; computed receiver and
bound-method aliases are outside its lightweight type-flow model. G5 governs
assertion comparisons; a new acceptance-test mechanism must integrate the
canonical `threshold()` helper and add a focused guard fixture.

Focused red-team fixtures live in `tests/fixtures/ci_guards/red_team`. They are
excluded from the normal repository scan and are passed directly to individual
guards by `tests/test_ci_guards.py`.
