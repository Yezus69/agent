# Contract boundary

The Python models and committed JSON Schemas in this directory are the shared
interfaces explicitly specified by section 3 of `docs/ARCHITECTURE.md`.
Application packages may depend on this package; this package must never
depend on them.

Nullable observation fields are always present in canonical JSON as `null`.
Goal place references are required; save-slot references may be null.
`context_sig`, thumbnail references, alarm tripwires, and alarm severity are
intentionally opaque nonblank strings because the architecture does not define
their internal formats. Detailed tripwire handling belongs in `Alarm.detail`
while `action_taken` remains the closed enum in section 3.7. All verdicts cite
at least one evidence item so that the same rule is visible in Python and JSON
Schema.

The models are frozen after construction so top-level fields cannot be
reassigned into an invalid state. They do not claim deep object immutability:
NumPy buffers and JSON parameter containers stay caller-owned. Producers must
not mutate a nested value after handing it to another process or store, and
consumers must validate again at each ingress boundary.

The Python models are the authoritative ingress validators. Standard JSON
Schema cannot express cross-field inequalities such as `n_success <= n`, or
distinguish the JSON spellings `1` and `1.0`; those limitations are called out
by `x-runtime-invariants` where applicable. A schema-valid payload must still
be parsed through its Pydantic model before it enters a process or store.

`PredicateReturn` was added with WP-10 because compiled checkers execute in a
sandboxed subprocess. It carries one finite return per input frame plus a
decisive or undecided result and frame-indexed evidence. The parent judge maps
those indices to game timestamps before persisting a `Verdict`; checkers never
receive episode metadata or another privileged clock. Evidence count and note
length are contract-bounded so generated checker output cannot grow without
limit. Device capability
manifests, reset tiers, and episode termination status remain outside the
shared section 3 contracts. Do not create competing local wire formats for
them.
