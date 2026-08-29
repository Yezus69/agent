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

The models validate boundary snapshots; they do not claim deep object
immutability. In particular, NumPy buffers and JSON parameter containers stay
caller-owned. Producers must not mutate a value after handing it to another
process or store, and consumers must validate again at each ingress boundary.

`PredicateReturn` is not included: section 4.7 names it but does not specify a
shape. It remains a WP-10-local implementation type unless it crosses a
package, process, or storage boundary; crossing one requires a serialized
contract change first. Device capability manifests, reset tiers, and episode
termination status are likewise not specified as shared section 3 contracts.
Do not create competing local wire formats for them.
