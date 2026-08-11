"""The learner (architecture v3 §5). Pixels in, controller actions out.

Game-agnostic by construction: nothing in this package imports a game
adapter, the telemetry wire, or the ring-2 channel. It sees
`PolicyObservation` (pixels), an `ActionSpec` (categorical head
cardinalities), and a scalar reward. `tests/test_rl_ring2.py` checks
that statically -- if this package ever imports telemetry, the golden
suite goes red.
"""
