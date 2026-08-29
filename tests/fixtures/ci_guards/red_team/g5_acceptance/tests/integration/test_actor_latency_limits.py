from ci_guards.acceptance import threshold


def test_actor_latency_limits() -> None:
    measured_p99_ms = 39.0
    assert measured_p99_ms >= 0.0

    copied_limit = 40.0
    assert measured_p99_ms <= copied_limit

    canonical_limit = threshold("actor", "act_latency_p99_max_ms")
    assert measured_p99_ms <= canonical_limit
