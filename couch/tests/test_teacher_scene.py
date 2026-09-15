import pytest

from couch.memory.replay import VERIFY_REASON
from couch.tests.test_transition_review import enabled
from couch.tests.test_verifier import answer, run
from couch.verifier.typed import TEACHER


@pytest.mark.parametrize("ans", [0, 1, 2])
def test_new_scene_rechecks_visual_criterion_after_rejected_early_psi(tmp_path, ans):
    v, led, tr, req, labels, goal = enabled(tmp_path, TEACHER)
    run(v, goal, [1020], 0, lambda *_: -1, psi=0.9)
    assert len(req) == 1 and req.rows[0]["reason"] == VERIFY_REASON.index("psi_cross")
    answer(labels, 1, 1000, 1020, 0, 1040)
    run(v, goal, [1040], 0, lambda *_: -1, psi=0.9)
    assert v.resolve() is None and not led.rows
    run(v, goal, [1250], 1, lambda *_: -1, psi=0.9, new_node=1)
    assert len(req) == 2 and req.rows[-1]["reason"] == VERIFY_REASON.index("scene_change")
    assert not led.rows and v.waiting(1251)
    assert (req.rows[-1]["before_t"], req.rows[-1]["after_t"]) == (1000, 1250)
    answer(labels, 1, 1000, 1250, ans, 1270)
    run(v, goal, [1270], 1, lambda *_: -1, psi=0.9)
    event = v.resolve()
    if ans == 1:
        assert event["paid"] == 1 and event["confirmation"] == 1 and not event["soft"]
        assert not event["crossing"] and len(led.of("completion")) == 1
    else:
        assert event is None and not led.rows


def test_visual_criterion_review_still_requires_scene_change_and_cooldown(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path, TEACHER)
    run(v, goal, [1300], 0, lambda *_: -1)
    assert not len(req)
    run(v, goal, [1310], 1, lambda *_: -1, new_node=1)
    assert len(req) == 1 and not led.rows
    answer(labels, 1, 1000, 1310, 2, 1330)
    run(v, goal, [1330], 1, lambda *_: -1)
    assert v.resolve() is None
    run(v, goal, [1509], 1, lambda *_: -1)
    assert len(req) == 1
    run(v, goal, [1510], 1, lambda *_: -1)
    assert len(req) == 2 and not led.rows
