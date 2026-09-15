import hashlib
from copy import deepcopy

import numpy as np
import pytest

from couch.teacher.guards import FAMILY, SOURCE, SUCCESS, TYPE, repeat_goal
from couch.tests.test_manager import FLAGS, T0, commit, make, propose, row
from couch.tests.test_teacher_loop import DOOR_JS, build


def test_reset_clears_cached_menu_and_refuses_late_pre_reset_sources(tmp_path):
    manager, _, tables = make(tmp_path)
    propose(
        manager,
        tables,
        sent_frame_t=1226,
        issued_t=1268,
        type=TYPE.index("menu"),
        success=SUCCESS.index("menu_cleared"),
    )
    manager.queued = manager.kept = manager.teacher
    manager.on_event(dict(kind="reset"), 1500, 0, FLAGS)
    assert manager.teacher is manager.kept is manager.queued is None
    assert not any(c.kind == "teacher" for c in manager.candidates(1510, 0))
    propose(manager, tables, sent_frame_t=1499, issued_t=1510)
    assert manager.teacher is None
    propose(manager, tables, sent_frame_t=1500, issued_t=1520)
    fresh = manager.teacher
    assert fresh is not None
    propose(manager, tables, sent_frame_t=1300, issued_t=1530)
    assert manager.teacher is fresh
    assert manager.n_contracts == len(tables["contracts"])


def test_reset_filters_latest_batch_by_source_before_selecting_candidate(tmp_path):
    manager, _, tables = make(tmp_path)
    manager.on_event(dict(kind="reset"), T0, 0, FLAGS)
    row(tables["contracts"], sent_frame_t=T0, text=b"current scene target")
    rows = row(tables["contracts"], sent_frame_t=T0 - 1, issued_t=T0 + 50, text=b"old scene target")
    manager.proposals(rows)
    assert manager.teacher.text == "current scene target"


@pytest.mark.parametrize("enabled", [False, True])
def test_full_contract_exact_navigation_reboxes_without_restarting_attempt(tmp_path, enabled):
    manager, _, tables = make(tmp_path)
    manager.full_contract = enabled
    values = dict(type=TYPE.index("navigate"), success=SUCCESS.index("place_transition"), text=b"Enter the castle door")
    propose(manager, tables, **values)
    active = commit(manager, T0)
    boxes = np.full((6, 4), -1, np.int16)
    boxes[0] = [750, 750, 950, 950]
    forced = propose(manager, tables, boxes=boxes, sent_frame_t=T0 + 100, **values)
    if enabled:
        assert not forced and manager.active is active and manager.kept is not None
        assert manager.kept.targets[0]["box"] == boxes[0].tolist()
        assert active.t_start == T0 and len(tables["attempts"]) == 1
    else:
        assert forced and manager.kept is None


@pytest.mark.parametrize("change", ["text", "type", "source", "success", "args"])
def test_exact_navigation_identity_rejects_different_goal_fields(tmp_path, change):
    manager, _, tables = make(tmp_path)
    propose(manager, tables, type=TYPE.index("navigate"), success=SUCCESS.index("place_transition"))
    active = commit(manager, T0)
    other = deepcopy(active)
    if change == "text":
        other.text += " elsewhere"
    elif change == "type":
        other.type = TYPE.index("interact")
    elif change == "source":
        other.source = SOURCE.index("frontier")
    elif change == "success":
        other.success["type"] = SUCCESS.index("state_change")
    else:
        other.args = (None, None, 7)
    assert not repeat_goal(active.text, active.type, active.success["type"], active.args, other)


def test_full_contract_teacher_keeps_moved_navigation_but_replaces_frontier(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.tc = deepcopy(loop.tc)
    loop.tc["live_full_contract"] = True
    job = dict(kind="LIVE", tag=dict(instance=0, epoch=0, t=1800), payload={})
    loop.live(deepcopy(DOOR_JS), job, 1800)
    loop.client.mgr.tick(1810)
    moved = deepcopy(DOOR_JS)
    moved["targets"][0]["box_2d"] = [0, 0, 200, 200]
    job = dict(kind="LIVE", tag=dict(instance=1, epoch=1, t=1900), payload={})
    loop.live(moved, job, 1900)
    assert job["verdict"] == "keep" and len(loop.tables["contracts"]) == 1
    assert len(loop.tables["macros"]) == 1
    assert loop.tables["macros"].rows[-1]["boxes"][0].tolist() == [0, 0, 200, 200]
    active = loop.client.mgr.att.rows[0]
    active["source"], active["family"], active["success"] = (
        SOURCE.index("frontier"),
        FAMILY.index("place"),
        SUCCESS.index("node_reached"),
    )
    loop.live(moved, dict(job, payload={}), 1900)
    assert len(loop.tables["contracts"]) == 2


def test_inflight_pre_reset_live_is_rejected_before_labels_or_beliefs(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.client.mgr.ledger.reset(1850, 0)
    seen = []
    loop.ground_labels = lambda *args: seen.append(args)
    old = dict(kind="LIVE", tag=dict(instance=0, epoch=0, t=1800), payload={})
    loop.live(deepcopy(DOOR_JS), old, 1900)
    assert old["verdict"] == "stale source: frame predates reset"
    assert not seen
    assert not (tmp_path / "narrative.json").exists()
    assert not loop.schemas.text
    assert all(not len(loop.tables[k]) for k in ("contracts", "macros", "clip_labels"))
    assert any(j["kind"] == "LIVE" and j["forced"] and j["payload"]["requery"] for j in loop.admission.queue)
    fresh = dict(kind="LIVE", tag=dict(instance=0, epoch=0, t=1850), payload={})
    loop.live(deepcopy(DOOR_JS), fresh, 1900)
    assert fresh["verdict"] == "new" and len(loop.tables["contracts"]) == 1
    assert len(seen) == 1


@pytest.mark.parametrize("source_matches", [False, True])
def test_nonsemantic_target_label_rejects_source_before_labels_or_beliefs(tmp_path, source_matches):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.tc = deepcopy(loop.tc)
    loop.tc["grounding"] = {"enabled": True}
    seen = []
    loop.ground_labels = lambda *args: seen.append(args)
    record = dict(
        kind="GROUND_LABEL",
        accepted=False,
        label="D2",
        source_sha256=hashlib.sha256(source.jpeg(1800)).hexdigest() if source_matches else "0" * 64,
        reason="target label must name a visible object; coordinates belong in cell",
    )
    job = dict(kind="LIVE", tag=dict(instance=0, epoch=0, t=1800), payload={}, grounding=[record])
    loop.live(deepcopy(DOOR_JS), job, 1900)
    if source_matches:
        assert job["verdict"] == "target label invalid" and not seen
        assert not (tmp_path / "narrative.json").exists()
        assert not loop.schemas.text
        assert all(not len(loop.tables[k]) for k in ("contracts", "macros", "clip_labels"))
        assert any(j["kind"] == "LIVE" and j["forced"] and j["payload"]["requery"] for j in loop.admission.queue)
    else:
        assert job["verdict"] == "new" and len(seen) == 1
