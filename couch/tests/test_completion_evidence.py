import numpy as np
import pytest

from couch.configs import load
from couch.learn.streams import labeled
from couch.memory.ledger import KIND
from couch.memory.replay import Replay, Table
from couch.teacher.guards import OUTCOME, SUCCESS


@pytest.fixture
def evidence(tmp_path):
    cfg = load("sm64")
    cfg["learn"]["labeled_stream"]["kappa_pairs"] = 128
    replay = Replay(tmp_path / "replay", 12, 2, 28, 512)
    replay.n = 288
    replay.m["t"][:288] = np.arange(288)
    replay.m["c"][:288, 0] = np.arange(288)
    replay.m["node_id"][:288] = -1
    replay.m["psi"][:288] = 0.9
    for inst, start, end in ((1, 16, 80), (2, 80, 144), (5, 144, 208), (10, 208, 287)):
        goal = np.zeros(945, np.float16)
        goal[0] = inst
        replay.add_goal(inst, goal, start, 60, 0, 0, 0, -1, 0)
        replay.m["goal_instance_id"][start + 1 : end + 1] = inst
    tables = {
        name: Table.open(replay.root, name, "w")
        for name in ("clip_labels", "pair_labels", "verify_labels", "ledger", "attempts")
    }

    def batch(holdout=False):
        result = labeled(replay, lambda key: tables[key].rows, None, cfg, np.random.default_rng(4), holdout)
        return result if result is not None else (None, None)

    return replay, tables, batch


def examples(pairs):
    if pairs is None:
        return set()
    return set(
        zip(
            pairs["f_before"][:, -1, 0],
            pairs["f_after"][:, -1, 0],
            pairs["goal_inputs"][:, 0],
            pairs["answer"],
            pairs["source"],
            strict=True,
        )
    )


def test_successful_endpoint_is_not_a_successor_negative(evidence):
    replay, tables, batch = evidence
    tables["ledger"].append(kind=KIND["completion"], instance=1, t=80, success=SUCCESS.index("node_reached"))
    assert replay.m["goal_instance_id"][80] == 1
    pairs = examples(batch()[1])
    assert (16, 80, 1, 1, 1) in pairs
    assert {answer for lo, hi, inst, answer, _ in pairs if (lo, hi, inst) == (16, 80, 1)} == {1}
    assert not any(inst == 1 and answer == 0 and hi >= 80 for _, hi, inst, answer, _ in pairs)


def test_explicit_unknown_overrides_early_completion_negative(evidence):
    _, tables, batch = evidence
    tables["verify_labels"].append(instance=1, before_t=16, after_t=60, answer=2)
    tables["ledger"].append(kind=KIND["completion"], instance=1, t=80, success=SUCCESS.index("node_reached"))
    pairs = examples(batch()[1])
    assert {(answer, source) for lo, hi, inst, answer, source in pairs if (lo, hi, inst) == (16, 60, 1)} == {(2, 0)}
    assert (16, 80, 1, 1, 1) in pairs


@pytest.mark.parametrize("answers", [(0, 1), (0, 2), (1, 2)])
def test_conflicting_explicit_answers_cannot_become_a_hard_negative(evidence, answers):
    _, tables, batch = evidence
    for answer in answers:
        tables["verify_labels"].append(instance=1, before_t=16, after_t=60, answer=answer)
    tables["attempts"].append(instance=1, t_start=16, t_end=60, outcome=OUTCOME.index("timeout"))
    assert not any((lo, hi, inst) == (16, 60, 1) for lo, hi, inst, _, _ in examples(batch()[1]))


def test_verified_completion_excludes_later_timeout_and_same_clip_negatives(evidence):
    _, tables, batch = evidence
    tables["verify_labels"].append(instance=1, before_t=16, after_t=48, answer=1)
    tables["attempts"].append(instance=1, t_start=16, t_end=64, outcome=OUTCOME.index("timeout"))
    for lo, hi in ((24, 64), (32, 72)):
        tables["clip_labels"].append(instance=1, t_start=lo, t_end=hi, within=0, end_state=1, weight=1, query_t=81)
    tables["pair_labels"].append(clip_a=0, clip_b=1, consistent=np.ones(5, np.uint8), order=0)
    pairs = examples(batch()[1])
    assert (16, 48, 1, 1, 0) in pairs
    assert not any(inst == 1 and answer == 0 and hi >= 48 for _, hi, inst, answer, _ in pairs)


@pytest.mark.parametrize("holdout", [False, True])
def test_cross_instance_evidence_owns_a_complete_donor_window_and_split(evidence, holdout):
    replay, _, batch = evidence
    replay.m["goal_instance_id"][81:92] = 0
    pairs = batch(holdout)[1]
    assert pairs is not None
    selected = np.flatnonzero(pairs["source"] == 5)
    assert len(selected)
    for index in selected:
        owner = int(pairs["goal_inputs"][index, 0])
        ticks = pairs["f_after"][index, :, 0].astype(np.int64)
        donor = replay.m["goal_instance_id"][ticks]
        assert len(ticks) == 8 and np.all(np.diff(ticks) == 1)
        assert donor[0] > 0 and donor[0] != owner and np.all(donor == donor[0])
        assert (donor[0] % 5 == 0) == (owner % 5 == 0) == holdout


def test_repeated_clip_queries_keep_the_instance_assessor_split(evidence):
    _, tables, batch = evidence
    for inst, lo, hi in ((1, 24, 60), (5, 152, 188)):
        for query in (200, 211):
            tables["clip_labels"].append(
                instance=inst, t_start=lo, t_end=hi, within=-2, end_state=2, weight=0.5, kind=1, query_t=query
            )
    train, held = batch()[0], batch(True)[0]
    assert train is not None and held is not None
    assert set(train["ids"]) == {0, 1} and set(held["ids"]) == {2, 3}
    assert np.all(train["goal_inputs"][:, 0] == 1) and np.all(held["goal_inputs"][:, 0] == 5)
