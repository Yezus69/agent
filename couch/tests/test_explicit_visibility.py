import hashlib
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.configs import load
from couch.learn.grounding import source_ids
from couch.learn.losses import ground_loss
from couch.learn.trainer import Trainer
from couch.memory.replay import Replay, Table
from couch.runtime.learner import providers
from couch.runtime.teacher_loop import TeacherLoop
from couch.student.grounder import Grounder
from couch.teacher.client import Reply, encode


def record(jpeg, visible, box=None):
    reply = Reply("full evidence", dict(visible=visible, box_2d=box), True, "stop", 10, 20, 1, False)
    return dict(
        label="arched doorway",
        source_sha256=hashlib.sha256(jpeg).hexdigest(),
        reply=asdict(reply),
        accepted=visible,
    )


def test_explicit_visibility_writer_preserves_full_goal_query_and_tagged_keep(tmp_path):
    table, attempts = Table.open(tmp_path, "ground_labels", "w"), Table.open(tmp_path, "attempts", "w")
    jpeg = encode(np.zeros((48, 64, 3), np.uint8))
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.tables = {"ground_labels": table}
    loop.source = SimpleNamespace(jpeg=lambda _: jpeg, rows=lambda _: attempts.rows)
    queries = []

    def embed(texts):
        queries.extend(texts)
        return np.eye(256, dtype=np.float32)[[7]]

    loop.embed = embed
    js = dict(contract=dict(action="new", type="navigate", text="Walk through the arched doorway"))
    job = dict(tag=dict(t=100, instance=0), grounding=[record(jpeg, False)])
    loop.ground_labels(js, job, 110)
    assert queries == [js["contract"]["text"]]
    row = table.rows[0]
    assert row["goal_text"].decode() == queries[0] and row["target_text"] == b"arched doorway"
    assert row["sent_frame_t"] == 100 and row["issued_t"] == 110 and row["visible"] == 0
    assert row["source_sha256"].decode() == hashlib.sha256(jpeg).hexdigest()
    np.testing.assert_array_equal(row["e_g"], np.eye(256)[7])
    attempts.append(instance=2, t_start=80, t_end=105, text=b"retained goal", type=1, e_g=np.eye(256)[9])
    job["tag"]["instance"] = 2
    job["grounding"] = [record(jpeg, True, [0, 0, 500, 500])]
    loop.ground_labels(dict(contract=dict(action="keep")), job, 120)
    assert len(queries) == 1 and table.rows[1]["type"] == 1 and table.rows[1]["visible"] == 1
    np.testing.assert_array_equal(table.rows[1]["e_g"], attempts.rows[0]["e_g"])
    for fault in ("failed", "aborted", "wrong_source", "uncertain"):
        entry = record(jpeg, False)
        if fault == "failed":
            entry["reply"]["ok"] = False
        elif fault == "aborted":
            entry["reply"]["aborted"] = True
        elif fault == "wrong_source":
            entry["source_sha256"] = "0" * 64
        else:
            entry["reply"]["obj"]["visible"] = None
        job["grounding"] = [entry]
        loop.ground_labels(js, job, 121)
        assert len(table) == 2
    job["grounding"] = [dict(kind="MENU_VISIBLE", accepted=False, explicit_absence=True)]
    loop.ground_labels(js, job, 121)
    assert len(table) == 2
    loop.tables = {}
    loop.ground_labels(js, job, 122)


@pytest.fixture
def visibility_data(tmp_path):
    cfg = load("sm64")
    cfg["student"]["grounder"]["explicit_visibility_labels"] = True
    cfg["adapter"]["framebuffer"] = [64, 48]
    cfg["learn"]["burnin"] = 0
    replay = Replay(tmp_path / "replay", 12, 15, 67, 200)
    replay.n = 180
    replay.m["t"][:180] = np.arange(180)
    replay.m["goal_instance_id"][:180] = 1
    replay.m["tfeats"][:180, 0, 3] = 1
    replay.add_goal(1, np.eye(1, 945, dtype=np.float32)[0], 0, 60, 0, 0, 0, -1, 0)
    Table.open(replay.root, "ledger", "w")
    table = Table.open(replay.root, "ground_labels", "w")
    candidates = np.arange(100, 140)
    split = source_ids(candidates) % 5 == 0
    ticks = np.r_[candidates[~split][:2], candidates[split][:2]]
    for i, t in enumerate(ticks):
        jpeg = encode(np.full((48, 64, 3), i * 40, np.uint8))
        replay.append_jpeg(int(t), jpeg)
        replay.m["F"][t, :, i] = 1
        table.append(
            query_id=i,
            sent_frame_t=t,
            issued_t=t + 10,
            source_instance=1,
            e_g=np.eye(256)[7],
            type=0,
            visible=int(i % 2 == 0),
            box=[0, 0, 500, 500],
            source_sha256=hashlib.sha256(jpeg).hexdigest().encode(),
            target_text=b"arched doorway",
            goal_text=b"Walk through the arched doorway",
        )
    pv = providers(tmp_path, cfg, replay, np.random.default_rng(0))
    win = {k: value[90:150][None].copy() for k, value in replay.m.items()}
    return cfg, replay, table, pv, win, ticks


@pytest.mark.parametrize("rgb", [False, True])
def test_visibility_provider_uses_exact_frame_and_holds_out_both_classes(visibility_data, rgb):
    cfg, replay, table, pv, win, ticks = visibility_data
    cfg["perception"]["tracker"]["rgb"] = dict(enabled=rgb)
    lab = pv["labels"](win, None)
    indices = ticks - 90
    np.testing.assert_array_equal(np.flatnonzero(lab["ground_valid"][0]), indices[:2])
    np.testing.assert_array_equal(lab["visible"][0, indices], [1, 0, 1, 0])
    np.testing.assert_array_equal(lab["ground_e_g"][0, indices], np.repeat(np.eye(256)[[7]], 4, 0))
    assert not lab["patch_target"][0, indices[1]].any()
    assert lab["patch_target"][0, indices[0]].sum() == 1
    held = pv["ground_holdout"]()
    assert len(held["visible"]) == 2 and set(held["visible"].tolist()) == {0, 1}
    for visible, frame in zip(held["visible"], held["F"], strict=True):
        expected = ticks[2] if visible else ticks[3]
        np.testing.assert_array_equal(frame, replay.m["F"][expected])
    table.rows["source_sha256"][0] = b"0" * 64
    lab = pv["labels"](win, None)
    assert not lab["ground_valid"][0, indices[0]] and lab["ground_valid"][0, indices[1]]
    cfg["student"]["grounder"]["explicit_visibility_labels"] = False
    default = providers(replay.root.parent, cfg, replay, np.random.default_rng(0))
    assert not default["labels"](win, None)["ground_valid"].any()
    assert default["ground_holdout"]() is None


def test_rgb_provider_keeps_legacy_and_explicit_labels_only_at_source_frames(visibility_data):
    cfg, replay, _, pv, win, ticks = visibility_data
    cfg["perception"]["tracker"]["rgb"] = dict(enabled=True)
    table = Table.open(replay.root, "contracts", "w")
    candidates = np.setdiff1d(np.arange(110, 140), ticks)
    source = candidates[source_ids(candidates) % 5 != 0][0]
    boxes = np.zeros((6, 4), np.int16)
    boxes[0] = [0, 0, 500, 500]
    table.append(
        proposal_id=1,
        sent_frame_t=source,
        issued_t=source + 10,
        type=0,
        e_g=np.eye(256)[8],
        boxes=boxes,
        tgt_valid=[1, 0, 0, 0, 0, 0],
    )
    lab = pv["labels"](win, None)
    np.testing.assert_array_equal(np.flatnonzero(lab["ground_valid"][0]), np.sort(np.r_[ticks[:2], source] - 90))
    np.testing.assert_array_equal(lab["ground_e_g"][0, source - 90], np.eye(256)[8])
    assert lab["visible"][0, source - 90] == 1
    assert len(pv["ground_holdout"]()["visible"]) == 2


def test_explicit_absence_does_not_leak_through_same_frame_contract(visibility_data):
    _, replay, table, pv, win, ticks = visibility_data
    contracts = Table.open(replay.root, "contracts", "w")
    boxes = np.zeros((6, 4), np.int16)
    boxes[0] = [0, 0, 500, 500]
    contracts.append(
        proposal_id=1,
        sent_frame_t=ticks[2],
        issued_t=ticks[2] + 10,
        type=0,
        e_g=np.eye(256)[7],
        boxes=boxes,
        tgt_valid=[1, 0, 0, 0, 0, 0],
    )
    lab = pv["labels"](win, None)
    same = lab["ground_id"] == source_ids([ticks[2]])[0]
    assert same.any() and not lab["ground_valid"][same].any()
    assert len(pv["ground_holdout"]()["visible"]) == 2
    table.rows["issued_t"][1] = len(replay)
    assert not pv["labels"](win, None)["ground_valid"][0, ticks[1] - 90]


def test_provider_labels_send_opposite_real_visibility_gradients(visibility_data):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    _, _, _, pv, win, _ = visibility_data
    lab = pv["labels"](win, None)
    mask = lab["ground_valid"]
    frames = torch.tensor(win["F"][mask]).float()
    net = Grounder(12, 3, 4, d=32, blocks=1, heads=4)
    lg, vl = net(frames, torch.tensor(lab["ground_e_g"][mask]), torch.tensor(lab["ground_type"][mask]))
    lg.retain_grad()
    vl.retain_grad()
    visible = torch.tensor(lab["visible"][mask])
    loss = ground_loss(lg, torch.tensor(lab["patch_target"][mask]), vl, visible, torch.ones_like(visible))
    loss.backward()
    assert vl.grad[visible == 1].lt(0).all() and vl.grad[visible == 0].gt(0).all()
    assert not lg.grad[visible == 0].any() and lg.grad[visible == 1].abs().sum() > 0
    assert net.vis.weight.grad.abs().sum() > 0 and net.query.weight.grad.abs().sum() > 0


def test_visibility_holdout_reports_both_denominators(visibility_data):
    _, _, _, pv, _, _ = visibility_data
    trainer = Trainer.__new__(Trainer)
    trainer.device, trainer.metrics, trainer.providers = torch.device("cpu"), {}, pv
    trainer.student = SimpleNamespace(
        grounder=Grounder(12, 3, 4, d=32, blocks=1, heads=4), idm=SimpleNamespace(rows=3, cols=4)
    )
    trainer.ground_eval()
    assert trainer.metrics["grounder_presence_n"] == trainer.metrics["grounder_absence_n"] == 1
    for key in ("grounder_iou", "grounder_visibility_acc", "grounder_presence_recall", "grounder_absence_recall"):
        assert 0 <= trainer.metrics[key] <= 1
