import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from couch.assessor.psi_kappa import Assessor
from couch.assessor.versions import phi_target
from couch.configs import load
from couch.learn import rewards
from couch.learn.trainer import Trainer, ema_
from couch.memory.replay import Table
from couch.student.heads import twohot_decode
from couch.student.model import Student

spec = importlib.util.spec_from_file_location("m0_learner", Path(__file__).parents[2] / "scripts" / "m0_learner.py")
m0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m0)

P, R, C = 12, 3, 4
GROUPS = ["WM", "MEM", "PLAN", "ACTOR", "CRITIC", "SEM", "MGR", "ASSESSOR"]
LABEL_KEYS = {
    "completion": "[B,T+1] u8/bool",
    "completion_paid": "[B,T+1] u8/bool completion with paid == 1 (the +1)",
    "life_lost": "[B,T+1]",
    "reset": "[B,T+1]",
    "r_root": "[B,T+1] f32 root events at t",
    "phi": "[B,T+1] f32 potential Phi_v(s_t)",
    "phi_next": "[B,T+1] f32 endpoint under preceding contract",
    "mask": "[B,T+1] u8 1 = nocontrol/lag (removed from V-trace, rewards carried forward)",
    "node_desc": "[B,T+1,32,256] f16 planner node descriptors (ids resolved through the map snapshot)",
    "nmask": "[B,T+1,32] u8",
    "desc_goal": "[B,T+1,256]",
    "goal_is_place": "[B,T+1] bool",
    "ledger_in": "[B,T+1,8,520] f16",
    "ledger_mask": "[B,T+1,8] u8",
    "ledger_flags": "[B,T+1,16]",
    "loc_target": "[B,T+1,256] desc(node_t)",
    "loc_valid": "[B,T+1]",
    "dijkstra_next": "[B,T+1] long",
    "dijkstra_dist": "[B,T+1] f32 hops",
    "plan_valid": "[B,T+1]",
    "ground_e_g": "[B,T+1,256] proposal embedding",
    "ground_type": "[B,T+1,8] proposal type one-hot",
    "patch_target": "[B,T+1,P] soft",
    "visible": "[B,T+1]",
    "ground_valid": "[B,T+1]",
    "ground_id": "[B,T+1] int64 source identity",
    "tnode_target": "[B,T+1,256]",
    "tnode_valid": "[B,T+1]",
    "e_g_next": "[B,T+1,256]",
    "intent_valid": "[B,T+1]",
    "type": "[B,T+1] long",
    "succ": "[B,T+1] long",
    "elem": "[B,T+1] long",
    "k": "[B,T+1] f32",
    "k_valid": "[B,T+1]",
    "contract_valid": "[B,T+1]",
}


def cfg_small():
    cfg = load("sm64")
    s = cfg["student"]
    s.update(n_queries=4, compressor_blocks=1, heads=4)
    s["action_emb"].update(per_subfactor=4, out=16)
    s["kv_ring"].update(len=16, heads=4)
    s["trunk"].update(width=64)
    s["grounder"].update(d=32, blocks=1)
    lc = cfg["learn"]
    lc.update(B=2, T=6, burnin=4, mixture_recent_min=0.5, holdout_recent_min=0.1)
    lc["labeled_stream"]["B"], lc["hud_stream"]["B"], lc["attempt_batch"]["B"] = 4, 2, 3
    lc["skill_batch"].update(B=2, T=4, burnin=3)
    return cfg


@pytest.fixture(scope="module")
def trainer(tmp_path_factory):
    torch.manual_seed(0)
    cfg, rng = cfg_small(), np.random.default_rng(0)
    replay = m0.fill(tmp_path_factory.mktemp("replay"), P, 400, rng, capacity=2000)
    student = Student(P, R, C, m0.FACTORS, cfg["student"])
    assessor = Assessor(d=32, blocks=1, heads=4)
    return Trainer(student, assessor, replay, cfg, "cpu", m0.providers(replay, cfg, P, rng))


def gsum(ps):
    return sum(p.grad.abs().sum().item() for p in ps if p.grad is not None)


def zero_grads(ps):
    return all(p.grad is None or p.grad.abs().sum() == 0 for p in ps)


def hindsight(tr, win, lab):
    bi, lab = tr.lc["burnin"], {k: v.copy() for k, v in lab.items()}
    inst = win["goal_instance_id"][:, bi:].copy()
    g_sem = tr.replay.goal_inputs(inst).copy()
    wm_seg = np.stack(
        [
            rewards.segments(ids, *(lab[k][j] for k in ("completion", "life_lost", "reset")))[0]
            for j, ids in enumerate(inst)
        ]
    ).astype(np.int64)
    goal = g_sem.copy()
    goal[0], inst[0] = -1, -1
    valid, weight = np.ones(inst.shape, bool), np.ones(inst.shape, np.float32)
    valid[0, 3:], weight[0] = False, 0.5
    for k in ("completion", "life_lost", "reset", "r_root", "mask"):
        lab[k][0] = 0
    lab["mask"] |= ~valid
    lab["completion"][0, 2] = True
    lab["completion_paid"] = lab["completion"].copy()
    lab["phi_next"] = np.concatenate([lab["phi"][:, 1:], np.zeros_like(lab["phi"][:, :1])], 1)
    plan = {k: lab[k] for k in ("node_desc", "nmask", "desc_goal", "goal_is_place")}
    plan.update(node_feats=win["planner_feats"][:, bi:].copy(), adj=win["planner_adj"][:, bi:])
    plan.update(desc_cur=win["desc"][:, bi:], stats_valid=np.ones((*inst.shape, 32), bool))
    plan["stats_valid"][0], plan["node_feats"][0, :, :, [0, 3, 4]] = False, 0
    flags = win["flags"][:, bi:].copy()
    flags[0] = 0
    d = dict(win)
    for k, value in (
        ("goal_instance_id", inst),
        ("flags", flags),
        ("planner_feats", plan["node_feats"]),
        ("planner_adj", plan["adj"]),
    ):
        d[k] = win[k].copy()
        d[k][:, bi:] = value
    return dict(
        d=d,
        lab=lab,
        g=goal,
        g_sem=g_sem,
        wm_seg_id=wm_seg,
        instance=inst,
        flags=flags,
        plan=plan,
        valid=valid,
        local_valid=valid,
        critic_weight=weight,
        kind=np.array([2, 0]),
    )


def test_group_partition(trainer):
    assert list(trainer.opt) == GROUPS
    seen = [id(p) for o in trainer.opt.values() for g in o.param_groups for p in g["params"]]
    every = [id(p) for p in trainer.student.parameters()] + [id(p) for p in trainer.assessor.parameters()]
    assert sorted(seen) == sorted(every)
    lin = {
        id(m.weight)
        for mod in (trainer.student, trainer.assessor)
        for m in mod.modules()
        if isinstance(m, (nn.Linear, nn.Conv2d))
    }
    for o in trainer.opt.values():
        for g in o.param_groups:
            assert all((id(p) in lin) == (g["weight_decay"] > 0) for p in g["params"])
            assert g["weight_decay"] in (0.0, 0.01) and g["betas"] == (0.9, 0.999) and g["eps"] == 1e-8
    o = trainer.cfg["learn"]["opt"]
    assert {k: v.param_groups[0]["base_lr"] for k, v in trainer.opt.items()} == {
        k: o[f"lr_{k.lower()}"] for k in GROUPS
    }
    assert trainer.clip == {k: 1000 if k == "WM" else 100 for k in GROUPS}


def test_packed_teacher_fields_reach_assessor_loss(trainer, tmp_path):
    clips, pairs = trainer.providers["labeled"]()
    table = Table.open(tmp_path, "clip_labels", "w")
    for i in range(len(clips["within"])):
        table.append(weight=0.5 if i % 2 else 1.0, kind=i % 2)
    field = table.rows["weight"]
    assert any(s % field.itemsize for s in field.strides)
    clips["end_w"], clips["kind"] = field, table.rows["kind"]
    batch = trainer.pin(dict(clips=clips, pairs=pairs), ("packed",))
    assert np.array_equal(batch["clips"]["end_w"].numpy(), field)
    loss = trainer.labeled(**batch)["psi"]
    assert torch.isfinite(loss)
    loss.backward()
    assert gsum(trainer.groups["ASSESSOR"]) > 0
    trainer.assessor.zero_grad()


def test_packed_contracts_reach_grounder_validation(trainer, tmp_path):
    from couch.runtime.learner import providers

    cfg = copy.deepcopy(trainer.cfg)
    cfg["adapter"]["framebuffer"] = [C * 16, R * 16]
    Table.open(tmp_path / "replay", "ledger", "w")
    table = Table.open(tmp_path / "replay", "contracts", "w")
    embedding = np.linspace(-1, 1, 256, dtype=np.float32)
    boxes = np.zeros((6, 4), np.int16)
    boxes[0] = [100, 100, 700, 700]
    for proposal in (5, 6, 10):
        table.append(
            proposal_id=proposal,
            sent_frame_t=200 + proposal,
            type=0,
            e_g=embedding,
            boxes=boxes,
            tgt_valid=[1, 0, 0, 0, 0, 0],
        )
    field = table.rows["e_g"]
    assert any(s % field.itemsize for s in field.strides)
    provider = providers(tmp_path, cfg, trainer.replay, np.random.default_rng(0))["ground_holdout"]
    data = provider()
    assert data["F"].shape == (2, P, 128)
    assert np.array_equal(data["e_g"], np.repeat(embedding[None], 2, axis=0))
    trainer.providers["ground_holdout"] = provider
    try:
        trainer.ground_eval()
        assert 0 <= trainer.metrics["grounder_iou"] <= 1
    finally:
        trainer.providers.pop("ground_holdout")


def test_every_group_has_gradient(trainer):
    out = trainer.update()
    assert all(np.isfinite(v) for v in out.values()), out
    for k in ("pred", "open", "dyn", "rep", "RL", "D", "cont", "loc", "idm", "plan", "ground", "tnode", "intent"):
        assert k in out
    for k in ("contract", "actor", "critic", "bc", "hud", "cons", "qh", "succ", "psi", "kappa", "total"):
        assert k in out
    assert trainer.step == 1 and trainer.opt["WM"].param_groups[0]["lr"] == pytest.approx(1e-4 / 1000)
    L = trainer.parts()
    sum(trainer.w[k] * v for k, v in L.items()).backward()
    for g, ps in trainer.groups.items():
        for i, p in enumerate(ps):
            assert p.grad is not None and p.grad.abs().sum() > 0, (g, i, tuple(p.shape))
    trainer.student.zero_grad()
    trainer.assessor.zero_grad()
    L = trainer.parts()
    (L["actor"] + L["critic"]).backward()
    for g in ("WM", "SEM", "ASSESSOR", "MGR"):
        assert zero_grads(trainer.groups[g]), g
    for g in ("MEM", "PLAN", "ACTOR", "CRITIC"):
        assert gsum(trainer.groups[g]) > 0, g
    trainer.student.zero_grad()
    trainer.assessor.zero_grad()


def test_kvring_receives_gradient(trainer):
    L = trainer.parts()
    L["actor"].backward()
    assert gsum(trainer.groups["MEM"]) > 0 and gsum(trainer.groups["ACTOR"]) > 0 and gsum(trainer.groups["PLAN"]) > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in trainer.student.ring.parameters())
    assert (
        zero_grads(trainer.groups["WM"]) and zero_grads(trainer.groups["CRITIC"]) and zero_grads(trainer.groups["SEM"])
    )
    trainer.student.zero_grad()
    L = trainer.parts()
    L["critic"].backward()
    assert gsum(trainer.groups["MEM"]) > 0 and gsum(trainer.groups["CRITIC"]) > 0
    assert (
        zero_grads(trainer.groups["WM"]) and zero_grads(trainer.groups["ACTOR"]) and zero_grads(trainer.groups["PLAN"])
    )
    trainer.student.zero_grad()


def test_trainer_bc_learns_only_stable_held_approaches(trainer, monkeypatch):
    st, T = trainer.student, trainer.lc["T"]
    monkeypatch.setitem(
        trainer.lc, "bc", dict(trainer.lc["bc"], held_gain=True, hold_ticks=5, min_gain=0.005, area_ratio=1.05)
    )
    shape, action_shape = (1, T + 1), (1, T + 1, len(st.sizes))
    keep = torch.arange(T)[None]
    d = dict(
        hz=torch.randn(*shape, 5120),
        s_prime=torch.randn(*shape, 512, requires_grad=True),
        p=torch.randn(*shape, 512, requires_grad=True),
        flags=torch.zeros(*shape, 32),
        a=torch.tensor(st.neutral).expand(action_shape).clone(),
        override_mask=torch.ones(action_shape, dtype=torch.bool),
        scripted_source=torch.full(shape, 2, dtype=torch.uint8),
        pause_mask=torch.zeros(action_shape, dtype=torch.bool),
        mu_logprob=torch.zeros(action_shape),
        next_logits=torch.zeros(*shape, 32),
        nmask=torch.ones(*shape, 32, dtype=torch.bool),
        plan_valid=torch.ones(shape, dtype=torch.bool),
        dijkstra_next=torch.zeros(shape, dtype=torch.long),
        dijkstra_dist=torch.zeros(shape),
        dist=torch.zeros(shape),
        goal_instance_id=torch.ones(shape, dtype=torch.long),
        seg_id=torch.zeros(shape, dtype=torch.long),
        completion=torch.zeros(shape, dtype=torch.bool),
        local_valid=torch.ones(shape, dtype=torch.bool),
        ambiguous=torch.zeros(shape, dtype=torch.bool),
        critic_weight=torch.ones(shape),
        tgt_mask=torch.zeros(*shape, 6, dtype=torch.bool),
        tgt_feat=torch.ones(*shape, 6, 128),
        tfeats=torch.zeros(*shape, 6, 8),
        keep=keep,
        nxt=keep + 1,
        r=torch.zeros(1, T),
        disc=torch.full((1, T), trainer.cfg["rewards"]["gamma_L"]),
        cont=torch.ones(1, T),
        valid=torch.ones(1, T, dtype=torch.bool),
        seg_end=keep == T - 1,
        S=torch.tensor(1.0),
    )
    d["a"][..., 0] = 0
    d["tgt_mask"][..., 0] = True
    d["tfeats"][..., 0, :2] = 0.5
    goal = torch.randn(*shape, 945)
    for case in (
        "approach",
        "zero_area",
        "changed_target",
        "motor_review",
        "student_review",
        "student_unknown",
        "student_held",
    ):
        st.zero_grad(set_to_none=True)
        d["gctx"] = st.goal(goal)
        student_case = case.startswith("student_")
        d["override_mask"].fill_(not student_case)
        d["scripted_source"].fill_(0 if student_case else 2)
        area = (
            torch.linspace(0.04, 0.09, T + 1)
            if case not in ("zero_area", "motor_review") and not student_case
            else torch.zeros(T + 1)
        )
        if case == "motor_review" or student_case:
            monkeypatch.setitem(trainer.lc["bc"], "motor_feedback", True)
            d["motor_positive"] = torch.full(shape, case != "student_unknown", dtype=torch.bool)
            d["motor_holdout"] = torch.full(shape, case == "student_held", dtype=torch.bool)
        d["tfeats"][..., 0, 2] = area
        d["phi"] = phi_target(True, 0.5, 0.5, area, True)[None]
        d["tgt_feat"].fill_(1)
        if case == "changed_target":
            d["tgt_feat"][..., 0, 0] = torch.arange(T + 1)
        loss = trainer.ac(d)["bc"]
        loss.backward()
        if case in ("approach", "motor_review", "student_review"):
            assert loss.item() > 0 and gsum(trainer.groups["ACTOR"]) > 0
            assert gsum(st.goal.parameters()) > 0
        else:
            assert loss.item() == 0 and zero_grads(trainer.groups["ACTOR"])
        assert all(zero_grads(trainer.groups[group]) for group in GROUPS if group != "ACTOR")
        assert d["s_prime"].grad is None and d["p"].grad is None
    st.zero_grad(set_to_none=True)


def test_hindsight_training_scope(trainer, monkeypatch):
    monkeypatch.setitem(trainer.providers, "her", lambda win, lab, *_: hindsight(trainer, win, lab))
    b = trainer.sample()
    assert not torch.equal(b["g"], b["g_sem"])
    assert (b["rows"]["keep"][0, :3] == torch.arange(3)).all()
    assert b["rows"]["valid"][0].sum() == 3 and b["rows"]["cont"][0, 2] == 0
    assert not b["local_valid"][0, 3:].any() and (b["critic_weight"][0] == 0.5).all()

    def run():
        torch.manual_seed(71)
        with torch.no_grad():
            return trainer.parts(b)

    before = run()
    b["g"] = b["g"] + 2
    after = run()
    for key in before.keys() - {"actor", "critic", "bc", "plan", "RL", "D"}:
        torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    assert before["RL"] != after["RL"] and before["D"] != after["D"]
    b["critic_weight"].mul_(0.5)
    b["local_valid"].zero_()
    masked = run()
    torch.testing.assert_close(masked["critic"], after["critic"] / 2)
    torch.testing.assert_close(masked["actor"], after["actor"], rtol=0, atol=0)
    assert masked["RL"] == 0 and masked["D"] == 0 and masked["pred"] == after["pred"]
    b["local_valid"].fill_(True)
    b["local_valid"][0, 3:] = False
    b["lab"]["completion"].zero_()
    b["lab"]["phi"].zero_()
    b["lab"]["phi"][0, 3:] = 100
    b["d"]["override_mask"].zero_()
    b["d"]["override_mask"][0] = 1
    assert run()["bc"] == 0
    b["lab"]["phi"][0, 1] = 1
    assert run()["bc"] > 0


def test_publish_is_approved_snapshot(trainer):
    assert trainer.publish_blob() is None
    trainer.approved.accept(trainer, 0.0)
    blob, side = trainer.publish_blob()
    accepted = blob.clone()
    S, step = trainer.S, trainer.step
    sd = copy.deepcopy(trainer.state_dict())
    trainer.update()
    assert trainer.step == step + 1
    trainer.S = S + 2
    published, later = trainer.publish_blob()
    assert torch.equal(published, accepted) and later == side
    assert later["S"] == S and later["step"] == step
    assert blob.dtype == torch.bfloat16 and blob.device.type == "cpu"
    assert side["params"] + side["assessor_params"] == blob.numel()
    trainer.approved.reject(trainer)
    assert trainer.publish_blob() is None
    assert trainer.step == step and trainer.S == S
    for group in ("student", "assessor", "v1_ema", "v2_ema", "mgr_ema", "psi_version"):
        assert all(torch.equal(v, sd[group][k]) for k, v in trainer.state_dict()[group].items()), group
    trainer.refresh()
    assert trainer.version_id == sd["version_id"] + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_graphed_update_matches_eager(tmp_path):
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    cfg = cfg_small()
    replay = m0.fill(tmp_path / "replay", P, 400, np.random.default_rng(0), capacity=2000)

    def build(graph):
        torch.manual_seed(0)
        st, a = Student(P, R, C, m0.FACTORS, cfg["student"]).to(dev), Assessor(d=32, blocks=1, heads=4).to(dev)
        return Trainer(st, a, replay, cfg, dev, None, graph=graph)

    def parts(tr, relabel=True):
        torch.manual_seed(1)
        tr.student.zero_grad()
        tr.assessor.zero_grad()
        tr.rng, tr.providers = np.random.default_rng(1), m0.providers(replay, cfg, P, np.random.default_rng(1))
        if relabel:
            tr.providers["her"] = lambda win, lab, *_: hindsight(tr, win, lab)
        with torch.autocast("cuda", torch.bfloat16):
            L = tr.parts()
        sum(tr.w[k] * v for k, v in L.items()).backward()
        return {k: v.item() for k, v in L.items()}

    eager, graphed = build(False), build(True)
    parts(graphed)
    assert {k[0] for k in graphed.graphs} == {"core", "wm", "ac"}
    a, b = parts(eager), parts(graphed)
    assert a.keys() == b.keys()
    for k in a:
        assert abs(a[k] - b[k]) <= 3e-2 * max(1.0, abs(a[k])), (k, a[k], b[k])
    for group, ps in eager.groups.items():
        for i, (a, b) in enumerate(zip(ps, graphed.groups[group], strict=True)):
            assert a.grad is not None and b.grad is not None, (group, i)
            error, scale = (a.grad - b.grad).norm(), a.grad.norm().clamp_min(1e-8)
            assert error <= 3e-2 * scale, (group, i, float(error / scale))
    parts(graphed, relabel=False)
    assert sum(k[0] == "wm" for k in graphed.graphs) == 1
    batch = graphed.anchor_inputs([96, 105])
    for first, second in zip(graphed.policy_at(batch), graphed.policy_at(batch), strict=True):
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert all(k[2] == torch.bfloat16 for k in graphed.graphs if k[0] == "core")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_graph_cache_separates_autocast_precision():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    layer = nn.Linear(8, 8).to(dev)
    tr = SimpleNamespace(device=dev, graph=True, graphs={}, open_starts=4, mempool=None)
    inputs = dict(x=torch.randn(8, 8, device=dev))

    def forward(d):
        return dict(y=layer(d["x"]))

    with torch.no_grad():
        for enabled in (True, False, True):
            with torch.autocast("cuda", torch.bfloat16, enabled=enabled):
                expected = forward(inputs)["y"]
                actual = Trainer.graphed(tr, "precision", forward, [], inputs)["y"]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(tr.graphs) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_graph_backward_aligns_gradients_with_differentiable_outputs():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    weight = nn.Parameter(torch.tensor(3.0, device=dev))
    tr = SimpleNamespace(device=dev, graph=True, graphs={}, open_starts=4, mempool=None)

    def forward(d):
        x = d["x"]
        return dict(
            metric=x.detach().sum(), square=x.square().sum(), constant=x.new_ones(()), product=(x * weight).sum()
        )

    for values in ([2.0, 4.0], [1.0, 5.0]):
        inputs = dict(x=torch.tensor(values, device=dev, requires_grad=True))
        expected = forward(inputs)
        eager = torch.autograd.grad(expected["square"] + 2 * expected["product"], [inputs["x"], weight])
        actual = Trainer.graphed(tr, "mixed_grad", forward, [weight], inputs)
        got = torch.autograd.grad(actual["square"] + 2 * actual["product"], [inputs["x"], weight])
        for a, b in zip(got, eager, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert len(tr.graphs) == 1


class FakeSnap:
    def __init__(self, rng, n=6):
        self.views = rng.standard_normal((n, 8, 256)).astype(np.float16)
        self.view_count, self.merged_into, self.next_id = np.full(n, 8), np.full(n, -1), n
        self.merged_into[2], self.view_count[0] = 0, 7

    def known(self, ids):
        ids = np.asarray(ids)
        ok = (ids >= 0) & (ids < self.next_id)
        return ok & (self.merged_into[np.where(ok, ids, 0)] == -1)

    def desc(self, ids, view):
        ids, view = np.broadcast_arrays(np.asarray(ids), np.asarray(view))
        ok = self.known(ids) & (view < self.view_count[np.where(ids >= 0, ids, 0) % self.next_id])
        v = self.views[np.where(ok, ids, 0), view]
        return np.where(ok[..., None], v, np.float16(0))


def shape(doc, B, n, P):
    return tuple(int(d) if d.isdigit() else {"B": B, "T+1": n, "P": P}[d] for d in doc[1 : doc.index("]")].split(","))


def test_labels_m1():
    rng, cfg = np.random.default_rng(0), cfg_small()
    B, W, bi = 2, 9, cfg["learn"]["burnin"]
    n = W - bi
    win = dict(F=np.zeros((B, W, P, 128), np.float16), lag=rng.integers(0, 2, (B, W)).astype(np.uint8))
    win.update(nocontrol=rng.integers(0, 2, (B, W)).astype(np.uint8), planner_ids=rng.integers(-1, 9, (B, W, 32)))
    win["node_id"] = np.array([[-1, 0, 1, 2, 3, 6, 5, 4, 1], [3, 3, 2, 2, 2, 1, 0, 0, -1]], np.int32)
    win["view_idx"] = np.array([[-1, 0, 1, 2, 3, 4, 5, -1, 7], [0, 1, 2, 3, 4, 5, 6, 7, -1]], np.int8)
    snap = FakeSnap(rng)
    lab = rewards.labels(win, snap, cfg)
    assert set(lab) == set(LABEL_KEYS)
    for k, doc in LABEL_KEYS.items():
        assert lab[k].shape == shape(doc, B, n, P), (k, lab[k].shape, doc)
    ids, node, view = (win[k][:, bi:] for k in ("planner_ids", "node_id", "view_idx"))
    assert (lab["mask"] == np.maximum(win["lag"], win["nocontrol"])[:, bi:]).all()
    known = (node >= 0) & (node < 6) & (node != 2)
    fresh = view < snap.view_count[np.where(known, node, 0)]
    assert known.sum() == 7 and (lab["loc_valid"] == (known & (view >= 0) & fresh)).all()
    assert lab["loc_valid"].sum() == 5
    for b, t in zip(*np.nonzero(lab["loc_valid"]), strict=True):
        assert (lab["loc_target"][b, t] == snap.views[node[b, t], view[b, t]]).all()
    assert lab["loc_target"].dtype == np.float16 and not lab["loc_target"][~known].any()
    kn = (ids >= 0) & (ids < 6) & (ids != 2)
    assert lab["nmask"].dtype == np.uint8 and (lab["nmask"] == kn).all() and 0 < kn.sum() < kn.size
    assert (lab["node_desc"][kn] == snap.views[ids[kn], 0]).all() and not lab["node_desc"][~kn].any()
    assert (lab["ground_id"] == -1).all()
    for k in set(LABEL_KEYS) - {"mask", "loc_target", "loc_valid", "node_desc", "nmask", "ground_id"}:
        assert not lab[k].any(), k
    assert lab["dijkstra_next"].dtype == np.int64 and lab["type"].dtype == np.int64 and lab["k"].dtype == np.float32
    lab0 = rewards.labels(win, None, cfg, bi)
    assert {k: v.shape for k, v in lab0.items()} == {k: v.shape for k, v in lab.items()}
    assert not lab0["loc_valid"].any() and not lab0["nmask"].any() and not lab0["node_desc"].any()
    assert not lab0["loc_target"].any() and (lab0["mask"] == lab["mask"]).all()


def test_holdout_eval_and_fstar(trainer):
    acc, lc = trainer.holdout_eval()
    assert acc.shape == (len(trainer.student.sizes),) and np.isfinite(acc).all()
    assert np.isnan(lc) or -1 <= lc <= 1
    trainer.evaluate_idm(force=True)
    assert trainer.idm_count.max() < trainer.cfg["perception"]["idm"]["arm_min_holdout_ticks"]
    assert trainer.f_star == -1 and not trainer.idm_armed
    side = trainer.sidecar()
    json.dumps(side)
    assert side["idm_count"] == trainer.idm_count.tolist()
    assert not side["idm_armed"]


def test_anchor_gate_restores_all_groups(trainer):
    if trainer.step == 0:
        trainer.update()
    trainer.providers["anchors"] = lambda: [(1, t, 1) for t in [91, *range(90, 190, 9)]]
    trainer.approved.accept(trainer, 0.0)
    assert trainer.anchor_check()
    assert len(trainer.anchor_refs) == 13 and sum(r["heldout"] for r in trainer.anchor_refs.values()) == 12
    assert np.array_equal(
        trainer.anchor_refs[91]["goal"], trainer.replay.goal_inputs(int(trainer.replay.m["goal_instance_id"][91]))
    )
    accepted = copy.deepcopy(trainer.state_dict())
    work = trainer.counters.copy()
    trainer.update()
    trainer.idm_only_step()
    with torch.no_grad():
        for group in trainer.groups.values():
            for p in group:
                p.add_(0.03)
        trainer.student.actor.out.weight.zero_()
        trainer.student.actor.out.bias.fill_(-20)
        offset = 0
        for size in trainer.student.sizes:
            trainer.student.actor.out.bias[offset] = 20
            offset += size
        for module in (trainer.v1_ema, trainer.v2_ema, trainer.mgr_ema, trainer.version.net):
            for p in module.parameters():
                p.add_(0.1)
        for opt in trainer.opt.values():
            for state in opt.state.values():
                for value in state.values():
                    if torch.is_tensor(value):
                        value.add_(1)
    trainer.S, trainer.S_H, trainer.version_id = 10, 20, 3
    trainer.metrics["tau_K"], trainer.metrics["kappa_validated"] = 0.9, True
    assert not trainer.anchor_check()
    assert (
        trainer.metrics["anchor_rise"] > trainer.cfg["anchors"]["max_kl_rise"] * trainer.metrics["anchor_baseline_kl"]
    )
    assert trainer.publish_blob() is None and trainer.approved.restores > 0
    actual = trainer.state_dict()
    assert trainer.counters["full_updates"] == work["full_updates"] + 1
    assert trainer.counters["idm_only_updates"] == work["idm_only_updates"] + 1
    for name in ("student", "assessor", "v1_ema", "v2_ema", "mgr_ema", "psi_version"):
        assert all(torch.equal(value, accepted[name][key]) for key, value in actual[name].items()), name
    for group in GROUPS:
        for key, state in actual["opt"][group]["state"].items():
            assert all(torch.equal(value, accepted["opt"][group]["state"][key][k]) for k, value in state.items()), group
    for name in ("S", "S_H", "version_id", "step", "idm_steps", "w_v"):
        assert actual[name] == accepted[name]
    assert actual["metrics"]["tau_K"] == accepted["metrics"]["tau_K"]
    assert actual["metrics"]["kappa_validated"] == accepted["metrics"]["kappa_validated"]
    trainer.skill_probe()
    with torch.no_grad():
        actor = trainer.student.actor
        actor.out.weight.zero_()
        actor.out.bias.fill_(-100)
        offset = 0
        for size, action in zip(trainer.student.sizes, trainer.replay.m["a"][91], strict=True):
            actor.out.bias[offset + (int(action) + 1) % size] = 100
            offset += size
    trainer.skill_probe()
    assert trainer.skill_scale[1] == 2 and trainer.metrics["skill_likelihood_ratio"][1] < 0.5
    trainer.load_state_dict(accepted)
    trainer.providers.pop("anchors")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_qh_backup_propagates_star(tmp_path):
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    cfg, rng = cfg_small(), np.random.default_rng(0)
    replay = m0.fill(tmp_path / "replay", P, 400, rng, capacity=2000)
    torch.manual_seed(0)
    st, assessor = Student(P, R, C, m0.FACTORS, cfg["student"]).to(dev), Assessor(d=32, blocks=1, heads=4).to(dev)
    tr = Trainer(st, assessor, replay, cfg, dev, None, graph=False)
    n, tau = 8, 120.0

    def rn(*shape):
        return torch.as_tensor(rng.standard_normal(shape, dtype=np.float32), device=dev)

    hz, desc = rn(n + 3, st.mgr.a_h[0].in_features), rn(n + 3, 256)
    lin, lflags = rn(n + 3, 8, 520), rn(n + 3, 16)
    lmask, goals = torch.ones(n + 3, 8, device=dev), rn(n + 1, 945)
    s, e = np.r_[np.arange(n), n + 1], np.r_[np.arange(1, n + 1), n + 2]
    cands, cand_mask = torch.zeros(n + 1, 2, 945, device=dev), torch.zeros(n + 1, 2, device=dev)
    cands[: n - 1, 0], cand_mask[: n - 1, 0] = goals[1:n], 1
    R_root = torch.zeros(n + 1, device=dev)
    R_root[n - 1] = 1
    at = dict(goal=goals[: n + 1], cands=cands, cand_mask=cand_mask, R_root=R_root)
    at.update(tau=torch.full((n + 1,), tau, device=dev), c=torch.ones(n + 1, device=dev))
    at["outcome"] = torch.zeros(n + 1, dtype=torch.long, device=dev)
    for k, i in (("start", s), ("end", e)):
        at.update({f"ledger_in_{k}": lin[i], f"ledger_mask_{k}": lmask[i]})
        at.update({f"ledger_flags_{k}": lflags[i], f"desc_node_{k}": desc[i]})

    @torch.no_grad()
    def q():
        m = st.mgr_forward(hz[s], desc[s], st.ledger(lin[s], lmask[s]), lflags[s], st.goal(goals[: n + 1])[:, None])
        return torch.minimum(twohot_decode(m["Q_H1"][:, 0]), twohot_decode(m["Q_H2"][:, 0])).cpu().numpy()

    before, opt = q(), tr.opt["MGR"]
    for g in opt.param_groups:
        g["lr"] = 1e-3
    for _ in range(600):
        tr.attempts(at, hz[s], hz[e])["qh"].backward()
        nn.utils.clip_grad_norm_(tr.groups["MGR"], tr.clip["MGR"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema_(tr.mgr_ema, st.mgr, cfg["learn"]["opt"]["qh_ema"])
    after, disc = q(), np.exp(-tau / cfg["manager"]["gamma_H_seconds"])
    print("\nQ_H before", before.round(3), "\nQ_H after", after.round(3), "\nchain", disc ** np.arange(n)[::-1])
    assert after[n - 1] > 0.8 and after[0] > before[0] + 0.2 and (np.diff(after[:n]) > 0).all()
    assert abs(after[0] - disc ** (n - 1)) < 0.15 and abs(after[n]) < 0.1


def test_grounding_gradient_uses_label_goal_and_leaves_active_semantics_alone(trainer):
    st, bi, T = trainer.student, trainer.lc["burnin"], trainer.lc["T"]
    win = trainer.replay.sample_windows(2, T + 1, bi, np.random.default_rng(88), **trainer.sw)
    lab = {k: torch.as_tensor(v) for k, v in trainer.providers["labels"](win, None).items()}
    hz = torch.randn(2, T + 1, st.d_h + st.d_z, requires_grad=True)
    lt = torch.randn(2, T + 1, 256, requires_grad=True)
    features = torch.tensor(win["F"][:, bi:].astype(np.float32), requires_grad=True)
    goal = torch.randn(2, T + 1, 945, requires_grad=True)
    params = tuple(st.grounder.parameters())
    first = trainer.sem(hz, features, goal, lt, lab)["ground"]
    grads = torch.autograd.grad(first, params + (hz, lt, features, goal), allow_unused=True)
    second = trainer.sem(hz + 3, features, -goal, lt - 7, lab)["ground"]
    changed = torch.autograd.grad(second, params)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    for a, b in zip(grads[: len(params)], changed, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert grads[len(params)] is None and grads[len(params) + 1] is None and grads[-1] is None
    lab["ground_e_g"] = -lab["ground_e_g"]
    assert not torch.isclose(first, trainer.sem(hz, features, goal, lt, lab)["ground"])
