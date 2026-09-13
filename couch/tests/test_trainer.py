import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.learn import rewards
from couch.learn.trainer import Trainer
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
    "patch_target": "[B,T+1,P] soft",
    "visible": "[B,T+1]",
    "ground_valid": "[B,T+1]",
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


def test_state_and_publish(trainer):
    blob, side = trainer.publish_blob()
    st, asr = (torch.cat([p.detach().reshape(-1) for p in m.parameters()]) for m in (trainer.student, trainer.assessor))
    assert blob.dtype == torch.bfloat16 and blob.device.type == "cpu"
    assert torch.equal(blob, torch.cat([st, asr]).to(torch.bfloat16).cpu())
    assert side["params"] == st.numel() and side["assessor_params"] == asr.numel()
    assert side["params"] + side["assessor_params"] == blob.numel()
    assert set(side) >= {
        "tau_K",
        "kappa_validated",
        "S",
        "S_H",
        "w_v",
        "assessor_version",
        "lambda_prior",
        "w_im",
        "H_eff",
    }
    assert side["w_v"] == 1.0 and side["assessor_version"] == 0
    sd = copy.deepcopy(trainer.state_dict())
    S, step, v1 = trainer.S, trainer.step, copy.deepcopy(trainer.v1_ema.state_dict())
    trainer.update()
    assert trainer.step == step + 1
    assert not all(torch.equal(a, b) for a, b in zip(trainer.v1_ema.state_dict().values(), v1.values(), strict=True))
    trainer.load_state_dict(sd)
    assert trainer.step == step and trainer.S == S
    assert all(torch.equal(a, b) for a, b in zip(trainer.v1_ema.state_dict().values(), v1.values(), strict=True))
    trainer.refresh()
    assert trainer.version_id == 1 and trainer.version.w == 1.0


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

    def parts(tr):
        torch.manual_seed(1)
        tr.rng, tr.providers = np.random.default_rng(1), m0.providers(replay, cfg, P, np.random.default_rng(1))
        with torch.autocast("cuda", torch.bfloat16):
            L = tr.parts()
        sum(tr.w[k] * v for k, v in L.items()).backward()
        out = {k: v.item() for k, v in L.items()}
        out.update({f"gnorm_{g}": torch.nn.utils.get_total_norm(ps).item() for g, ps in tr.groups.items()})
        tr.student.zero_grad()
        tr.assessor.zero_grad()
        return out

    eager, graphed = build(False), build(True)
    parts(graphed)
    assert {k[0] for k in graphed.graphs} == {"core", "wm", "ac"}
    assert "scan" not in vars(graphed.student.rssm) and "forward" not in vars(graphed.student.ring)
    a, b = parts(eager), parts(graphed)
    assert a.keys() == b.keys()
    for k in a:
        assert abs(a[k] - b[k]) <= 3e-2 * max(1.0, abs(a[k])), (k, a[k], b[k])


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
    for k in set(LABEL_KEYS) - {"mask", "loc_target", "loc_valid", "node_desc", "nmask"}:
        assert not lab[k].any(), k
    assert lab["dijkstra_next"].dtype == np.int64 and lab["type"].dtype == np.int64 and lab["k"].dtype == np.float32
    lab0 = rewards.labels(win, None, cfg, bi)
    assert {k: v.shape for k, v in lab0.items()} == {k: v.shape for k, v in lab.items()}
    assert not lab0["loc_valid"].any() and not lab0["nmask"].any() and not lab0["node_desc"].any()
    assert not lab0["loc_target"].any() and (lab0["mask"] == lab["mask"]).all()


def test_holdout_eval_and_fstar(trainer):
    sizes = np.array(trainer.student.sizes)
    S, rc = len(sizes), trainer.cfg["runtime"]["controllability"]
    acc, lc = trainer.holdout_eval()
    assert acc.shape == (S,) and acc.dtype == np.float32 and (acc >= 0).all() and (acc <= 1).all()
    assert np.isnan(lc) or -1 <= lc <= 1
    assert np.allclose(trainer.idm_chance, 1 / sizes) and list(sizes) == [25] + [3] * 14
    assert trainer.f_star == -1 and trainer.idm_acc is None
    _, side = trainer.publish_blob()
    assert side["f_star"] == -1 and side["idm_acc"] == [] and side["idm_armed"] is False and side["loc_cos"] is None
    every = trainer.cfg["anchors"]["check_every_updates"]
    trainer.step = every - 1
    trainer.update()
    f = trainer.f_star
    assert trainer.step == every and trainer.idm_acc.shape == (S,) and f == int(np.nanargmax(trainer.idm_acc))
    _, side = trainer.publish_blob()
    json.dumps(side)
    assert side["f_star"] == f and side["idm_acc"] == trainer.idm_acc.tolist()
    assert side["idm_armed"] == bool(trainer.idm_acc[f] >= rc["arm_at_idm_acc_x_chance"] / sizes[f])
    assert side["loc_cos"] is None or -1 <= side["loc_cos"] <= 1
    trainer.idm_acc, t_sel = np.eye(S, dtype=np.float32)[5], trainer.f_star_t
    trainer.evaluate()
    assert trainer.f_star == f and trainer.f_star_t == t_sel and trainer.idm_acc.argmax() == 5
    trainer.f_star_t -= rc["factor_reselect_min"] * 60
    trainer.evaluate()
    assert trainer.f_star == 5 and trainer.f_star_t > t_sel and trainer.idm_acc[5] >= 0.8
    assert trainer.publish_blob()[1]["idm_armed"] is True
