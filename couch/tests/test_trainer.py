import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.learn.trainer import Trainer
from couch.student.model import Student

spec = importlib.util.spec_from_file_location("m0_learner", Path(__file__).parents[2] / "scripts" / "m0_learner.py")
m0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m0)

P, R, C = 12, 3, 4
GROUPS = ["WM", "MEM", "PLAN", "ACTOR", "CRITIC", "SEM", "MGR", "ASSESSOR"]
LABEL_KEYS = {
    "completion": "[B,T+1] u8/bool",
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
    ref = torch.cat([p.detach().reshape(-1) for p in trainer.student.parameters()]).to(torch.bfloat16)
    assert blob.dtype == torch.bfloat16 and blob.device.type == "cpu" and torch.equal(blob, ref.cpu())
    assert side["params"] == blob.numel()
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
