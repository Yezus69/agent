from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.control_retry import best_retry, fit_retry, retry_bias
from couch.agent.one import NB, STICK


def test_untrained_or_uncertain_retry_preserves_native_choices():
    h = torch.zeros(2, 4)
    a = torch.zeros(2, NB + 1, dtype=torch.long)
    a[:, 0] = 12
    a[0, 1] = 1
    assert torch.equal(retry_bias(h, a), torch.zeros(2, STICK + NB))
    width = STICK + NB
    state = dict(projection=torch.zeros(4 + width + 1, 6), weights=torch.zeros(7, width),
                 covariance=torch.zeros(7, width, 7, width), stick_support=torch.zeros(STICK, STICK, dtype=torch.bool),
                 button_support=torch.zeros(NB, 2, 2, dtype=torch.bool), control_support=torch.zeros(STICK, dtype=torch.bool),
                 noise=torch.tensor(1.))
    state["weights"][0, [2, 5, 7]] = 2.
    state["weights"][0, STICK] = -1.
    state["control_support"][12] = True
    state["stick_support"][12, [2, 7]] = True
    state["button_support"][0, 1, 0] = True
    state["covariance"][0, 7, 0, 7] = 2.
    expected = torch.zeros(2, width)
    expected[:, 2] = 2.
    expected[0, STICK] = -1.
    torch.testing.assert_close(retry_bias(h, a, state), expected)
    picked = best_retry(expected, a)
    assert picked[:, 0].tolist() == [2, 2] and torch.equal(picked[:, 1:], a[:, 1:])
    expected[:, 2] = .5
    picked = best_retry(expected, a)
    assert picked[:, 0].tolist() == [12, 2] and picked[:, 1].tolist() == [0, 0]
    assert torch.equal(best_retry(torch.zeros_like(expected), a), a)
    expected[:, 2] = 2.
    half = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    torch.testing.assert_close(retry_bias(h[None].half(), a[None], half), expected[None].half())
    a[1, 0] = 5
    assert not retry_bias(h, a, state)[1].any()


def test_empty_and_unverified_receipts_cannot_activate_retry():
    h = torch.zeros(0, 4)
    pad = torch.zeros(0, NB + 1, dtype=torch.long)
    group = torch.empty(0, dtype=torch.long)
    empty, report = fit_retry(h, pad, pad, group.float(), group.float(), group)
    assert empty == {} and report["assigned"] == 0 and not report["armed"]
    h = torch.zeros(1, 4)
    pad = torch.zeros(1, NB + 1, dtype=torch.long)
    group = torch.tensor([4])
    bad = torch.tensor([float("nan")])
    empty, report = fit_retry(h, pad, pad, bad, bad, group, randomized=torch.tensor([False]))
    assert not empty and report["assigned"] == 0
    with pytest.raises(ValueError, match="finite"):
        fit_retry(h, pad, pad, bad, bad, group, randomized=torch.tensor([True]))
    with pytest.raises(ValueError, match="randomized"):
        fit_retry(h, pad, pad, bad, bad, group, randomized=torch.tensor([1]))


def test_pooled_effect_uses_random_assignments_and_keeps_repeat_as_its_control():
    half = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan/retry_collection/half"
    files = sorted(half.glob("A?/rows_*.npz"))
    if not files:
        pytest.skip("native randomized first-half recordings are not installed")
    blocks = []
    for file in files:
        with np.load(file) as data:
            blocks.append({k: data[k] for k in ("h", "original_pad", "detour_pad", "before", "after")} |
                          dict(body=data["body"] + 1000 * int(file.parent.name[1:]), randomized=data["randomized"] & data["delivered"]))
    rows = {k: np.concatenate([d[k] for d in blocks]) for k in blocks[0]}
    learned, report = fit_retry(**rows, pool_actuators=True)
    assert report["family_counts"] == [110, 102, 107]
    assert learned["family_gain"][0] > 0 and learned["family_gain"][1] == 0
    shuffled, _ = fit_retry(**rows, pool_actuators=True, shuffle_seed=26113490)
    assert not shuffled


def test_automatic_family_requires_transfer_to_later_randomized_receipts():
    from couch.agent.control_retry import _future_family
    root = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan/retry_collection"
    files = sorted(root.glob("play/A?/retry/rows_*.npz"))
    if not (root / "play/receipts.json").is_file() or not files:
        pytest.skip("complete native recovery trials are not installed")
    parts = []
    for path in files:
        worker = int(path.parents[1].name[1:])
        with np.load(path) as z:
            assert z["randomized"].all()
            parts.append(dict(a=z["original_pad"], b=z["detour_pad"], y=z["after"]-z["before"],
                              stream=np.full(len(z["start"]), worker), start=z["start"], body=z["body"], admitted=z["delivered"]))
    p = {k: torch.from_numpy(np.concatenate([v[k] for v in parts])) for k in parts[0]}
    p["body"] = torch.stack((p["stream"], p["body"]), 1).unique(dim=0, return_inverse=True)[1]
    p["y"] = p["y"].float()
    learned, report = _future_family(**p, span=18, report={})
    check = report["future_family"]
    assert learned["family_gain"][0] > 0 and learned["family_gain"][1] == 0
    assert (check["held"], check["delivered"]["rows"], check["bodies"], check["family"]) == (468, 459, 96, 1)
    assert min(check['all_assigned'][k][1] for k in ('vs_repeat', 'vs_shuffle')) > 0

    rng = torch.Generator().manual_seed(26113490)
    for g in p["body"].unique():
        rows = (p["body"] == g).nonzero().flatten()
        later = rows[p["start"][rows].argsort()][len(rows)//2:]
        shuffled = later[torch.randperm(len(later), generator=rng)]
        p["a"][later], p["b"][later] = p["a"][shuffled], p["b"][shuffled]
    unarmed, falsified = _future_family(**p, span=18, report={})
    assert falsified["future_family"]["family"] == check["family"] and not unarmed
    from couch.agent.retry import RetryHead
    head = RetryHead(4)
    head.install(learned)
    head.install(unarmed)
    assert head.armed and torch.equal(head.family_gain, learned["family_gain"])


def test_contextual_arm_uses_original_stick_and_confidence_before_overriding_ordinary():
    from couch.agent.control_retry import opportunity_arm
    h = torch.zeros(3, 4)
    pad = torch.zeros(3, NB+1, dtype=torch.long)
    pad[:,0] = torch.tensor([8,8,9])
    pre = torch.tensor([-2.,2.,-2.])
    assert opportunity_arm(h,pad,pre).tolist() == [3,3,3]
    width = STICK+5
    weights = dict(op_projection=torch.zeros(6,4), op_value=torch.zeros(4,width),
                   op_cov=torch.zeros(3,width,width), op_support=torch.zeros(3,STICK,dtype=torch.bool))
    weights["op_projection"][-2,3] = 1.
    weights["op_value"][3,0] = .5
    weights["op_value"][1,4] = -1.
    weights["op_support"][1,8] = True
    assert opportunity_arm(h,pad,pre,weights).tolist() == [1,3,3]
    weights["op_cov"][1,0,0] = 1.
    assert opportunity_arm(h[None].half(),pad[None],pre[None],weights).tolist() == [[3,3,3]]


def test_contextual_fit_keeps_legacy_receipts_out_of_four_arm_certification():
    from couch.agent.control_retry import _op_evaluate, fit_opportunity
    root = Path(__file__).resolve().parents[2] / "runs/lab/Astra/20261117/plan/retry_collection"
    if not all((root / "retained" / name).is_file() for name in ("eligible.npz", "path.npz")):
        pytest.skip("verified original-screen retry outcomes are not installed")
    recorded = {}
    for f in sorted(root.glob("play/A?/retry/rows_*.npz")):
        with np.load(f) as z:
            for b,t,h in zip(z["body"],z["start"],z["h"],strict=True):
                recorded[int(f.parents[1].name[1:]),int(b),int(t)] = h
    with np.load(root/"retained/eligible.npz") as z, np.load(root/"retained/path.npz") as path:
        k = z["eligible"]
        w,b,t = (z[key][k] for key in ("worker","body","start"))
        h = torch.from_numpy(np.stack([recorded[i,j,s] for i,j,s in zip(w,b,t,strict=True)])).float()
        a,d = torch.from_numpy(z["original"][k]).long(),torch.from_numpy(z["alternate"][k]).long()
        p = torch.from_numpy(z["initial"][k]).float()
        whole = torch.from_numpy(path["whole"][k]).float()
        final = torch.from_numpy((z["after"]-z["before"])[k]).float()
    w,b,t = (torch.from_numpy(v).long() for v in (w,b,t))
    g = torch.stack((w,b),1).unique(dim=0,return_inverse=True)[1]
    arm = torch.where((a==d).all(1),3,torch.where(a[:,0]!=d[:,0],1,2))
    empty, report = fit_opportunity(h,a,p,arm,whole,g,t,w,randomized=torch.ones(len(h),dtype=torch.bool),span=18)
    assert not empty and "support" in report["reason"]
    failed, entire = _op_evaluate(h,a,p,arm,whole,g,t,w,18,(1,2,3))
    assert not failed and entire["held_bodies"]==93 and entire["vs_free"][1] <= 0
    _, old = _op_evaluate(h,a,p,arm,final,g,t,w,18,(1,2,3))
    assert old["held"] == entire["held"] and old["vs_free"][1] > 0
    shuffled = final.clone()
    for worker in w.unique():
        ix = (w==worker).nonzero().flatten()
        cutoff = (t[ix].max()+t[ix].min())//2
        later = ix[t[ix]-18 >= cutoff]
        shuffled[later] = final[later.flip(0)]
    _, changed = _op_evaluate(h,a,p,arm,shuffled,g,t,w,18,(1,2,3))
    assert changed["chosen"] == old["chosen"] and changed["shuffled"] == old["shuffled"]
