import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.control_verb import VerbHead, fit_verbs
from couch.agent.one import NB


def test_restore_install_keep_slot_ids_and_clear_unknowns():
    head = VerbHead(8)
    ids = torch.tensor([4, 1])
    basis = torch.arange(54.).reshape(2, 9, 3)
    read = torch.arange(2*NB*5.).reshape(2, NB, 5)
    head.restore(ids, basis, read)
    head.install(torch.tensor([1, 3]), -basis[0], -read)
    assert head.ids.tolist() == [4, 1, 3]
    torch.testing.assert_close(head.basis, torch.stack((basis[0], -basis[0], -basis[0])))
    torch.testing.assert_close(head.read, torch.stack((read[0], -read[0], -read[1])))
    before = head.read.clone()
    with pytest.raises(ValueError):
        head.install(torch.tensor([1, 1]), basis, read)
    assert torch.equal(head.read, before)
    h, p = torch.zeros(4, 8), torch.zeros(4, NB+1)
    p[1, 1:] = 1
    s = head.scores(h, p, torch.tensor([0, 0, -1, 100]))
    torch.testing.assert_close(s[0]-s[1], 2*read[0,:,4])
    assert not s[2:].any()
    head.restore(head.ids[:0], head.basis[:0], head.read[:0])
    assert not head.scores(h, p, torch.zeros(4, dtype=torch.long)).any()


LAB = Path(__file__).resolve().parents[2]/'runs/lab/Astra/20261117/plan/retry_opportunity/verbs'


@pytest.mark.skipif(not (LAB/'frozen_read.npz').exists(), reason="own recorded native verb experiment absent")
@pytest.mark.parametrize("seed,key", [(None, "read"), (25811, "sham")])
def test_recorded_verb_fit_reproduces_sealed_native_choices(seed, key):
    spec = importlib.util.spec_from_file_location("archived_verbs", LAB/'experiment.py')
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)
    g, _, h, buttons, _, k, y = exp.load('train')
    @lru_cache(32)
    def pads(file):
        with np.load(file) as z:
            return z['ordinary_pad'][:,0].copy()
    def full_pads(which):
        return np.stack([pads(r['file'])[r['row']] for r in json.loads((LAB/'enrollment.json').read_text())[which]])
    p = full_pads('train')
    assert np.array_equal(p[:, 1:], buttons)
    valid = np.ones(len(h)+1, dtype=bool)
    valid[-1] = False
    def extra(x):
        return np.concatenate((x, x[:1]))
    y_extra = extra(y)
    y_extra[-1] = np.nan
    basis, read = fit_verbs(extra(h), extra(p), extra(k), y_extra, extra(g), valid, shuffle_seed=seed)
    if seed is None:
        single_basis, single_read = fit_verbs(h,p,k,y[:,:1],g,valid[:-1])
        single = VerbHead(h.shape[1])
        single.install(torch.tensor([9]), single_basis, single_read)
    head = VerbHead(h.shape[1])
    head.install(torch.arange(2), basis, read)
    _, _, h, buttons, _, _, _ = exp.load('held')
    ordinary = torch.from_numpy(full_pads('held'))
    assert np.array_equal(ordinary[:, 1:].numpy(), buttons)
    seal = dict(np.load(LAB/'frozen_read.npz'))
    X, free = exp.inputs(h.astype(float), buttons, seal)
    if seed is None:
        predicted = single.scores(torch.from_numpy(h), ordinary, torch.zeros(len(h), dtype=torch.long))
        true = ((X-free[:,None])@seal[key])[:,:,0]
        np.testing.assert_allclose(predicted.numpy(), true, atol=2e-6, rtol=2e-5)
    expected = exp.probabilities(X@seal[key])
    for j in range(2):
        s = head.scores(torch.from_numpy(h), ordinary, torch.full((len(h),),j))
        d = s[:,:,None] - s[:,None,:]
        probability = (2*(d>0).sum(2)+(d==0).sum(2)).double()/NB**2
        np.testing.assert_array_equal(probability.numpy(), expected[:,j])


@pytest.mark.parametrize("fault,reason", [(None,"complete"),("drop","receipt"),("wrong","receipt"),
                                          ("dark","dark"),("restart","life"),("unavailable","unavailable"),("close","stopped")])
def test_mixed_verb_release_leaves_unrelated_goal_and_factors_unchanged(tmp_path, monkeypatch, fault, reason):
    from couch.agent.one import GRID,K
    from couch.agent.retry import Retry,RetryHead
    from couch.tests.test_retry import NativeBuffers
    model = NativeBuffers()
    model.retry = RetryHead(4)
    model.verbs = VerbHead(4)
    read = torch.zeros(2, NB, 5)
    read[0, 0, 0] = read[1, 1, 0] = 1
    model.verbs.install(torch.tensor([5,2]),torch.zeros(5,3),read)
    actor = Retry(model,3,3,1,tmp_path,False,verb_slots=np.array([0,1,-1]))
    monkeypatch.setattr(actor,"ranks",lambda net,t,b,p:np.full(len(b),.25))
    class Pair:
        def integers(self,n,size):
            assert n == NB and size == 2
            return np.array([0,1])
    actor.rng = Pair()
    last = np.zeros((3,NB+1),np.uint8)
    last[:,0] = 7
    for t in range(4 if fault=="close" else 9):
        lit, available, received = [np.ones(3,bool) for _ in range(3)]
        life = np.zeros(3,int)
        incoming = last.copy()
        if t==4:
            if fault=="drop": received[0]=False
            if fault=="wrong": incoming[0,3]^=1
            if fault=="dark": lit[0]=False
            if fault=="restart": life[0]=1
            if fault=="unavailable": available[0]=False
        pad=last.copy()
        pad[:,0]=7 if t<6 else t+1
        pad[:,1:]=(t+np.arange(NB))%2
        ordinary=pad.copy()
        held, fresh, kind=np.zeros(3,bool),np.ones(3,bool),np.zeros(3,np.uint8)
        active=actor.step(t,model,torch.zeros(3,*GRID,K,dtype=torch.int8),(),torch.zeros(3,4),
                          incoming,received,lit,life,pad,held,fresh,kind,available)
        expected=np.array([3<=t<(6 if fault in (None,"close") else 4),5<=t<8,False])
        np.testing.assert_array_equal(active,expected)
        for i in range(2):
            if expected[i]: ordinary[i,i+1]^=1
        np.testing.assert_array_equal(pad,ordinary)
        np.testing.assert_array_equal(fresh,~expected)
        np.testing.assert_array_equal(kind,np.where(expected,6,0))
        last=pad
    actor.close()
    log=[json.loads(line) for line in (tmp_path/"verb_trials.jsonl").read_text().splitlines()]
    records=[r for r in log if r["body"]==0]
    assert [r["event"] for r in records]==["eligible","start","end"]
    assert records[1]["slot"]==0 and records[1]["bit"]==0 and records[-1]["reason"]==reason
    assert all(r["body"]!=2 for r in log)
    if fault!="close":
        assert [(r["bit"],r["slot"]) for r in log if r["body"]==1 and r["event"]=="start"]==[(1,1)]


@pytest.mark.skipif(not (LAB/'aligned.pt').exists(), reason="native own-play fitted checkpoint absent")
def test_native_checkpoints_restore_all_held_actions_and_old_state():
    from scripts.one import load_net
    from couch.agent.one import fit_state
    from couch.agent.retry import policy_basis
    sealed=np.load(LAB/'held_physical_policy.npz')
    obs,ordinary,start,body=[],[],[],[]
    for p in sorted((LAB.parent/'play/A2/retry_continuation').glob('rows*.npz')):
        with np.load(p) as z:
            ix=np.flatnonzero((z['arm']==2)|(z['arm']==3))
            obs.append(z['h'][ix]);ordinary.append(z['ordinary_pad'][ix,0])
            start.extend(z['start'][ix]);body.extend(z['body'][ix])
    np.testing.assert_array_equal(start,sealed['start'])
    np.testing.assert_array_equal(body,sealed['body'])
    h=torch.from_numpy(np.concatenate(obs))
    pad=torch.from_numpy(np.concatenate(ordinary))
    base,old=load_net(LAB.parent.parent/'target_now/g6_motor.pt','cpu')
    expected_hash=json.loads((LAB.parent/'play/A2/retry_continuation/source.json').read_text())['policy']
    assert policy_basis(base)==expected_hash
    for which in ('aligned','sham'):
        net,state=load_net(LAB/f'{which}.pt','cpu')
        names=[r['request'] for r in json.loads((LAB/'goals.json').read_text())['goals']]
        assert [state['goals'][gid] for gid in net.verbs.ids]==names
        for slot in range(2):
            score=net.verbs.scores(h,pad,torch.full((len(h),),slot))
            d=score[:,:,None]-score[:,None,:]
            pi=(2*(d>0).sum(2)+(d==0).sum(2)).double()/NB**2
            np.testing.assert_array_equal(pi.numpy(),sealed[which][:,slot])
        ids=net.verbs.ids.clone()
        saved_basis=net.verbs.basis.clone()
        saved_read=net.verbs.read.clone()
        fit_state(net,old['net'])
        assert not len(net.verbs.ids) and policy_basis(net)==expected_hash
        _,bad=fit_state(net,state['net'])
        assert not bad and torch.equal(net.verbs.ids,ids)
        torch.testing.assert_close(net.verbs.basis,saved_basis)
        torch.testing.assert_close(net.verbs.read,saved_read)
