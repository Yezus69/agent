import numpy as np
import pytest
import torch

from couch.assessor.psi_kappa import Assessor, psi_loss
from couch.configs import load
from couch.learn.streams import idm_pairs, labeled
from couch.memory.ledger import KIND
from couch.memory.replay import Replay, Table, fields
from couch.memory.skills import anchor_steps, sample, segments
from couch.student.heads import IDM


@pytest.fixture
def recording(tmp_path):
    cfg, n, rng = load("sm64"), 800, np.random.default_rng(1)
    cfg["adapter"]["framebuffer"] = [64, 48]
    r = Replay(tmp_path / "replay", 12, 2, 28, 1024)
    for i in range(1, 7):
        g = np.zeros(945, np.float16)
        g[256], g[259], g[269] = 1, 1, 1
        r.add_goal(i, g, 100 + i * 80, 60, 0, 0, 0, -1, 0)
    for t in range(n):
        d = {k: np.zeros(s, dt) for k, (dt, s) in fields(12, 2, 28).items()}
        d.update(t=t, pre_pca=t < 80, goal_instance_id=min(6, max(1, (t - 100) // 80)), node_id=-1)
        d["F"] = np.full((12, 128), t / 100, np.float16)
        d["a"], d["a_exposure"] = [12, 0], [t % 25, t % 3]
        r.append(**d)
    tables = {
        name: Table.open(r.root, name, "w")
        for name in ("clip_labels", "pair_labels", "verify_labels", "ledger", "attempts")
    }

    def rows(k):
        return tables[k].rows

    return r, tables, rows, cfg, rng


def test_idm_stream_uses_exposure_and_frozen_features(recording):
    r, _, _, cfg, rng = recording
    p = idm_pairs(r, 256, rng)
    h = idm_pairs(r, 4096, rng, holdout=True)
    assert not set(p["t"]) & set(h["t"])
    assert len(h["t"]) == len(np.unique(h["t"]))
    assert np.array_equal(p["a"], r.m["a_exposure"][p["t"]])
    assert not np.array_equal(p["a"], r.m["a"][p["t"]])
    model = IDM([("stick_l", "grid", 25), ("btn", "tap_hold", 1)], 3, 4, 16)
    f0 = torch.tensor(p["f0"].astype(np.float32), requires_grad=True)
    f1 = torch.tensor(p["f1"].astype(np.float32), requires_grad=True)
    loss = sum(
        torch.nn.functional.cross_entropy(x, torch.tensor(p["a"][:, i]).long()) for i, x in enumerate(model(f0, f1))
    )
    loss.backward()
    assert f0.grad is None and f1.grad is None
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    changed = f1.detach().clone()
    changed[:, 0] += 1
    assert not torch.equal(model(f0, f1)[0], model(f0, changed)[0])


def test_labeled_runtime_pairs_equal_same_and_hard_negatives(recording):
    r, t, rows, cfg, rng = recording
    for lo, hi, inst, within, end, weight, kind, query in [
        (200, 250, 1, 0, 1, 1, 0, 291),
        (300, 380, 2, 1, 3, 1, 0, 291),
        (400, 460, 3, -2, 2, 0.5, 1, 471),
    ]:
        t["clip_labels"].append(
            t_start=lo, t_end=hi, instance=inst, within=within, end_state=end, weight=weight, kind=kind, query_t=query
        )
    t["pair_labels"].append(clip_a=0, clip_b=1, preferred=2, consistent=np.ones(5, np.uint8), order=0, query_t=291)
    t["pair_labels"].append(clip_a=1, clip_b=0, preferred=2, consistent=np.ones(5, np.uint8), order=1, query_t=291)
    t["verify_labels"].append(instance=1, before_t=200, after_t=280, answer=1, query_t=300)
    t["ledger"].append(kind=KIND["completion"], instance=2, t=380, success=0, soft=0)
    t["ledger"].append(kind=KIND["completion"], instance=3, t=460, success=2, soft=1)
    t["attempts"].append(instance=4, t_start=420, t_end=520, outcome=1)
    r.m["psi"][520] = 0.8
    seen, sources = set(), set()
    for _ in range(12):
        c, k = labeled(r, rows, None, cfg, rng)
        seen.update(c["ids"].tolist())
        sources.update(k["source"].tolist())
        assert set(c["preferred"]) <= {2}
        assert np.all(c["pair_valid"])
        assert set(k["answer"]) <= {0, 1}
        for j in np.flatnonzero(c["ids"] == 2):
            assert c["valid"][j].sum() == 68 and c["end_w"][j] == 0.5 and c["within"][j] == -2
    assert seen == {0, 1, 2}
    assert sources == {0, 1, 2, 3, 4, 5}


def test_skill_sources_exclude_soft_and_teacher_verify(recording):
    r, t, _, cfg, rng = recording
    for inst, success, soft in [(1, 2, 0), (2, 5, 0), (3, 2, 1), (4, 0, 0)]:
        t["ledger"].append(kind=KIND["completion"], instance=inst, schema_id=inst, t=700, success=success, soft=soft)
    seg = segments(t["ledger"].rows, r, cfg)
    assert {x[3] for x in seg} == {1, 4}
    batch = sample(r, seg, cfg, rng)
    assert batch is not None
    for start in batch["start"]:
        assert any(lo <= start and start + 64 - 1 <= hi for _, lo, hi, _ in seg)
    anchors = anchor_steps(seg, cfg)
    train = [x for x in anchors if x[1] % 9]
    held = [x for x in anchors if x[1] % 9 == 0]
    assert len(train) == 128 and len(held) == 16
    assert max(sum(s == x[0] for x in train) for s in (1, 4)) == 64
    assert not set(x[1] for x in train) & set(x[1] for x in held)
    assert not batch["cons_valid"][batch["t"][:, 32:] % 9 == 0].any()


def test_preference_direction_and_same_labels():
    torch.manual_seed(3)
    a = Assessor(d=16, blocks=1, heads=4)
    f = torch.randn(2, 16, 340)
    g = torch.randn(2, 945)
    c = dict(
        f=f,
        valid=torch.ones(2, 16),
        goal_inputs=g,
        end_state=torch.zeros(2),
        end_w=torch.zeros(2),
        within=torch.full((2,), -2),
        phi_target=torch.zeros(2, 16),
        bootstrap_mask=torch.zeros(2, 16),
        pair_idx=torch.tensor([[0, 1]]),
        preferred=torch.tensor([0]),
    )
    weights = dict(end=0.0, pair=1.0, within=0.0, bootstrap=0.0)

    def gap():
        return (a.psi(f[:, -8:], g)[0] - a.psi(f[:, -8:], g)[1]).item()

    before = gap()
    opt = torch.optim.SGD(a.parameters(), 0.1)
    for _ in range(8):
        opt.zero_grad()
        psi_loss(a, c, weights)[0].backward()
        opt.step()
    assert gap() > before
    c["preferred"][:] = 1
    before = gap()
    for _ in range(8):
        opt.zero_grad()
        psi_loss(a, c, weights)[0].backward()
        opt.step()
    assert gap() < before
    c["preferred"][:] = 2
    before = abs(gap())
    for _ in range(12):
        opt.zero_grad()
        psi_loss(a, c, weights)[0].backward()
        opt.step()
    assert abs(gap()) < before


def test_runtime_providers_and_first_aligned_window(recording):
    from couch.runtime.learner import providers, ready

    r, t, _, cfg, rng = recording
    t["clip_labels"].append(t_start=200, t_end=260, instance=1, within=-2, end_state=2, weight=0.5, kind=1, query_t=271)
    t["verify_labels"].append(instance=1, before_t=180, after_t=260, answer=1, query_t=272)
    t["ledger"].append(kind=KIND["completion"], instance=1, schema_id=1, t=600, success=2, soft=0)
    p = providers(r.root.parent, cfg, r, rng)
    clips, pairs = p["labeled"]()
    assert clips is not None and pairs is not None
    assert p["skill"]() is not None and p["anchors"]()
    cfg["learn"]["holdout_recent_min"] = 0.1
    n = r.n
    r.n = 268
    assert not ready(r, cfg)
    r.n = 269
    assert ready(r, cfg)
    r.n = n


def test_motor_reviews_use_episode_holdout_and_train_physical_preferences(recording):
    replay, tables, rows, cfg, rng = recording
    for i in range(5):
        tables["clip_labels"].append(
            t_start=200 + 10 * i,
            t_end=206 + 10 * i,
            instance=1,
            within=1 if i % 2 else 0,
            end_state=-1,
            damage=0,
            weight=1,
            kind=2,
            query_t=300,
        )
    train, _ = labeled(replay, rows, None, cfg, rng)
    held, _ = labeled(replay, rows, None, cfg, rng, holdout=True)
    assert set(train["ids"]) <= {0, 1, 2, 3}
    assert set(held["ids"]) == {4}
    assert (train["kind"] == 2).all() and (held["kind"] == 2).all()
    assert (train["end_w"] == 0).all() and set(train["within"]) <= {0, 1}
