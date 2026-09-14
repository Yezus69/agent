import numpy as np
import torch

from couch.assessor.psi_kappa import Assessor
from couch.assessor.versions import Version, phi_target
from couch.configs import load
from couch.learn import rewards
from couch.memory.ledger import Ledger
from couch.memory.replay import Replay, Table, fields
from couch.memory.topomap import Snapshot, TopoMap
from couch.perception.servo import phi as servo_phi
from couch.teacher.guards import FAMILY, OUTCOME, SOURCE, SUCCESS, TYPE

CFG = load("sm64")
HZ, P, S, L = CFG["runtime"]["tick_hz"], 12, 15, 67
N, BURNIN = 400, 4
T_PAID, T_CAPPED, T_ROOT, T_ROOT0, T_DEATH, T_CLEARED, T_RESET = 149, 249, 160, 120, 258, 255, 349


def unit(k):
    v = np.zeros(256, np.float32)
    v[k] = 1
    return v


def egs(seed):
    v = np.random.default_rng(seed).standard_normal(256).astype(np.float32)
    return v / np.linalg.norm(v)


def enc(seed):
    return np.random.default_rng(seed).standard_normal(945).astype(np.float16)


def chain_map():
    m = TopoMap(CFG["map"], HZ)
    m.calibrate(np.linspace(0.5, 1.0, 101), unit(0), 0)
    for k in (1, 2, 3):
        for _ in range(CFG["map"]["candidate_ticks"]):
            m.localize(unit(k), None, m.t + 1)
    return Snapshot(m.snapshot())


def fill(root):
    r, fs = Replay(root, P, S, L, N), fields(P, S, L)
    r.add_goal(1, enc(1), 0, 60.0, SOURCE.index("frontier"), FAMILY.index("place"), TYPE.index("explore"), 3, 3)
    r.add_goal(2, enc(2), 150, 60.0, SOURCE.index("teacher"), FAMILY.index("text"), TYPE.index("interact"), -1, -1)
    r.add_goal(3, enc(3), 250, 60.0, SOURCE.index("return"), FAMILY.index("place"), TYPE.index("navigate"), 0, -1)
    for i in range(N):
        d = {k: np.zeros(s, t) for k, (t, s) in fs.items()}
        d.update(t=i, node_id=i // 100, view_idx=0, pre_pca=int(i < 10), goal_instance_id=[1, 2, 3, 0][(i - 50) // 100])
        d["goal_instance_id"] = 1 if i < 150 else d["goal_instance_id"]
        d["planner_ids"][:4] = np.arange(4)
        d["tfeats"][0, :3] = [0.5, 0.5, 0.25]
        d["tgt_mask"][0], d["ledger_flags"][:] = int(140 <= i < 200), i / 400
        d["hud_val_mask"][0], d["hud_vals"][0] = 1, i // 100
        r.append(**d)
        if i % 16 == 0:
            r.append_hz(i, np.full(3072, i, np.float32), np.zeros(2048))
    return r


def ledger_of(root):
    lg = Ledger(Table.open(root, "ledger", "w"), HZ)
    lg.completion(T_PAID, 1, 7, (None, None, 3), SUCCESS.index("node_reached"), 0, 0, 1, 1, "reach", egs(11))
    lg.completion(T_CAPPED, 2, 8, ("stars", 1, None), SUCCESS.index("counter"), 0, 0, 0, 2, "star", egs(12))
    lg.root_event(T_ROOT0, 1, "stars", 0, 1, 1, 1)
    lg.root_event(T_ROOT, 1, "stars", 1, 2, 1, 1)
    lg.life_lost(T_CLEARED, 2, 1)
    lg.clear_life_lost(T_CLEARED)
    lg.life_lost(T_DEATH, 2, 1)
    lg.reset(T_RESET, 3)
    return lg


def attempt(instance, source, t_start, t_end, outcome, successor, **kw):
    row = dict(instance=instance, proposal_id=-1, schema_id=instance, source=source, family=0, type=1, success=3)
    row.update(elem=-1, elem_name=b"", k=0, node=-1, target_node=-1, hops_at_start=-1, target_source=0, stale=0)
    row.update(parent=-1, t_start=t_start, t_end=t_end, outcome=outcome, node_start=t_start // 100, ttl_s=60.0)
    row.update(node_end=max(t_end, 0) // 100, n_attempts=1, shelved_until=-1, e_g=egs(instance), successor=successor)
    row.update(encoder_inputs=enc(instance), ledger_flags_start=np.full(16, t_start / 400, np.float32))
    row.update(ledger_flags_end=np.full(16, t_end / 400, np.float32), cands=np.zeros((12, 945), np.float16))
    row.update(cand_mask=np.zeros(12, np.uint8), macro_ms=0, macro_run=0)
    row.update(kw)
    return row


def attempts_of(root):
    t = Table.open(root, "attempts", "w")
    cands = np.stack([enc(1), enc(2), enc(3), enc(4)] + [np.zeros(945, np.float16)] * 8)
    mask = np.array([1, 1, 1, 1] + [0] * 8, np.uint8)
    t.append(**attempt(1, SOURCE.index("frontier"), 75, T_PAID, OUTCOME.index("success"), 2))
    t.append(
        **attempt(2, SOURCE.index("teacher"), 150, T_CAPPED, OUTCOME.index("reset"), 3, cands=cands, cand_mask=mask)
    )
    t.append(**attempt(3, SOURCE.index("return"), 250, -1, -1, -1))
    t.append(**attempt(5, SOURCE.index("frontier"), 65, T_PAID, OUTCOME.index("success"), 2))
    return t


def contracts_of(root):
    t = Table.open(root, "contracts", "w")
    boxes, valid = np.zeros((6, 4), np.int16), np.zeros(6, np.uint8)
    boxes[0], valid[0] = [0, 0, 500, 500], 1
    t.append(proposal_id=0, schema_id=2, issued_t=150, sent_frame_t=146, tag_instance=1, boxes=boxes, tgt_valid=valid)
    return t


def window(replay, starts, W):
    idx = np.asarray(starts)[:, None] + np.arange(W)
    return {k: v[idx] for k, v in replay.m.items()}


def test_rewards_labels_from_tables(tmp_path):
    replay, snap, lg = fill(tmp_path / "replay"), chain_map(), ledger_of(tmp_path / "replay")
    at, ct = attempts_of(tmp_path / "replay"), contracts_of(tmp_path / "replay")
    win = window(replay, [140, 240, 336], BURNIN + 20)
    lab = rewards.labels(win, snap, CFG, BURNIN, lg, replay.goals, at.rows, ct.rows, None)
    tt = win["t"][:, BURNIN:]
    assert lab["completion"].sum() == 2 and lab["completion_paid"].sum() == 1
    assert lab["completion"][0, T_PAID - 144] and lab["completion_paid"][0, T_PAID - 144]
    assert lab["completion"][1, T_CAPPED - 244] and not lab["completion_paid"][1, T_CAPPED - 244]
    assert (
        lab["life_lost"].sum() == 1 and lab["life_lost"][1, T_DEATH - 244] and not lab["life_lost"][1, T_CLEARED - 244]
    )
    assert lab["reset"].sum() == 1 and lab["reset"][2, T_RESET - 340]
    assert lab["r_root"].sum() == 1 and lab["r_root"][0, T_ROOT - 144] == 1
    assert (lab["ledger_flags"] == win["ledger_flags"][:, BURNIN:]).all()
    seg, kind = rewards.segments(
        win["goal_instance_id"][1, BURNIN:], lab["completion"][1], lab["life_lost"][1], lab["reset"][1]
    )
    assert kind[T_CAPPED - 244] == 1 and seg[T_CAPPED - 244] != seg[T_CAPPED - 243]
    place1 = (tt < 150) & (win["node_id"][:, BURNIN:] == 1)
    assert place1.sum() == 6 and np.allclose(lab["phi"][place1], np.exp(-2 / CFG["potential"]["hop_scale"]))
    text = (tt >= 150) & (tt < 250)
    tracked = win["tgt_mask"][:, BURNIN:, 0] > 0
    assert (lab["phi"][text & tracked] == 0.75).all() and not lab["phi"][text & ~tracked].any()
    assert text.sum() == 20 and (text & tracked).sum() == 14
    assert not lab["phi"][tt >= 250].any()
    assert (lab["goal_is_place"] == ((tt < 150) | ((tt >= 250) & (tt < 350)))).all()
    assert (lab["desc_goal"][tt < 150] == snap.views[3, 0]).all() and (
        lab["desc_goal"][(tt >= 250) & (tt < 350)] == snap.views[0, 0]
    ).all()
    assert (
        not lab["desc_goal"][text | (tt >= 350)].any() and (lab["tnode_valid"] == (lab["desc_goal"] != 0).any(-1)).all()
    )
    assert (lab["tnode_target"] == lab["desc_goal"]).all()
    assert (lab["plan_valid"] == place1).all() and (lab["dijkstra_next"][place1] == 2).all()
    assert (lab["dijkstra_dist"][place1] == 2).all() and not lab["dijkstra_dist"][~place1].any()
    li, lm = lab["ledger_in"][0, -1], lab["ledger_mask"][0, -1]
    assert tt[0, -1] == 163 and list(lm) == [1, 1, 1, 0, 0, 0, 0, 0]
    assert li[0, 256 + 2] == 1 and li[1, 256] == 1 and np.allclose(li[1, :256], egs(11), atol=1e-3)
    assert li[2, 256 + 2] == 1 and np.isclose(li[2, 518], (163 - T_ROOT0) / (HZ * 1800), atol=1e-4)
    assert np.isclose(li[0, 518], 3 / (HZ * 1800), atol=1e-4) and li[1, 519] == 1
    tb = lg.tokens_batch(tt.ravel())
    assert (lab["ledger_in"].reshape(-1, 8, 520) == tb[0]).all() and (lab["ledger_mask"].reshape(-1, 8) == tb[1]).all()
    intent = (tt >= 120) & (tt < 150)
    assert intent.sum() == 6 and (lab["intent_valid"] == intent).all()
    assert (lab["e_g_next"][intent] == egs(2)).all() and not lab["e_g_next"][~intent].any()
    teach = (tt >= 150) & (tt < 250)
    assert (
        (lab["contract_valid"] == teach).all() and (lab["type"][teach] == 1).all() and (lab["succ"][teach] == 3).all()
    )
    assert (lab["elem"][teach] == 8).all() and not lab["k_valid"].any() and not lab["type"][~teach].any()
    assert (lab["mask"] == 0).all() and (lab["loc_valid"] == (win["node_id"][:, BURNIN:] < 4)).all()
    torch.manual_seed(0)
    v = Version(Assessor(d=32, blocks=1, heads=4), 0.5)
    lab2 = rewards.labels(win, snap, CFG, BURNIN, lg, replay.goals, at.rows, ct.rows, v)
    assert np.allclose(lab2["phi"][~text], lab["phi"][~text])
    assert (lab2["phi"][text & tracked] > 0.375).all() and (lab2["phi"][text & tracked] < 0.875).all()
    assert (lab2["phi"][text & ~tracked] > 0).all() and (lab2["phi"][text & ~tracked] < 0.5).all()
    for k in lab:
        assert lab2[k].shape == lab[k].shape and lab2[k].dtype == lab[k].dtype, k


def test_boundary_windows_keep_order_endpoints_and_zero_state(tmp_path):
    replay, ends = fill(tmp_path / "replay"), np.array([150, 75, 150])
    batch = rewards.window(replay, ends, BURNIN)
    assert batch["hz0"].shape == (3, 5120) and not batch["hz0"].any()
    for i, t in enumerate(ends):
        scalar = rewards.window(replay, int(t), BURNIN)
        assert scalar.keys() == batch.keys()
        for k, value in scalar.items():
            expected = np.zeros(5120, replay.hz.dtype) if k == "hz0" else replay.m[k][t - BURNIN + 1 : t + 1]
            assert value.dtype == batch[k].dtype == expected.dtype
            np.testing.assert_array_equal(value, expected)
            np.testing.assert_array_equal(batch[k][i], expected)


def test_attempt_batch_provider(tmp_path):
    replay, snap, lg = fill(tmp_path / "replay"), chain_map(), ledger_of(tmp_path / "replay")
    at, rng = attempts_of(tmp_path / "replay"), np.random.default_rng(0)
    cfg = dict(CFG, learn=dict(CFG["learn"], attempt_batch=dict(CFG["learn"]["attempt_batch"], B=3)))
    b = rewards.attempt_batch(at.rows, replay, lg, snap, cfg, rng, N)
    assert b["start"]["t"].shape == (3, 64) and (b["start"]["t"] == np.arange(75 - 63, 76)).all()
    assert (b["end"]["t"] == np.arange(T_PAID - 63, T_PAID + 1)).all() and b["start"]["F"].shape == (3, 64, P, 128)
    assert not b["start"]["hz0"].any() and not b["end"]["hz0"].any() and b["end"]["hz0"].shape == (3, 5120)
    assert (b["outcome"] == 0).all() and (b["c"] == 1).all() and np.allclose(b["tau"], (T_PAID - 75) / HZ)
    assert np.allclose(b["R_root"], np.exp(-(T_ROOT0 - 75) / (HZ * 1800)))
    assert (b["goal"] == enc(1)).all() and (b["cands"][:, 1] == enc(2)).all()
    assert (b["cand_mask"] == [[False, True, True, True] + [False] * 8] * 3).all()
    assert not b["ledger_mask_start"].any() and (b["ledger_mask_end"] == [[1, 0, 0, 0, 0, 0, 0, 0]] * 3).all()
    assert (b["ledger_in_end"][:, 0, 256 + 2] == 1).all()
    assert (b["desc_node_start"] == snap.views[0, 0]).all() and (b["desc_node_end"] == snap.views[1, 0]).all()
    assert (b["ledger_flags_start"] == 75 / 400).all() and (b["ledger_flags_end"] == T_PAID / 400).all()
    assert rewards.attempt_batch(at.rows[:0], replay, lg, snap, cfg, rng, N) is None
    assert rewards.attempt_batch(at.rows[2:3], replay, lg, snap, cfg, rng, N) is None


def test_hud_stream_provider(tmp_path):
    crops, labels = Table.open(tmp_path, "hud_crops", "w"), Table.open(tmp_path, "hud_labels", "w")
    rng = np.random.default_rng(0)
    img = {t: rng.integers(0, 255, (8, 64, 64, 3), dtype=np.uint8) for t in (10, 20, 30)}
    for t in (10, 20, 30):
        crops.append(t=t, crops=img[t], mask=[1, 1, 1, 0, 0, 0, 0, 0], is_bar=[0, 0, 1, 0, 0, 0, 0, 0], schema_t=0)

    def label(t, slot, v):
        vals, mask = np.zeros(8, np.float32), np.zeros(8, np.uint8)
        vals[slot], mask[slot] = v, 1
        labels.append(t=t, vals=vals, mask=mask, hud_changed=0, query_t=t + 5)

    label(10, 0, 4), label(10, 1, 0), label(10, 1, 1), label(10, 3, 0.5), label(20, 0, 3), label(25, 0, 2)
    els = [dict(name="lives", type="counter"), dict(name="stars", type="counter"), dict(name="health", type="bar")]
    b = rewards.hud_batch(crops.rows, labels.rows, els, 4, rng, 40, 15)
    assert b["crops"].shape == (4, 8, 3, 64, 64) and b["vals"].shape == b["val_mask"].shape == (4, 8)
    assert (b["is_bar"] == [[False, False, True] + [False] * 5] * 4).all()
    for c, v, m in zip(b["crops"], b["vals"], b["val_mask"], strict=True):
        t = 10 if m[1] else 20
        assert (c == img[t].transpose(0, 3, 1, 2)).all()
        assert list(m) == ([1, 1, 0, 0, 0, 0, 0, 0] if t == 10 else [1, 0, 0, 0, 0, 0, 0, 0])
        assert list(v[:2]) == ([4, 1] if t == 10 else [3, 0])
    b = rewards.hud_batch(crops.rows, labels.rows, els, 4, rng, 40, 25)
    assert (b["vals"][:2, 0] == 3).all()
    assert rewards.hud_batch(crops.rows[:0], labels.rows, els, 4, rng, 40, 25) is None
    assert rewards.hud_batch(None, labels.rows, els, 4, rng, 40, 25) is None


def test_unconfirmed_and_capped_learning_targets(tmp_path):
    r, snap = fill(tmp_path / "replay"), chain_map()
    led = Ledger(Table.open(tmp_path / "replay", "ledger", "w"), HZ)
    led.completion(T_PAID, 1, 7, (None, None, None), SUCCESS.index("place_transition"), -1, 1, 1, 1, "enter", egs(1))
    led.completion(T_CAPPED, 2, 8, (None, None, None), SUCCESS.index("teacher_verify"), 1, 0, 0, 2, "open", egs(2))
    w = window(r, [140, 240], BURNIN + 20)
    lab = rewards.labels(w, snap, CFG, BURNIN, led, r.goals)
    assert not lab["completion_paid"].any() and lab["completion"].sum() == 1
    assert not lab["completion"][0].any() and lab["completion"][1, 5]
    for i, expected in enumerate((0, 1)):
        _, kind = rewards.segments(
            w["goal_instance_id"][i, BURNIN:], *(lab[k][i] for k in ("completion", "life_lost", "reset"))
        )
        assert kind[5] == expected
    assert led.events("completion")[0]["paid"] == 0


def test_truncation_potential_uses_preceding_contract(tmp_path):
    r, snap = fill(tmp_path / "replay"), chain_map()
    w = window(r, [140], BURNIN + 20)
    lab = rewards.labels(w, snap, CFG, BURNIN, goals=r.goals)
    assert lab["phi"][0, 6] == 0.75
    assert np.isclose(lab["phi_next"][0, 5], np.exp(-2 / CFG["potential"]["hop_scale"]))
    r.goals["family"][3] = FAMILY.index("text")
    r.m["tgt_mask"][250:260, 0] = 1
    w = window(r, [240], BURNIN + 20)
    lab = rewards.labels(w, snap, CFG, BURNIN, goals=r.goals)
    assert lab["phi"][0, 6] == 0.75 and lab["phi_next"][0, 5] == 0
    version = Version(Assessor(d=32, blocks=1, heads=4), 0.5)
    lab = rewards.labels(w, snap, CFG, BURNIN, goals=r.goals, version=version)
    assert 0 < lab["phi_next"][0, 5] < 0.5


def test_area_weighted_potential_scalar_batch_and_servo_parity():
    area = np.array([0, 0.01, 0.25, 1.0], np.float32)
    cx, cy = np.array([0.5, 0.0, 0.8, 1.0]), np.array([0.5, 0.2, 0.7, 1.0])
    expected = np.sqrt(area) * (1 - np.hypot(cx - 0.5, cy - 0.5) / 1.42)
    for weighted in (False, True):
        vector = phi_target(np.ones(4), cx, cy, area, weighted)
        tensor = phi_target(torch.ones(4), torch.tensor(cx), torch.tensor(cy), torch.tensor(area), weighted)
        assert np.allclose(vector, tensor.numpy())
        assert np.allclose(vector, servo_phi(area, cx, cy, weighted))
        for i in range(4):
            assert np.isclose(vector[i], phi_target(True, float(cx[i]), float(cy[i]), float(area[i]), weighted))
        assert not phi_target(np.zeros(4), cx, cy, area, weighted).any()
    assert np.allclose(phi_target(np.ones(4), cx, cy, area, True), expected) and expected[0] == 0
    for terminal in (False, True):
        endpoint = expected[-1] * (not terminal)
        potential = np.r_[expected[:-1], endpoint]
        gamma = CFG["rewards"]["gamma_L"]
        shaping = rewards.shaping(potential, gamma, np.array([0, 0, terminal]))
        assert np.isclose((gamma ** np.arange(3) * shaping).sum(), gamma**3 * endpoint - potential[0])


def test_area_weighted_potential_at_text_truncation(tmp_path, monkeypatch):
    replay, snap = fill(tmp_path / "replay"), chain_map()
    cfg = dict(CFG, potential=dict(CFG["potential"], area_weighted=True))
    replay.m["tgt_mask"][150:250, 0] = 1
    replay.m["tfeats"][150:250, 0, 2] = 0.09
    endpoint, mask = np.zeros((6, 8), np.float32), np.zeros(6, np.uint8)
    endpoint[0, :3], mask[0] = [0.5, 0.5, 0.36], 1
    monkeypatch.setattr(rewards, "endpoint_targets", lambda *args: (endpoint, mask))
    win = window(replay, [170, 240], BURNIN + 20)
    labels = rewards.labels(win, snap, cfg, BURNIN, goals=replay.goals)
    assert np.allclose(labels["phi"][0], 0.3)
    assert np.allclose(labels["phi"][1, :6], 0.3)
    assert np.isclose(labels["phi_next"][1, 5], 0.6)
    endpoint[0, 2] = 0
    labels = rewards.labels(win, snap, cfg, BURNIN, goals=replay.goals)
    assert labels["phi_next"][1, 5] == 0


def test_bootstrap_planner_uses_old_goal_and_causal_edges(tmp_path):
    from couch.student.goal_encoder import FLAG, pack_flags

    r, snap = fill(tmp_path / "replay"), chain_map()
    r.m["planner_ids"][:] = -1
    r.m["planner_ids"][:, :4] = np.arange(4)
    for i in range(3):
        r.m["planner_adj"][:, i, i + 1] = 1
    r.m["planner_adj"][300:, 1, 3] = 1
    r.m["flags"][:150] = pack_flags(TYPE.index("explore"), np.zeros(8), 1, 1, 0, 0.2, 1, 0, 0, 0, 0, 0)
    r.m["flags"][150:] = pack_flags(TYPE.index("interact"), np.zeros(8), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    r.m["lag"][150], r.m["nocontrol"][150], r.m["desc"][150] = 1, 1, unit(1)
    w = window(r, [140], BURNIN + 20)
    before = w["flags"].copy()
    lab = rewards.labels(w, snap, CFG, BURNIN, goals=r.goals)
    rows = dict(
        keep=np.array([[4, 5, 6]]), nxt=np.array([[5, 6, 7]]), valid=np.ones((1, 3), bool), cont=np.ones((1, 3))
    )
    cfg = dict(CFG, learn=dict(CFG["learn"], burnin=BURNIN))
    boot = rewards.bootstrap_inputs(w, lab, rows, r, snap, cfg)
    assert boot["goal_is_place"].tolist() == [[True, True, False]]
    assert np.array_equal(boot["desc_goal"][0, 1], unit(3))
    assert np.array_equal(boot["desc_cur"][0, 1], unit(1))
    k = int(np.flatnonzero(boot["node_desc"][0, 1, :, 1])[0])
    assert np.isclose(boot["node_feats"][0, 1, k, 2], 0.2, atol=1e-3)
    target = int(np.flatnonzero(boot["node_desc"][0, 1, :, 3])[0])
    assert not boot["adj"][0, 1, k, target]
    assert boot["flags"][0, 1, TYPE.index("explore")] == 1
    assert boot["flags"][0, 1, FLAG["lag"]] == boot["flags"][0, 1, FLAG["nocontrol"]] == 1
    assert boot["flags"][0, 1, FLAG["age_over_ttl"]] > before[0, 9, FLAG["age_over_ttl"]]
    assert np.array_equal(w["flags"], before)
    repeated = rewards.bootstrap_inputs(w, lab, rows, r, snap, cfg)
    assert all(np.array_equal(v, repeated[k]) for k, v in boot.items())
    for instance in (0, 4):
        w["goal_instance_id"][0, :10] = instance
        w["flags"][0, :10] = 0
        lab = rewards.labels(w, snap, CFG, BURNIN, goals=r.goals)
        boot = rewards.bootstrap_inputs(w, lab, rows, r, snap, cfg)
        assert not boot["goal_is_place"][0, 1] and not boot["desc_goal"][0, 1].any()
        assert boot["flags"][0, 1].sum() == 2
        assert boot["flags"][0, 1, FLAG["lag"]] == boot["flags"][0, 1, FLAG["nocontrol"]] == 1
        assert (boot["node_feats"][0, 1, boot["nmask"][0, 1].astype(bool), 2] == -1).all()
    lab = rewards.labels(w, None, CFG, BURNIN, goals=r.goals)
    boot = rewards.bootstrap_inputs(w, lab, rows, r, None, cfg)
    for key in ("node_desc", "node_feats", "adj", "nmask", "desc_goal", "goal_is_place"):
        assert not boot[key].any()
    assert np.array_equal(boot["desc_cur"][0, 1], unit(1)) and boot["flags"][0, 1].sum() == 2


def test_bootstrap_planner_retains_unseen_edges_and_clears_later_observations(tmp_path):
    r, snap = fill(tmp_path / "replay"), chain_map()
    w = window(r, [140, 140], BURNIN + 20)
    lab = rewards.labels(w, snap, CFG, BURNIN, goals=r.goals)
    w["t"] += np.array([873, 1898])[:, None]
    w["node_id"][:] = 0
    rows = dict(keep=np.full((2, 1), 5), nxt=np.full((2, 1), 6), valid=np.ones((2, 1), bool), cont=np.ones((2, 1)))
    cfg = dict(CFG, learn=dict(CFG["learn"], burnin=BURNIN))
    r.n = 2050
    for key in ("t", "planner_ids", "planner_adj", "planner_feats", "node_id", "visits"):
        r.m[key] = np.repeat(np.asarray(r.m[key][:1]), r.n, axis=0)
    r.m["t"][:] = np.arange(r.n)
    r.m["planner_ids"][:] = -1
    r.m["planner_ids"][:, :4] = np.arange(4)
    r.m["planner_ids"][:, 4] = snap.next_id
    r.m["planner_feats"][:, 0, 3] = np.arange(r.n) % 2
    for i in range(3):
        r.m["planner_adj"][:, i, i + 1] = 1
    r.m["planner_ids"][1024:, 2:4] = -1
    r.m["planner_adj"][2048:, 0, 1] = 0
    r.m["planner_feats"][2049, 0, 4] = 1
    boot = rewards.bootstrap_inputs(w, lab, rows, r, snap, cfg)
    for b in range(2):
        ids = boot["node_desc"][b, 0].argmax(-1)
        pos = {int(ids[j]): j for j in np.flatnonzero(boot["nmask"][b, 0])}
        assert set(pos) == {0, 1, 2, 3}
        assert boot["adj"][b, 0, pos[0], pos[1]] == (b == 0)
        assert boot["adj"][b, 0, pos[1], pos[2]] and boot["adj"][b, 0, pos[2], pos[3]]
        np.testing.assert_array_equal(boot["node_feats"][b, 0, pos[0], 3:5], [1 - b, 0])
    r.n = 2049
    del r._planner_events
    repeated = rewards.bootstrap_inputs(w, lab, rows, r, snap, cfg)
    for key in boot:
        np.testing.assert_array_equal(boot[key], repeated[key])
