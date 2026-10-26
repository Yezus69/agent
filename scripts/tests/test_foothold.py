import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "foothold.py"
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SHIFT = ("    ex = P[:, 2:2 + H]\n", "    ex = P[:, 2 + H:2 + 2 * H]\n")
PEEK = ("tok3 = torch.from_numpy(U[ix[a:a + B, 0:3]]).to(dev)", "tok3 = torch.from_numpy(U[ix[a:a + B, 1:4]]).to(dev)")
MASK = ("def features(dyn, h0, futs):\n", "def features(dyn, h0, futs):\n    futs = futs.clone()\n    futs[..., 1] = 0\n")
N, SEED, STEP = 8, 4242, 6.0


def module(*swaps):
    text = SRC.read_text()
    for a, b in swaps:
        assert text.count(a) == 1, f"mutation anchor not found once: {a!r}"
        text = text.replace(a, b)
    m = types.ModuleType("foothold_under_test")
    exec(compile(text, str(SRC), "exec"), m.__dict__)
    return m


class Carry:
    def carry(self, px, a, b, prev):
        return px - torch.stack([b[:, 0, 0, 0].float(), torch.zeros(len(b), device=b.device)], -1)[:, None], torch.ones(px.shape[:-1], device=px.device)


def world(root, m, R, future=0):
    S = root / "run" / "store"
    S.mkdir(parents=True)
    json.dump({"n": N, "factors": m.FACT, "stride": 1}, open(S / "meta.json", "w"))
    s = m.stream(N, R, SEED)[0]
    idle = (np.arange(R) % 80) < 40
    pad = np.zeros((R, N, 9), np.int64)
    pad[:, :, 0] = 12
    pad[1:][idle[:-1]] = s[:-1][idle[:-1]]
    tok = np.broadcast_to(np.random.default_rng(0).integers(-60, 60, (15, 20, 64)).astype(np.int8), (R, N, 15, 20, 64)).copy()
    if future:
        tok[101:, :, 5:] = np.random.default_rng(future).integers(-60, 60, tok[101:, :, 5:].shape).astype(np.int8)
    tok[1:, :, 0, 0, 0] = (STEP * (pad[:-1, :, 1] > 0)).astype(np.int8)
    foot = np.zeros((R, N, 5), np.float16)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3] = 160, 150, 1, 1
    for c, x in (("tok", tok), ("pad", pad.astype(np.int8)), ("foot", foot), ("meter", np.zeros((R, N), np.uint8)), ("flag", np.zeros((R, N), np.uint8))):
        x.tofile(S / f"{c}.bin")
    tr = np.zeros((R, N), m.TRACE)
    tr["tick"], tr["body"], tr["src"], tr["pad"] = np.arange(R)[:, None], np.arange(N), np.where(idle, 3, 1)[:, None], pad
    tr.tofile(root / "run" / "trace.bin")
    return pad, idle


def data(m, root, R=300, future=0, edit=None):
    m.LAB = root
    pad, idle = world(root, m, R, future)
    if edit:
        edit(root / "run" / "store", R)
    torch.manual_seed(0)
    dyn = m.Dyn(m.FACT).to(DEV).eval()
    d, c = m.extract("run", SEED, list(range(N)), dyn, Carry(), DEV, (m.Chunks(1, m.FACT, 1), m.Chunks(1, m.FACT, 2)))
    return m.merge([d]), c, dyn, pad, idle


def labels_explained(D, pad):
    t, i = D["t"][D["w"]], D["body"][D["w"]]
    own = np.array([STEP * pad[a:a + k, b, 1].sum() for a, b, k in zip(t, i, D["k"])])
    short = D["k"] <= 20
    chunk = np.array([STEP * D["ex"][w, :k, 1].sum() for w, k in zip(D["w"][short], D["k"][short])])
    return np.abs(D["y"][:, 0] - own).max() < 1e-3 and np.abs(D["y"][:, 1]).max() < 1e-3 and np.abs(D["y"][short, 0] - chunk).max() < 1e-3


def learned(m, D, dyn, modes=("learn", "twin")):
    m.BATCH = 128
    test = np.flatnonzero((D["part"][D["w"]] == 2) & (D["k"] >= 10) & (D["k"] <= 20) & (D["nxt"][D["w"]] >= 0))
    out = {}
    for mode in modes:
        net = m.fit(D, dyn, mode, 0, 1500, 250, DEV)[0]
        out[mode] = float(m.within(m.logits(net, dyn, D, "shift" if mode == "shift" else "learn", test, DEV)).mean())
    print(out)
    return out


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    m = module()
    return (m,) + data(m, tmp_path_factory.mktemp("clean"), R=6000)


def test_windows_are_whole_random_chunks_with_draws_the_state_cannot_tell_apart(clean):
    m, D, c, dyn, pad, idle = clean
    start = m.stream(N, len(idle), SEED)[1]
    rnd = np.r_[False, idle[:-1]]
    rows = {}
    for i in range(N):
        for t in range(m.GAP, len(idle) - m.K):
            if not rnd[t:t + 20].all():
                continue
            if not rnd[t - m.GAP:t].any():
                rows[(t, i)] = (0, (t - 1) % 400, 400)
            else:
                q = t - 1 + int(np.argmax(start[t - 1:, i]))
                if q - (t - 1) < 20:
                    rows[(t, i)] = (q - (t - 1), 0, 400 - q % 400)
    got = {(int(t), int(i)): (int(p), int(a), int(e)) for t, i, p, a, e in zip(D["t"], D["body"], D["pre"], D["a"], D["e"])}
    assert c["stream_match"] == 1.0 and got == rows and c["whole_random_windows"] > len(rows) > 0 and (D["pre"] > 0).any() and (D["pre"] == 0).any()
    assert (D["ex"] == np.stack([pad[t:t + 20, i] for t, i in zip(D["t"], D["body"])])).all()
    shared = np.arange(20)[None, :] < D["pre"][:, None]
    assert (D["dr"][:, :, :, :][np.broadcast_to(shared[:, None, :, None], D["dr"].shape)] == np.broadcast_to(D["ex"][:, None], D["dr"].shape)[np.broadcast_to(shared[:, None, :, None], D["dr"].shape)]).all()
    assert ((D["dr"][:, :, :, :] != D["ex"][:, None]).any(-1) & ~shared[:, None]).any()


def test_each_label_is_the_displacement_its_own_stored_chunk_caused(clean):
    m, D, c, dyn, pad, idle = clean
    assert c["pairs"] > 10000 and c["dropped_not_visible"] < 0.05 and labels_explained(D, pad)


def test_labels_shifted_by_one_decision_are_caught(tmp_path):
    m = module(SHIFT)
    D, c, dyn, pad, idle = data(m, tmp_path)
    assert not labels_explained(D, pad)


def phi_inputs_ignore_the_future(m, root):
    a = data(m, root / "a")[0]
    b = data(m, root / "b", future=1)[0]
    keep = a["t"] <= 100
    assert keep.any() and (a["t"] == b["t"]).all()
    pk = keep[a["w"]]
    return bool(np.allclose(a["h0"][keep], b["h0"][keep], atol=1e-5) and np.allclose(a["pred"][keep], b["pred"][keep], atol=1e-4) and (a["patch"][pk] == b["patch"][pk]).all())


def test_critic_inputs_do_not_see_frames_after_the_chunk_starts(tmp_path):
    assert phi_inputs_ignore_the_future(module(), tmp_path)


def test_a_future_frame_leaking_into_phi_is_caught(tmp_path):
    assert not phi_inputs_ignore_the_future(module(PEEK), tmp_path)


def test_the_critic_learns_the_decisive_button_and_the_controls_do_not(clean):
    m, D, c, dyn, pad, idle = clean
    auc = learned(m, D, dyn, ("learn", "twin", "shift"))
    assert auc["learn"] >= 0.6 and auc["learn"] - max(auc["twin"], auc["shift"]) >= 0.1 and abs(auc["twin"] - 0.5) <= 0.08 and abs(auc["shift"] - 0.5) <= 0.08


def test_a_mask_on_the_decisive_button_is_caught(clean):
    m = module(MASK)
    _, D, c, dyn, pad, idle = clean
    assert learned(m, D, dyn, ("learn",))["learn"] < 0.56


def test_draws_match_the_executed_stream_given_what_the_state_can_reveal():
    m = module()
    s, start = m.stream(1, 400 * 2000, 7)
    assert not ((s[1:, :, 0] != s[:-1, :, 0]) & ~start[1:]).any() and 0.08 < start.mean() < 0.14 and start[::400].all()
    s, start = s[:, 0], start[:, 0]
    rng = np.random.default_rng(0)
    p = rng.integers(0, 400 * 1998, 20000)
    ex = np.stack([s[x:x + 20] for x in p])
    dr = m.draws(m.Chunks(1, m.FACT, 3), ex, np.zeros(len(p), int), p % 400, np.full(len(p), 400), 4, DEV).cpu().numpy()
    for j in range(1, 8):
        assert abs(ex[..., j].mean() - dr[..., j].mean()) < 0.006
    assert abs((np.diff(ex[..., 0], axis=1) != 0).mean() - (np.diff(dr[..., 0], axis=2) != 0).mean()) < 0.006
    q = np.array([x + int(np.argmax(start[x:])) for x in p])
    pre = np.minimum(q - p, 20)
    dr = m.draws(m.Chunks(1, m.FACT, 4), ex, pre, np.zeros(len(p), int), 400 - q % 400, 4, DEV).cpu().numpy()
    tail = np.arange(20)[None] >= pre[:, None]
    for j in range(1, 8):
        assert abs(ex[..., j][tail].mean() - dr[..., j].transpose(1, 0, 2)[:, tail].mean()) < 0.006
    late = (q % 400 > 385) & (pre < 20)
    assert late.sum() > 100 and abs((np.diff(ex[late][..., 0], axis=1) != 0).mean() - (np.diff(dr[late][..., 0], axis=2) != 0).mean()) < 0.02


def test_within_state_auc_and_cluster_ci():
    m = module()
    assert np.allclose(m.within(torch.tensor([[3.0, 1.0, 2.0, 5.0], [1.0, 1.0, 1.0, 1.0]])), [2 / 3, 0.5])
    lo, hi = m.ci(np.r_[np.ones(50), np.zeros(50)], np.r_[np.zeros(50), np.ones(50)])
    assert lo <= 0.5 <= hi


def sitting(S, R):
    foot = np.fromfile(S / "foot.bin", np.float16).reshape(R, N, 5)
    foot[np.random.default_rng(4).random((R, N)) < 0.3, 3] = 0
    foot.tofile(S / "foot.bin")


def fades(S, R):
    rng = np.random.default_rng(3)
    meter, flag = np.zeros((R, N), np.uint8), np.zeros((R, N), np.uint8)
    meter[rng.random((R, N)) < 0.01] = 255
    flag[rng.random((R, N)) < 0.01] = 4
    meter.tofile(S / "meter.bin")
    flag.tofile(S / "flag.bin")


def oracle(scale):
    return lambda net, dyn, D, mode, pairs, dev, B=64: scale * torch.nn.functional.one_hot(torch.zeros(len(pairs), dtype=torch.long, device=DEV), 64).float()


def test_split_and_gates_follow_the_card(tmp_path):
    m = module()
    D, c, dyn, pad, idle = data(m, tmp_path, 2000, edit=sitting)
    pw = D["part"][D["w"]]
    calls, dc = [], m.dcost
    m.dcost = lambda D_, pairs, dev, B=4096: calls.append(np.asarray(pairs)) or dc(D_, pairs, dev, B)
    nets = {}
    for mode, seed in m.ARMS:
        nets[(mode, seed)], info, _ = m.fit(D, dyn, mode, seed, 50, 50, DEV)
        assert info["train_pairs"] == int(m.usable(D, mode, pw == 0).sum()) and info["val_pairs"] == int(m.usable(D, mode, pw == 1).sum())
    G, test, L0 = m.gates(D, nets, dyn, DEV)
    assert (pw[calls[0]] == 1).all() and (pw[calls[1]] == 2).all() and (pw[test] == 2).all()
    a, cc = G["a"], G["c"]
    assert a["pass"] == (a["learn"]["mean"] >= 0.65 and a["learn_minus_twin"]["mean"] >= 0.10)
    assert cc["pass"] == (cc["critic"]["mean"] is not None and cc["critic"]["mean"] >= 0.3)
    m.combine = lambda cost, f, iters=400: torch.tensor([1.0, 0.0], device=cost.device)
    G0 = m.gates(D, nets, dyn, DEV)[0]
    assert G0["b"]["not_standing_pairs"] > 0 and abs(G0["b"]["combined_minus_dyn"]["mean"]) < 1e-6 and not G0["b"]["pass"]
    G1 = m.gates(D, {**nets, ("twin", 0): nets[("learn", 0)], ("shift", 0): nets[("learn", 0)]}, dyn, DEV)[0]
    assert abs(G1["a"]["learn_minus_twin"]["mean"]) < 1e-6 and not G1["a"]["pass"] and not G1["d"]["pass"]


def test_gate_b_needs_the_margin_and_a_positive_weight_on_both_terms(tmp_path):
    m = module()
    D, c, dyn, pad, idle = data(m, tmp_path, 2000, edit=sitting)
    for scale, coef, ok in ((0.0, [1.0, 0.5], False), (1.0, [0.01, 1.0], True), (-1.0, [0.01, -1.0], False), (1.0, [-0.01, 1.0], False)):
        m.logits, m.combine = oracle(scale), lambda cost, f, iters=400, k=coef: torch.tensor(k, device=cost.device)
        b = m.gates(D, {arm: None for arm in m.ARMS}, dyn, DEV)[0]["b"]
        assert b["not_standing_pairs"] > 0 and b["pass"] == ok and (b["combined_minus_dyn"]["mean"] >= 0.05) == (scale != 0), (scale, coef, b["combined_minus_dyn"])


def test_no_positive_crosses_a_fade_or_an_own_sensed_death(tmp_path):
    m = module()
    D, c, dyn, pad, idle = data(m, tmp_path, 2000, edit=fades)
    S = tmp_path / "run" / "store"
    cut = (np.fromfile(S / "meter.bin", np.uint8).reshape(2000, N) == 255) | (np.fromfile(S / "flag.bin", np.uint8).reshape(2000, N) > 0)
    t, i, k = D["t"][D["w"]], D["body"][D["w"]], D["k"]
    assert len(k) > 100 and not any(cut[a + 1:a + b + 1, e].any() for a, e, b in zip(t, i, k))


def test_a_critic_as_good_in_every_arm_cannot_pass(tmp_path):
    m = module()
    D, c, dyn, pad, idle = data(m, tmp_path, R=2000)
    m.logits = oracle(1.0)
    G = m.gates(D, {arm: None for arm in m.ARMS}, dyn, DEV)[0]
    assert G["a"]["learn"]["mean"] == 1.0 and G["a"]["learn_minus_twin"]["mean"] == 0.0 and not G["a"]["pass"] and not G["d"]["pass"]
