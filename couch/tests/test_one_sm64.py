import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.adapter import sm64_process as m
from couch.agent.one import EFF, PARTS, Tape, kl_probs, load_net, probs, read_window, stack_windows, unroll

REPO = Path(__file__).resolve().parents[2]
HEAD = Path(os.environ.get("ONE_CKPT", REPO / "runs/core/one/head.pt"))
OLD_TAPE = REPO / "runs/lab/One-depth/20261120/cap2/pool/A2-1ed4ffd2"
pytestmark = pytest.mark.skipif(not (m.STRICT_EXE.exists() and HEAD.exists() and os.environ.get("COUCH_LIVE")),
                                reason="boots the game on the GPUs and plays the head checkpoint for about eight minutes: set COUCH_LIVE=1")
P, T = 448, 192


def one(log, *argv):
    return subprocess.Popen([sys.executable, str(REPO / "scripts/one.py"), *map(str, argv)], cwd=REPO, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def lines(path, key):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.startswith("{") and key in x]


@torch.no_grad()
def replayed(net, tp, start, bodies):
    dev = next(net.parameters()).device
    bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(tp, b, start, T, P) for b in bodies]).items()}
    with torch.autocast("cuda", torch.bfloat16):
        h = unroll(net, bt).float()
    ef = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    return net.act(h[:, P:P + T], ef, bt["since"][:, P:P + T]), bt["mu"][:, P:P + T].float(), bt["lit"][:, P:P + T] & bt["ok"][:, P:P + T]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("one-sm64")
    learner = one(root / "learn.log", "--learn", 1, "--run", root / "learn", "--ckpt", HEAD, "--pool", root / "pool", "--device", "cuda:0", "--minutes", 6, "--log-every", 20, "--pub-every", 15)
    while not (root / "pool" / "policy.pt").exists():
        assert learner.poll() is None, (root / "learn.log").read_text()[-2000:]
        time.sleep(1)
    actor = one(root / "A0.log", "--run", root / "A0", "--ckpt", HEAD, "--pool", root / "pool", "--envs", 16, "--shards", 8, "--gpus", 2, "--device", "cuda:1", "--minutes", 3.5, "--seed", 5,
                "--tape-cap", 3000, "--pub-every", 15, "--log-every", 30)
    assert actor.wait(timeout=900) == 0, (root / "A0.log").read_text()[-2000:]
    (root / "learn" / "STOP").touch()
    assert learner.wait(timeout=300) == 0, (root / "learn.log").read_text()[-2000:]
    return root


def test_the_game_is_played_taped_and_archived_for_the_judge(run):
    meta = json.loads((run / "A0" / "meta.json").read_text())
    tp = Tape(meta["tape"])
    rows = np.arange(tp.oldest, tp.t) % tp.c
    assert meta["ticks"] == tp.t > 3000 and tp.native and tp.meta["closed"] and tp.meta["game"] == "sm64" and not meta["frozen"]
    assert tp.tok.shape[1:] == (16, 15, 20, 64) and np.asarray(tp.lit)[rows].mean() > 0.9 and np.asarray(tp.ok)[rows].mean() > 0.95
    assert np.asarray(tp.tok[rows[-50:]]).std() > 10 and np.isfinite(np.asarray(tp.mu)[rows]).all()
    pad, fresh, ok = (np.asarray(getattr(tp, k))[rows] for k in ("pad", "fresh", "ok"))
    held = ~fresh[1:] & ok[1:] & ok[:-1]
    assert 0.05 < fresh.mean() < 0.9 and (pad[1:][held] == pad[:-1][held]).all()
    telem = sorted((run / "A0" / "telem").glob("t*.npz"))
    assert sum(len(np.load(f)["level"]) for f in telem) == meta["ticks"] and list((run / "A0" / "archive").glob("a*.npz"))
    assert sum(meta["events"]["progress"]) + sum(meta["events"]["hurt"]) > 0


def test_every_death_of_the_game_is_a_death_the_senses_read(run):
    D = {k: np.concatenate([np.load(f)[k] for f in sorted((run / "A0" / "telem").glob("t*.npz"))]) for k in ("health", "action")}
    hp, act = D["health"].astype(int), D["action"].astype(np.int64)
    ticks, bodies = np.nonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0))
    read = [(r["body"], r["end"]) for r in lines(run / "A0" / "lives.jsonl", '"why": "death"')] if (run / "A0" / "lives.jsonl").exists() else []
    settled = [(int(b), int(t) + 1) for t, b in zip(ticks, bodies, strict=True) if t + 1 < len(hp) - 250]
    missed = [(b, t) for b, t in settled if not any(body == b and -20 <= end - t <= 250 for body, end in read)]
    print(json.dumps({"game_deaths": len(ticks), "old_enough_to_have_been_read": len(settled), "read_by_the_senses": len(read), "missed": missed}))
    assert not missed


def test_the_actor_took_new_weights_while_it_played_and_the_learner_still_reads_its_tape_as_played(run):
    log = (run / "A0.log").read_text()
    seen = [r["updates"] for r in lines(run / "A0.log", '"tick"')]
    trained = lines(run / "learn.log", '"f1"')
    assert "policy_load_failed" not in log and seen[-1] > seen[0] and trained[-1]["updates"] - trained[0]["updates"] >= 50
    net, state, _ = load_net(run / "learn" / "net.pt", "cuda:0")
    tp = Tape(json.loads((run / "A0" / "meta.json").read_text())["tape"])
    lg, mu, m_ = replayed(net, tp, int(tp.ready().min()) - T - 2, range(tp.n))
    gap = float(kl_probs(mu, lg, net.floor)[m_].mean())
    print(json.dumps({"reloads_seen": len(set(seen)) - 1, "learner_updates": state["updates"] - trained[0]["updates"], "kl_of_the_last_19_s_as_taped_from_the_final_weights": round(gap, 4)}))
    assert gap < 0.5


def test_the_learner_moved_every_part_and_kept_the_policy_that_played(run):
    head, end = load_net(HEAD, "cuda:0")[0], load_net(run / "learn" / "net.pt", "cuda:0")[0]
    a, b = head.state_dict(), end.state_dict()
    moved = {part: float(sum((b[k] - a[k]).float().square().sum() for k in b if k.startswith(pre)) ** 0.5) for part, pre in PARTS.items()}
    tp = Tape(json.loads((run / "A0" / "meta.json").read_text())["tape"])
    start = int(tp.ready().min()) - T - 2
    (lg0, _, m_), (lg1, _, _) = replayed(head, tp, start, range(tp.n)), replayed(end, tp, start, range(tp.n))
    drift = float(kl_probs(probs(lg0, head.floor), lg1, end.floor)[m_].mean())
    trained = lines(run / "learn.log", '"f1"')
    print(json.dumps({"moved": {k: round(v, 3) for k, v in moved.items()}, "kl_from_the_head_policy": round(drift, 4), "forecast_16_ticks_first_last": [trained[0]["f16"], trained[-1]["f16"]],
                      "anchor_kl_last": trained[-1]["kl"]}))
    assert all(v > 0 for v in moved.values()) and drift < 0.5 and trained[-1]["f16"] < trained[0]["f16"] and trained[-1]["kl"] < 0.5
    assert set(moved) == set(PARTS) and all(k in trained[-1] for k in ("o_hurt", "o_death", "h_here", "d_far", "d_timed", "gain")) and max(r["d_timed"] for r in trained) > 0.5


def test_frozen_play_in_real_time_meets_its_deadlines(tmp_path):
    exam = tmp_path / "exam"
    assert one(tmp_path / "exam.log", "--run", exam, "--ckpt", HEAD, "--frozen", 1, "--rt", 1, "--envs", 8, "--gpus", 2, "--device", "cuda:1", "--minutes", 1, "--seed", 9, "--record-tape",
               "--tape-cap", 1000).wait(timeout=600) == 0, (tmp_path / "exam.log").read_text()[-2000:]
    meta, cfg = json.loads((exam / "meta.json").read_text()), json.loads((exam / "config.json").read_text())
    print(json.dumps({"rt": meta["rt"], "frame_to_pad_ms": meta["frame_to_pad_ms"]}))
    assert meta["frozen"] and cfg["frozen"] and cfg["rt"] and not cfg["pool"] and len(cfg["starting_saves"]) == 8
    assert meta["rt"]["decisions"] > 8 * 400 and meta["rt"]["late_decisions"] <= meta["rt"]["decisions"] // 100 and meta["frame_to_pad_ms"]["p95"] < 100
    assert Tape(meta["tape"]).meta["fixed_weights"]


def test_a_tape_from_before_the_unification_anchors_the_policy_to_the_network_as_loaded(run):
    if not (OLD_TAPE / "tok.npy").exists():
        pytest.skip(f"{OLD_TAPE}'s frames are gone (runs/lab/CLEANUP_2026-11-24_bulk.txt)")
    pool = run / "old-pool"
    pool.mkdir()
    (pool / "before").symlink_to(OLD_TAPE)
    assert one(run / "old.log", "--learn", 1, "--run", run / "old", "--ckpt", HEAD, "--pool", pool, "--device", "cuda:0", "--updates", 2, "--log-every", 0).wait(timeout=600) == 0
    first = lines(run / "old" / "learn.jsonl", '"f1"')[0]
    print(json.dumps({k: first[k] for k in ("kl", "kl_played", "u_loss", "rho_mean", "f_pairs")}))
    assert first["updates"] - load_net(HEAD, "cpu")[1]["updates"] == 1 and first["kl"] < 1e-3 and first["u_loss"] == 0 and abs(first["rho_mean"] - 1) < 0.01 and first["f_pairs"] > 0
