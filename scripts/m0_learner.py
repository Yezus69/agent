import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.learn.trainer import Trainer
from couch.memory.replay import Replay, fields
from couch.student.model import Student

FACTORS = [("stick_l", "grid", 25), ("btn", "tap_hold", 14)]
S, L = 15, 67


def fill(root, P, n, rng, capacity=None):
    r, fs = Replay(root, P, S, L, capacity or n), fields(P, S, L)
    for g in (1, 2, 3):
        r.add_goal(g, rng.standard_normal(945).astype(np.float16), 0, 60.0, 0, 0, g, -1, 0)
    for i in range(n):
        d = {
            k: np.asarray(rng.standard_normal(s) if t[0] == "f" else rng.integers(0, 2, s), t)
            for k, (t, s) in fs.items()
        }
        d["a"] = np.concatenate([rng.integers(0, 25, 1), rng.integers(0, 3, S - 1)]).astype(np.int16)
        d["a_exposure"] = d["a"]
        d["mu_logprob"] = np.where(np.arange(S) == 0, np.log(1 / 25), np.log(1 / 3)).astype(np.float32)
        d.update(t=i, capture_ns=i * 100_000_000 // 3, pre_pca=0, nocontrol=0, ambiguous=rng.random() < 0.02)
        d.update(lag=rng.random() < 0.05, scripted=rng.random() < 0.2, goal_instance_id=i // 50 % 4, node_id=-1)
        d["override_mask"] = np.full(S, d["scripted"], np.uint8)
        d["pause_mask"] = np.zeros(S, np.uint8)
        d["scripted_source"] = int(d["scripted"])
        d["mu_logprob"][d["override_mask"].astype(bool)] = 0
        d["planner_ids"] = np.where(rng.random(32) < 0.5, rng.integers(0, 100, 32), -1)
        r.append(**d)
        if i % 16 == 0:
            r.append_hz(i, rng.standard_normal(3072) * 0.1, np.zeros(2048))
    return r


def providers(replay, cfg, P, rng):
    lc, hz = cfg["learn"], cfg["runtime"]["tick_hz"]
    rec, hold = int(lc["mixture_recent_min"] * 60), int(lc["holdout_recent_min"] * 60)

    pool = {}

    def rn(*s):
        if s not in pool:
            pool[s] = rng.standard_normal(s, dtype=np.float32)
        return pool[s]

    def coin(*s, p=0.5):
        return rng.random(s) < p

    def unit(*s):
        x = rn(*s)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def ri(lo, hi, *s):
        return rng.integers(lo, hi, s)

    def labels(win, version, burnin=None):
        burnin = lc["burnin"] if burnin is None else burnin
        B, n = win["F"].shape[0], win["F"].shape[1] - burnin
        lab = {k: coin(B, n, p=p) for k, p in (("completion", 0.03), ("life_lost", 0.02), ("reset", 0.01))}
        lab.update(r_root=coin(B, n, p=0.02).astype(np.float32), phi=rng.random((B, n), dtype=np.float32))
        lab["mask"] = np.maximum(win["lag"], win["nocontrol"])[:, burnin:]
        lab.update(node_desc=rn(B, n, 32, 256).astype(np.float16), desc_goal=rn(B, n, 256), goal_is_place=coin(B, n))
        lab["nmask"] = (win["planner_ids"][:, burnin:] >= 0).astype(np.uint8)
        lab.update(ledger_in=rn(B, n, 8, 520).astype(np.float16), ledger_mask=coin(B, n, 8).astype(np.uint8))
        lab.update(ledger_flags=rn(B, n, 16), loc_target=unit(B, n, 256), loc_valid=coin(B, n, p=0.9))
        lab.update(dijkstra_next=ri(0, 32, B, n), plan_valid=coin(B, n, p=0.8))
        lab["dijkstra_dist"] = ri(0, 10, B, n).astype(np.float32)
        pt = np.exp(rn(B, n, P))
        lab.update(patch_target=pt / pt.sum(-1, keepdims=True), visible=coin(B, n).astype(np.float32))
        lab.update(ground_valid=coin(B, n, p=0.7), tnode_target=unit(B, n, 256), tnode_valid=coin(B, n, p=0.7))
        lab.update(ground_e_g=unit(B, n, 256), ground_type=np.eye(8, dtype=np.float32)[ri(0, 8, B, n)])
        lab.update(e_g_next=unit(B, n, 256), intent_valid=coin(B, n, p=0.7))
        lab["k"] = rng.random((B, n), dtype=np.float32) * 10
        lab.update(k_valid=coin(B, n, p=0.7), type=ri(0, 8, B, n), succ=ri(0, 6, B, n), elem=ri(0, 9, B, n))
        lab["contract_valid"] = coin(B, n, p=0.7)
        return lab

    def hud():
        Bh = lc["hud_stream"]["B"]
        bar = coin(Bh, 8)
        crops = (rn(Bh, 8, 3, 64, 64) * 40 + 128).clip(0, 255).astype(np.uint8)
        vals = (rng.random((Bh, 8)) * np.where(bar, 1.0, 100.0)).astype(np.float32)
        return dict(crops=crops, vals=vals, val_mask=coin(Bh, 8, p=0.8), is_bar=bar)

    def skill():
        sb = lc["skill_batch"]
        win = replay.sample_windows(sb["B"], sb["T"], sb["burnin"], rng, recent_s=rec, holdout_s=hold, tick_hz=hz)
        return win, labels(win, None, sb["burnin"])

    def attempts():
        Ba, N = lc["attempt_batch"]["B"], 6
        at = {
            k: replay.sample_windows(Ba, 0, lc["burnin"], rng, recent_s=rec, holdout_s=hold, tick_hz=hz)
            for k in ("start", "end")
        }
        for k in ("start", "end"):
            at[f"ledger_in_{k}"], at[f"ledger_mask_{k}"] = rn(Ba, 8, 520).astype(np.float16), coin(Ba, 8)
            at[f"ledger_flags_{k}"], at[f"desc_node_{k}"] = rn(Ba, 16), rn(Ba, 256)
        at.update(goal=rn(Ba, 945), cands=rn(Ba, N, 945), cand_mask=coin(Ba, N, p=0.7).astype(np.uint8))
        at.update(R_root=rng.random(Ba, dtype=np.float32), tau=rng.random(Ba, dtype=np.float32) * 600 + 10)
        at.update(c=coin(Ba, p=0.95).astype(np.float32), outcome=ri(0, 6, Ba))
        at["outcome"][0] = 0
        return at

    def labeled():
        ls = lc["labeled_stream"]
        Bl, T, n_pairs = ls["B"], ls["pre_ticks"] + ls["clip_steps"], 6
        n_valid = np.full(Bl, T)
        n_valid[::2] = ls["pre_ticks"] + 60
        valid = (np.arange(T)[None] < n_valid[:, None]).astype(np.uint8)
        clips = dict(f=rn(Bl, T, 340) * valid[:, :, None], valid=valid, goal_inputs=rn(Bl, 945))
        clips.update(end_state=ri(0, 4, Bl), end_w=(np.round(rng.random(Bl)) / 2 + 0.5).astype(np.float32))
        clips.update(within=ri(-1, 2, Bl), camera_only=coin(Bl, p=0.3).astype(np.uint8))
        clips.update(phi_target=rng.random((Bl, T), dtype=np.float32), bootstrap_mask=coin(Bl, T, p=0.7) * valid)
        clips.update(pair_idx=ri(0, Bl, n_pairs, 2), preferred=ri(0, 2, n_pairs), pair_holdout=coin(n_pairs, p=0.2))
        pairs = dict(f_before=rn(16, 8, 340), f_after=rn(16, 8, 340), goal_inputs=rn(16, 945))
        pairs.update(dt=ri(20, 800, 16).astype(np.float32), answer=ri(0, 3, 16))
        return clips, pairs

    return dict(labels=labels, hud=hud, skill=skill, attempts=attempts, labeled=labeled)


def main():
    cfg, dev, rng = load("sm64"), torch.device("cuda:1"), np.random.default_rng(0)
    torch.cuda.set_device(dev)
    P = 300
    t0 = time.perf_counter()
    replay = fill(Path(tempfile.mkdtemp()) / "replay", P, 4000, rng)
    print(f"replay: {len(replay)} random steps in {time.perf_counter() - t0:.1f} s")
    torch.manual_seed(0)
    student, assessor = Student(P, 15, 20, FACTORS, cfg["student"]).to(dev), Assessor().to(dev)
    B, T = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (16, 64)
    starts = None if len(sys.argv) < 4 or sys.argv[3] == "all" else int(sys.argv[3])
    cfg["learn"]["B"], cfg["learn"]["T"] = B, T
    tag = f"rung B={B} T={T}+1 burnin={cfg['learn']['burnin']} open_starts={starts or 'all'}"
    tr = Trainer(student, assessor, replay, cfg, dev, providers(replay, cfg, P, rng))
    tr.open_starts = starts
    try:
        for _ in range(3):
            tr.update()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(30):
            out = tr.update()
        torch.cuda.synchronize()
        rate = 30 / (time.perf_counter() - t0)
        peak, res = torch.cuda.max_memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9
        print(f"{tag}: {rate:.2f} updates/s, peak {peak:.1f} GB allocated, {res:.1f} GB reserved")
        print(" ".join(f"{k}={v:.3g}" for k, v in out.items()))
    except torch.OutOfMemoryError:
        print(f"{tag}: OOM, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB allocated")


if __name__ == "__main__":
    main()
