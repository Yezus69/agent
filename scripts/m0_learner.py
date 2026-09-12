import gc
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F_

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
        r.add_goal(g, rng.standard_normal(936).astype(np.float16), 0, 60.0, 0, 0, g, -1, 0)
    for i in range(n):
        d = {
            k: np.asarray(rng.standard_normal(s) if t[0] == "f" else rng.integers(0, 2, s), t)
            for k, (t, s) in fs.items()
        }
        d["a"] = np.concatenate([rng.integers(0, 25, 1), rng.integers(0, 3, S - 1)]).astype(np.int16)
        d["a_exposure"] = d["a"]
        d["mu_logprob"] = np.where(np.arange(S) == 0, np.log(1 / 25), np.log(1 / 3)).astype(np.float32)
        d.update(t=i, capture_ns=i * 100_000_000 // 3, pre_pca=0, nocontrol=0, ambiguous=rng.random() < 0.02)
        d.update(lag=rng.random() < 0.05, macro=rng.random() < 0.2, goal_instance_id=i // 50 % 4, node_id=-1)
        d["planner_ids"] = np.where(rng.random(32) < 0.5, rng.integers(0, 100, 32), -1)
        r.append(**d)
        if i % 16 == 0:
            r.append_hz(i, rng.standard_normal(3072) * 0.1, np.zeros(2048))
    return r


def providers(replay, cfg, P, device, rng):
    lc, hz = cfg["learn"], cfg["runtime"]["tick_hz"]
    rec, hold = int(lc["mixture_recent_min"] * 60), int(lc["holdout_recent_min"] * 60)

    def rn(*s):
        return torch.randn(*s, device=device)

    def coin(*s, p=0.5):
        return torch.rand(*s, device=device) < p

    def unit(*s):
        return F_.normalize(rn(*s), dim=-1)

    def labels(win, version, burnin=None):
        burnin = lc["burnin"] if burnin is None else burnin
        B, n = win["F"].shape[0], win["F"].shape[1] - burnin
        lab = dict(completion=coin(B, n, p=0.03), life_lost=coin(B, n, p=0.02), reset=coin(B, n, p=0.01))
        lab.update(r_root=coin(B, n, p=0.02).float(), phi=torch.rand(B, n, device=device))
        lab["mask"] = torch.as_tensor(np.maximum(win["lag"], win["nocontrol"])[:, burnin:], device=device)
        lab.update(node_desc=rn(B, n, 32, 256).half(), desc_goal=rn(B, n, 256), goal_is_place=coin(B, n))
        lab["nmask"] = torch.as_tensor(win["planner_ids"][:, burnin:] >= 0, device=device).to(torch.uint8)
        lab.update(
            ledger_in=rn(B, n, 8, 520).half(), ledger_mask=coin(B, n, 8).to(torch.uint8), ledger_flags=rn(B, n, 16)
        )
        lab.update(loc_target=unit(B, n, 256), loc_valid=coin(B, n, p=0.9))
        lab.update(dijkstra_next=torch.randint(0, 32, (B, n), device=device), plan_valid=coin(B, n, p=0.8))
        lab["dijkstra_dist"] = torch.randint(0, 10, (B, n), device=device).float()
        lab.update(
            patch_target=torch.softmax(rn(B, n, P), -1), visible=coin(B, n).float(), ground_valid=coin(B, n, p=0.7)
        )
        lab.update(tnode_target=unit(B, n, 256), tnode_valid=coin(B, n, p=0.7), e_g_next=unit(B, n, 256))
        lab.update(intent_valid=coin(B, n, p=0.7), k=torch.rand(B, n, device=device) * 10, k_valid=coin(B, n, p=0.7))
        lab.update(type=torch.randint(0, 8, (B, n), device=device), succ=torch.randint(0, 6, (B, n), device=device))
        lab.update(elem=torch.randint(0, 9, (B, n), device=device), contract_valid=coin(B, n, p=0.7))
        return lab

    def hud():
        Bh = lc["hud_stream"]["B"]
        bar = coin(Bh, 8)
        crops = torch.randint(0, 256, (Bh, 8, 3, 64, 64), dtype=torch.uint8, device=device)
        return dict(
            crops=crops,
            vals=torch.rand(Bh, 8, device=device) * torch.where(bar, 1.0, 100.0),
            val_mask=coin(Bh, 8, p=0.8),
            is_bar=bar,
        )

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
            at[f"ledger_in_{k}"], at[f"ledger_mask_{k}"] = rn(Ba, 8, 520).half(), coin(Ba, 8).to(torch.uint8)
            at[f"ledger_flags_{k}"], at[f"desc_node_{k}"] = rn(Ba, 16), rn(Ba, 256)
        at.update(goal=rn(Ba, 936), cands=rn(Ba, N, 936), cand_mask=coin(Ba, N, p=0.7).to(torch.uint8))
        at.update(
            R_root=torch.rand(Ba, device=device),
            tau=torch.rand(Ba, device=device) * 600 + 10,
            c=coin(Ba, p=0.95).float(),
        )
        at["outcome"] = torch.randint(0, 5, (Ba,), device=device)
        at["outcome"][0] = 0
        return at

    def labeled():
        ls = lc["labeled_stream"]
        Bl, T, n_pairs = ls["B"], ls["pre_ticks"] + ls["clip_steps"], 6
        n_valid = torch.full((Bl,), T, device=device)
        n_valid[::2] = ls["pre_ticks"] + 60
        valid = (torch.arange(T, device=device)[None] < n_valid[:, None]).to(torch.uint8)
        clips = dict(f=rn(Bl, T, 340) * valid[:, :, None], valid=valid, goal_inputs=rn(Bl, 936))
        clips.update(
            end_state=torch.randint(0, 4, (Bl,), device=device), end_w=torch.rand(Bl, device=device).round() / 2 + 0.5
        )
        clips.update(within=torch.randint(-1, 2, (Bl,), device=device), camera_only=coin(Bl, p=0.3).to(torch.uint8))
        clips.update(
            phi_target=torch.rand(Bl, T, device=device), bootstrap_mask=coin(Bl, T, p=0.7).to(torch.uint8) * valid
        )
        clips.update(
            pair_idx=torch.randint(0, Bl, (n_pairs, 2), device=device),
            preferred=torch.randint(0, 2, (n_pairs,), device=device),
            pair_holdout=torch.rand(n_pairs, device=device) < 0.2,
        )
        pairs = dict(f_before=rn(16, 8, 340), f_after=rn(16, 8, 340), goal_inputs=rn(16, 936))
        pairs.update(
            dt=torch.randint(20, 800, (16,), device=device).float(), answer=torch.randint(0, 3, (16,), device=device)
        )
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
    rungs = ((16, 64, True), (16, 48, True), (12, 48, True), (16, 64, False))
    if len(sys.argv) > 2:
        rungs = ((int(sys.argv[1]), int(sys.argv[2]), len(sys.argv) < 4),)
    for B, T, skill in rungs:
        cfg["learn"]["B"], cfg["learn"]["T"] = B, T
        pv = providers(replay, cfg, P, dev, rng)
        if not skill:
            pv["skill"] = lambda: None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tag = f"rung B={B} T={T}+1 burnin={cfg['learn']['burnin']} skill_stream={skill}"
        print(f"{tag}: {torch.cuda.memory_allocated() / 1e9:.1f} GB allocated before the rung")
        tr = Trainer(student, assessor, replay, cfg, dev, pv)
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
            print(f"{tag}: {rate:.2f} updates/s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            print(" ".join(f"{k}={v:.3g}" for k, v in out.items()))
        except torch.OutOfMemoryError:
            print(f"{tag}: OOM, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        del tr, pv


if __name__ == "__main__":
    main()
