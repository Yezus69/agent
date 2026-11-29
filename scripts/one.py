import argparse
import collections
import copy
import fcntl
import json
import os
import queue
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch import adapter
from couch.agent.trials import HORIZON, SURE, Ledger, Trials, arm_z, trial_loss
from couch.configs import load as game_config
from couch.agent.one import (
    BRAIN, CRITIC, DEPTH, DRAWN, DUAL, EFF, EVENTS, EYES, GRID, HELD, K, NAMED, NB, NMEM, NSC, OFF_SIM, PLACES, PLAN_SW, POLICY, STICK, STILL, STILL_PICTURE, WORLD,
    Cache, HintGuide, Kept, L2InitAdamW, Net, Places, Prefs, Progress, Reader, Tape, TwoHot,
    agc_clip_, agency_loss, cap_logits, dream_loss_v7, follow, forecast_loss, guessed, heat, kl_pp, load_net, mem_tick, own_logits, pad32, pi_distill_loss, pick_windows, pref_loss, probs, publish, quasimetric_loss,
    read_window, reads, repaid, rl_loss_v6, rl_loss_v7, sample, self_outcome_batch_pref_loss, stack_windows, step, tempered, unroll, way_anchor_pref_loss, weights_hash, where_loss,
)

GROUPS = (EYES + BRAIN, POLICY, CRITIC + WORLD, DEPTH, DUAL)
PRIOR = 8.0


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _pad_moment(old_t, target_shape):
    if old_t.shape == target_shape:
        return old_t
    if old_t.ndim == len(target_shape) == 4 and old_t.shape[0] == target_shape[0] and old_t.shape[2:] == target_shape[2:] and target_shape[1] > old_t.shape[1]:
        pad = torch.zeros(old_t.shape[0], target_shape[1] - old_t.shape[1], *old_t.shape[2:], dtype=old_t.dtype, device=old_t.device)
        return torch.cat([old_t, pad], 1)
    if old_t.ndim == len(target_shape) and old_t.shape[1:] == target_shape[1:] and target_shape[0] > old_t.shape[0]:
        pad = torch.zeros(target_shape[0] - old_t.shape[0], *old_t.shape[1:], dtype=old_t.dtype, device=old_t.device)
        return torch.cat([old_t, pad], 0)
    return None


def carry_opt(saved, opt, net=None, old_keys=None):
    cur, groups = opt.state_dict(), saved["param_groups"]
    n_cur, n_old = len(cur["param_groups"]), len(groups)
    if net is None or old_keys is None:
        if n_old < n_cur or any(len(g["params"]) != len(c["params"]) for g, c in zip(groups[:n_cur], cur["param_groups"], strict=True)):
            raise ValueError(f"saved optimizer groups {[len(g['params']) for g in groups]} do not match {[len(c['params']) for c in cur['param_groups']]}")
        if n_old == n_cur:
            opt.load_state_dict(saved)
            return n_cur
        state = {i_new: saved["state"][i_old] for g, c in zip(groups[:n_cur], cur["param_groups"], strict=True)
                 for i_old, i_new in zip(g["params"], c["params"], strict=True) if i_old in saved["state"]}
        opt.load_state_dict({"state": state, "param_groups": [dict(c) | {k: v for k, v in g.items() if k != "params"} for g, c in zip(groups[:n_cur], cur["param_groups"], strict=True)]})
        return n_cur
    named = list(net.named_parameters())
    by_group = [[(name, p) for name, p in named if name.startswith(pre)] for pre in GROUPS]
    n_match = min(n_old, n_cur)
    state = {}
    for g_old, g_cur, g_named in zip(groups[:n_match], cur["param_groups"][:n_match], by_group[:n_match], strict=True):
        existing = [(i_new, p) for i_new, (name, p) in zip(g_cur["params"], g_named, strict=True) if name in old_keys]
        if len(existing) != len(g_old["params"]):
            continue
        for i_old, (i_new, p) in zip(g_old["params"], existing, strict=True):
            if i_old not in saved["state"]:
                continue
            st_old = saved["state"][i_old]
            mapped = {}
            ok = True
            for k, v in st_old.items():
                if torch.is_tensor(v) and v.ndim > 0:
                    mv = _pad_moment(v, p.shape)
                    if mv is None:
                        ok = False
                        break
                    mapped[k] = mv
                else:
                    mapped[k] = v
            if ok:
                state[i_new] = mapped
    new_groups = [dict(c) | ({k: v for k, v in groups[i].items() if k not in ("params", "lr", "weight_decay", "l2_wd")} if i < n_old else {})
                  for i, c in enumerate(cur["param_groups"])]
    opt.load_state_dict({"state": state, "param_groups": new_groups})
    return len(state)


def make_init_params(net, saved=None):
    seed = net.cfg.get("init_seed")
    if seed is not None:
        ref = Net(
            net.cfg["size"], net.cfg["ctx"], net.cfg.get("button_floor", 0.01),
            stick_n=net.stick_n, n_buttons=net.nb, n_sc=net.n_sc,
            with_where=net.cfg.get("with_where", True),
            qk_norm=net.cfg.get("qk_norm", True),
            legacy_norm=net.cfg.get("legacy_norm", False),
            logit_cap=net.cfg.get("logit_cap", 12.0),
            init_seed=seed,
            spatial=net.cfg.get("spatial", False),
            quasimetric=net.cfg.get("quasimetric", False),
            pref_ens=net.cfg.get("pref_ens", False),
            search=net.cfg.get("search", False),
            agency=net.cfg.get("agency", False),
        )
        ref_sd = dict(ref.named_parameters())
        return {
            p: (ref_sd[k].detach().to(device=p.device, dtype=p.dtype).clone() if k in ref_sd and ref_sd[k].shape == p.shape else p.detach().clone())
            for k, p in net.named_parameters() if p.ndim >= 2
        }
    # Resumed/warm-started checkpoint with init_seed=None: restore persisted theta_0 anchor when available,
    # otherwise snapshot the loaded initial parameters so L2InitAdamW NEVER shrinks pretrained weights toward 0.0!
    saved_init = (saved or {}).get("init_params") or {}
    return {
        p: (saved_init[k].detach().to(device=p.device, dtype=p.dtype).clone() if k in saved_init and tuple(saved_init[k].shape) == tuple(p.shape) else p.detach().clone())
        for k, p in net.named_parameters() if p.ndim >= 2
    }


def _opt_bool(v):
    return None if v is None or int(v) < 0 else bool(int(v))


def start_net(a, dev, stick_n=STICK, n_buttons=NB):
    sp = _opt_bool(getattr(a, "spatial", -1))
    qm = _opt_bool(getattr(a, "quasimetric", -1))
    pe = _opt_bool(getattr(a, "pref_ens", -1))
    sr = _opt_bool(getattr(a, "search", -1))
    ag = _opt_bool(getattr(a, "agency", -1))
    if a.ckpt:
        return load_net(a.ckpt, dev, spatial=sp, quasimetric=qm, pref_ens=pe, search=sr, agency=ag)
    return Net(
        a.size, stick_n=stick_n, n_buttons=n_buttons, init_seed=a.seed,
        spatial=bool(sp), quasimetric=bool(qm), pref_ens=bool(pe), search=bool(sr), agency=bool(ag),
    ).to(dev).eval(), {}, []


def prices_of(a):
    return dict(objective=a.objective_pay, progress=a.progress_pay, hurt=a.hurt_cost, death=a.death_cost, place=a.place_pay, pref=a.pref_pay)


class RecordingWriter:
    def __init__(self):
        self.pool, self.pending = ThreadPoolExecutor(1), collections.deque()

    def submit(self, work, *args):
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(work, *args))

    def close(self):
        self.pool.shutdown()
        for job in self.pending:
            job.result()


class Archive:
    def __init__(self, run, stride=10, size=96):
        self.dir, self.size, self.stride, self.every = Path(run) / "archive", size, stride, max(1, 600 // stride)
        self.buf, self.t0 = [], 0
        self.writer = RecordingWriter()
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, first):
        import cv2
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (self.size, self.size * 3 // 4), interpolation=cv2.INTER_AREA) for f in frames], act, first))
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if self.buf:
            buf, t0, self.buf = self.buf, self.t0, []
            self.writer.submit(self._write, buf, t0)

    def counter(self, tick, frames, before, after):
        from PIL import Image
        for body in np.flatnonzero((after >= 0) & (after != before)):
            self.writer.submit(Image.fromarray(frames[body].copy()).save, self.dir / f"counter_b{body}_t{tick}_{before[body]}_to_{after[body]}.png")

    def _write(self, buf, t0):
        import cv2
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), act=np.stack([r[1] for r in buf]),
                 first=np.stack([r[2] for r in buf]), n=len(buf[0][0]), stride=self.stride)

    def close(self):
        self.flush()
        self.writer.close()


def play(a):
    pool = Path(a.pool) if a.pool else None
    if a.hints and (a.frozen or a.rt or pool is None):
        raise SystemExit("--hints is for learning actors only (H7: frozen exams and controls play without teacher hints)")
    if getattr(a, "epistemic_exp", 0) and (a.frozen or a.rt or pool is None):
        raise SystemExit("--epistemic-exp is for learning actors only (H7: frozen exams and controls must not use exploration bursts)")
    if int(getattr(a, "epistemic_exp", 0)) not in (0, 1, 2, 3):
        raise SystemExit(f"--epistemic-exp must be 0 (off), 1 (full), 2 (entity-only), or 3 (frontier-only), got {a.epistemic_exp}")
    if getattr(a, "frontier", 0) and (a.frozen or a.rt or pool is None):
        raise SystemExit("--frontier is for learning actors only (H7: frozen exams and controls must not use FrontierMemory)")
    if getattr(a, "plan_explore", 0) and (a.frozen or a.rt or pool is None):
        raise SystemExit("--plan-explore is for learning actors only (H7: frozen exams and controls must not use Thompson search exploration)")
    if float(getattr(a, "gumbel_scale", 0.0)) > 0.0 and (a.frozen or a.rt or pool is None):
        raise SystemExit("--gumbel-scale > 0 is for learning actors only (H7: frozen exams and controls must not use Gumbel search noise)")
    path = Path(tempfile.gettempdir()) / f"one-actors-{os.getuid()}.lock"
    mode = fcntl.LOCK_EX if a.rt else fcntl.LOCK_SH
    with path.open("a") as lease:
        try:
            fcntl.flock(lease, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for the active real-time exam or gameplay fleet to finish.", flush=True)
            fcntl.flock(lease, mode)
        return _play(a)


def _play(a):
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(dev)
    game = adapter.game(a.game)
    stick_n = int(getattr(game, "STICK", STICK))
    nb = len(game.BUTTONS)
    still_cell = int(getattr(game, "STILL", STILL))
    run, n = Path(a.run), a.envs
    half = dev.type == "cuda"
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0, held_fresh = start_net(a, "cpu", stick_n=stick_n, n_buttons=nb)
    if net.stick_n != stick_n or net.nb != nb:
        raise SystemExit(f"network controller ({net.stick_n}, {net.nb}) does not match game {a.game} ({stick_n}, {nb})")
    pol_up = int(s0.get("updates", s0.get("rl_updates", 0)))
    weights = weights_hash({k: v for k, v in net.state_dict().items() if k not in held_fresh})[:12]
    rungs = len(s0["ladder"][1]) if s0.get("ladder") else PLACES
    seen_init = s0.get("seen")
    del s0
    net.to(dev)
    pool = Path(a.pool) if a.pool else None
    action_mask = getattr(game, "ACTION_MASK", None)
    if a.bold > 1 and (a.frozen or a.rt or (pool is None and not a.reader_from)):
        raise SystemExit("--bold needs the fleet's count of play at each place (learning actors only)")
    if a.frozen and pool is not None:
        raise SystemExit("a frozen exam cannot subscribe to policy updates; use --record-tape to keep its play")
    if a.hints and (a.frozen or a.rt or pool is None):
        raise SystemExit("--hints is for learning actors only (H7: frozen exams and controls play without teacher hints)")
    if getattr(a, "epistemic_exp", 0) and (a.frozen or a.rt or pool is None):
        raise SystemExit("--epistemic-exp is for learning actors only (H7: frozen exams and controls must not use exploration bursts)")
    if int(getattr(a, "epistemic_exp", 0)) not in (0, 1, 2, 3):
        raise SystemExit(f"--epistemic-exp must be 0 (off), 1 (full), 2 (entity-only), or 3 (frontier-only), got {a.epistemic_exp}")
    if getattr(a, "frontier", 0) and (a.frozen or a.rt or pool is None):
        raise SystemExit("--frontier is for learning actors only (H7: frozen exams and controls must not use FrontierMemory)")
    if getattr(a, "plan_explore", 0) and (a.frozen or a.rt or pool is None):
        raise SystemExit("--plan-explore is for learning actors only (H7: frozen exams and controls must not use Thompson search exploration)")
    if float(getattr(a, "gumbel_scale", 0.0)) > 0.0 and (a.frozen or a.rt or pool is None):
        raise SystemExit("--gumbel-scale > 0 is for learning actors only (H7: frozen exams and controls must not use Gumbel search noise)")
    thompson_head = None
    thompson_k = 0
    if getattr(a, "plan_explore", 0) and net.search is not None and getattr(net.search, "q_ens", None) is not None:
        thompson_k = int(getattr(net.search.q_ens, "k_heads", 6))
        thompson_head = torch.randint(0, thompson_k, (n,), generator=gen, device=dev, dtype=torch.long)
    if a.calm != 1.0 and not a.frozen:
        raise SystemExit("--calm is for frozen play: a learning actor draws its pad from the policy's own odds")
    if a.trials > 0 and (a.frozen or a.rt or pool is None):
        raise SystemExit("--trials is for learning actors only (H7: the trained agent plays its policy, never a move tried on purpose)")
    trials = Trials(game_config(a.game).get("moves", []), game.BUTTONS, n, stick_n, a.seed + 211, a.trials, PLACES) if a.trials > 0 else None
    explorer = None
    ep_mode = int(getattr(a, "epistemic_exp", 0))
    if ep_mode:
        from couch.agent.search import EpistemicExplorer, ExplorerConfig
        exp_cfg = ExplorerConfig(entity_only=(ep_mode == 2), frontier_only=(ep_mode == 3))
        explorer = EpistemicExplorer(net, n, cfg=exp_cfg, action_mask=action_mask, frozen=bool(a.frozen), rt_exam=bool(a.rt), seed=a.seed + 77)
    frontier_mem = frontier_state = frontier_rng = None
    if getattr(a, "frontier", 0) and net.quasimetric is not None:
        from couch.agent.frontier import FrontierBodyState, FrontierMemory
        frontier_mem = FrontierMemory(net.quasimetric, n_sc=net.quasimetric.n_sc, device=dev, frozen=bool(a.frozen))
        frontier_state = FrontierBodyState.zeros(n, net.quasimetric.reach.n_scales, net.quasimetric.reach.d_q, device=dev)
        frontier_rng = np.random.default_rng(a.seed + 131)
    agency_state = None
    agency_cg = None
    if getattr(net, "agency", None) is not None:
        from couch.agent.agency import AgencyState
        agency_state = AgencyState.zeros(n, net.agency.num_slots, net.agency.d_tok, device=dev)
    goal_cg = None
    u_next_zero = None
    prev_h = torch.zeros(n, net.d, device=dev, dtype=torch.float32)
    has_prev_h = torch.zeros(n, device=dev, dtype=torch.bool)
    sims = run / "sims"
    saves = game.Saves(sims, n, a.lineage)
    starts = saves.start()
    json.dump(vars(a) | {"weights": weights, "start_updates": pol_up, "starting_saves": starts}, open(run / "config.json", "w"), indent=1)
    env = game.fleet(n, sims, a.seed, rt=bool(a.rt), gpus=tuple(int(g) for g in a.gpus.split(",")), shards=a.shards, restart_every=round(a.restart_every * 600))
    senses = game.Senses(n, dev)
    tape_root = pool if pool is not None else run / "tapes" if a.record_tape else None
    tape = Tape(tape_root / f"{run.name}-{os.urandom(4).hex()}", n, a.tape_cap, create=True, stick_n=stick_n, n_buttons=nb,
                meta={"game": a.game, "buttons": list(game.BUTTONS), "senses": senses.identity, "fixed_weights": pool is None, "bold": float(a.bold)}) if tape_root is not None else None
    judge, archive = game.Judge(run), Archive(run, a.archive, a.archive_size) if a.archive else None
    cache, mem = Cache(net, n, dev, torch.bfloat16 if half else torch.float32), torch.zeros(n, NMEM, device=dev)
    lid, start, since, blind = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    prev_tok = None
    away = np.zeros(n, np.int64)
    ladder = Progress(n)
    hot = heat(seen_init, a.bold) if a.bold > 1 and seen_init is not None else None
    hot_rare = heat(seen_init, 2.0) if ep_mode == 3 and seen_init is not None else None
    reader = Reader(Path(a.pool or a.reader_from) / "places", dev) if a.lookup and (a.pool or a.reader_from) else None
    if reader is not None:
        reader.scan()
    hints = HintGuide(pool / "hints", dev, goal=reader.goal[0] if reader is not None and reader.goal else None, stick_n=stick_n, n_buttons=nb) if a.hints and pool is not None else None
    if hints is not None:
        hints.scan()
    hint_mask = (np.arange(n) % 2 == 0) if a.hint_half else np.ones(n, bool)
    th = TwoHot().to(dev) if a.plan > 0 else None
    readable = torch.zeros(PLACES, dtype=torch.bool, device=dev)
    readable[1:rungs + 1] = not (a.pool or a.reader_from)
    life, total = np.zeros((n, len(EVENTS))), np.zeros((n, len(EVENTS)))
    prev_ev = np.zeros((n, len(EVENTS)), np.float32)
    prev_pad = np.tile(np.array([still_cell] + [0] * nb, np.uint8), (n, 1))
    prev_forced = np.zeros(n, bool)
    hist = np.zeros((n, EFF, nb), np.float32)
    acc, delays = collections.Counter(), collections.Counter()
    stop = lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60) or (run / "STOP").exists()
    active_goal = None

    def _sc_for_qm(sc_t):
        if net.quasimetric is None or sc_t is None:
            return sc_t
        n_sc_q = int(getattr(net.quasimetric, "n_sc", sc_t.shape[-1]))
        if sc_t.shape[-1] < n_sc_q:
            return F.pad(sc_t.float(), (0, n_sc_q - sc_t.shape[-1]))
        return sc_t[..., :n_sc_q].float()

    def _wm_surp_1t(h_cur, pad_t, valid_t):
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=half):
            s0 = net.roll_init(prev_h.to(torch.bfloat16 if half else torch.float32))
            a_oh = pad32(pad_t, net.stick_n, net.nb).to(s0.dtype)
            rh = net.roll_h(net.roll_step(s0, a_oh)).float()
            surp = (1.0 - F.cosine_similarity(rh, h_cur.float(), dim=-1)).clamp(0.0, 2.0)
            return torch.where(valid_t, surp, torch.zeros_like(surp))

    def _run_agency(tok_in, pad_t, h_cur, lit_t, first_t, paused_t):
        nonlocal agency_state
        if getattr(net, "agency", None) is None:
            return None
        wm_s = _wm_surp_1t(h_cur, pad_t, has_prev_h & lit_t & ~first_t & ~paused_t)
        spf = cache.last_spatial_full
        if spf is not None and spf[0] is not None and spf[1] is not None and spf[2] is not None:
            sp_toks, sp_crds, sp_spr, sp_att = spf[0], spf[1], spf[2], spf[3]
        else:
            sp_toks = torch.zeros(n, net.agency.num_slots, net.agency.d_tok, device=dev, dtype=torch.float32)
            sp_crds = torch.zeros(n, net.agency.num_slots, 2, device=dev, dtype=torch.float32)
            sp_spr = torch.full((n, net.agency.num_slots, 2), 0.15, device=dev, dtype=torch.float32)
            sp_att = None
        if agency_cg is not None:
            return agency_cg(
                sp_toks, sp_crds, sp_spr, pad_t,
                tok=tok_in, attn=sp_att, wm_surp=wm_s,
                lit=lit_t, first=first_t, paused=paused_t,
            )
        ag_o, agency_state = net.agency.step(
            agency_state, sp_toks, sp_crds, sp_spr, pad_t,
            tok=tok_in, attn=sp_att, wm_surp=wm_s,
            lit=lit_t, first=first_t, paused=paused_t,
            update_stats=not bool(a.frozen),
        )
        return ag_o

    def think_trunk(tok, pad, sc, first, ev_prev=None, died=None, goal=None):
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=half):
            h, m, was = mem_tick(net, step(net, cache, tok, pad, sc, first, ev_prev=ev_prev, died=died, goal=goal), mem, first)
        with torch.no_grad():
            hf = h.float()
            if reader is not None:
                soft, off, sim, paused = reader.read(tok, return_paused=True)
                return hf, m, was, torch.stack([soft, off, sim]).cpu().numpy(), paused.cpu().numpy()
            if getattr(net, "where", None) is None:
                z = np.zeros(n, np.float32)
                return hf, m, was, np.stack([z, np.ones_like(z), z]), np.zeros(n, bool)
            odds = net.where(tok).float().masked_fill(~(readable | (torch.arange(PLACES, device=dev) == 0)), -float("inf")).softmax(-1)
            way = odds * readable
            soft = (way @ torch.arange(PLACES, device=dev, dtype=torch.float32)) / way.sum(-1).clamp(min=1e-9)
            return hf, m, was, torch.stack([soft, odds[:, 0], torch.ones_like(soft)]).cpu().numpy(), np.zeros(n, bool)

    def think_act(hf, ef, held, pad, sc_t, goal_ext=None, has_ext=None):
        nonlocal active_goal
        with torch.no_grad():
            if goal_cg is not None:
                lg_base = net.act(hf, ef, held, pad[:, 0], cache.last_prop, sc_t, goal=None, spatial=cache.last_spatial, goal_scale=0.0, cap=False).float()
                z_g, s_lg, b_lg, _, _ = goal_cg(hf, _sc_for_qm(sc_t), lg_base, u_next_zero)
                active_goal = z_g
                return cap_logits(torch.cat([s_lg.float(), b_lg.float(), lg_base[..., -1:]], -1), net.stick_n, net.logit_cap)
            goal_use = None
            if a.goal_steer > 0.0 or (goal_ext is not None and not a.frozen and not a.rt):
                if a.frozen or a.rt:
                    goal_use = net.propose_goal(hf, sc=sc_t, deterministic=True, external_goal=None, frozen=True)
                else:
                    goal_use = net.propose_goal(hf, sc=sc_t, deterministic=False, external_goal=goal_ext, has_external=has_ext, frozen=False)
            active_goal = goal_use
            g_scale = a.goal_steer if a.goal_steer > 0.0 else (1.0 if goal_use is not None else 0.0)
            return net.act(hf, ef, held, pad[:, 0], cache.last_prop, sc_t, goal=goal_use, spatial=cache.last_spatial, goal_scale=g_scale).float()

    def pay(row, i, channel, amount):
        acc[EVENTS[channel]] += amount
        total[i, channel] += amount
        if row >= start[i]:
            life[i, channel] += amount
        if tape is not None:
            tape.pay(row, i, channel, amount)

    def end(i, why):
        jsonl(run / "lives.jsonl", {"body": int(i), "life": int(lid[i]), "start": int(start[i]), "end": int(t), "why": why} | {k: float(v) for k, v in zip(EVENTS, life[i], strict=True)})
        lid[i] += 1
        start[i], life[i] = t, 0

    if a.rt and a.frozen:
        tok = senses.warm(env.frame_hw)
        pad_w = torch.as_tensor(prev_pad, device=dev)
        sc_w = torch.zeros(n, NSC, device=dev)
        fst_w = torch.ones(n, device=dev, dtype=torch.bool)
        lit_w = torch.ones(n, device=dev, dtype=torch.bool)
        psd_w = torch.zeros(n, device=dev, dtype=torch.bool)
        ef_w = torch.zeros(n, EFF * nb, device=dev)
        held_w = torch.zeros(n, device=dev, dtype=torch.long)
        h_w = think_trunk(tok, pad_w, sc_w, fst_w)[0]
        if half and getattr(net, "agency", None) is not None:
            from couch.agent.agency import CausalAgencyRTGraph
            has_att_w = cache.last_spatial_full is not None and cache.last_spatial_full[3] is not None
            agency_cg = CausalAgencyRTGraph(net.agency, n, grid_hw=GRID, device=dev, with_tok=True, with_attn=has_att_w, with_wm_surp=True)
        if half and net.quasimetric is not None and a.goal_steer > 0.0 and hasattr(net.quasimetric, "step_goal_rt"):
            from couch.agent.quasimetric import FrozenGoalRTGraph
            goal_cg = FrozenGoalRTGraph(net.quasimetric, n, n_candidates=1, device=dev, dtype=torch.bfloat16, beta_g=a.goal_steer)
            u_next_zero = torch.zeros(n, net.quasimetric.reach.n_scales, net.quasimetric.reach.d_q, device=dev, dtype=torch.float32)
        ag_w = _run_agency(tok, pad_w, h_w, lit_w, fst_w, psd_w)
        lg_w = think_act(h_w, ef_w, held_w, pad_w, sc_w)
        if a.plan > 0:
            with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                net.plan(h_w, lg_w, th, blk_streak=cache.blk_streak, sc=None if net.search is not None else sc_w,
                         spatial=cache.last_spatial, action_mask=action_mask, plan_scale=a.plan, enable_cg=bool(net.search is not None),
                         held_stick=torch.as_tensor(prev_pad[:, 0], device=dev, dtype=torch.long),
                         goal=active_goal, goal_weight=a.goal_steer if active_goal is not None else None,
                         agency_info=ag_w)
        sample(lg_w, gen, net.floor, net.stick_n)
        cache = Cache(net, n, dev, torch.bfloat16 if half else torch.float32)
        if agency_cg is not None:
            agency_cg.reset_state()
        elif agency_state is not None:
            from couch.agent.agency import AgencyState
            agency_state = AgencyState.zeros(n, net.agency.num_slots, net.agency.d_tok, device=dev)
        prev_h.zero_()
        has_prev_h.zero_()
        if half:
            torch.cuda.synchronize(dev)
    t, t_wall = 0, time.time()
    t_log = t_load = t_save = t_wall
    pol_mt, goal_seen, home_ref = 0, None, 4.0
    frames = env.initial_frames()
    try:
        while not stop(t, time.time() - t_wall):
            first = env.dones()
            first_np = np.asarray(first, bool)
            prev_ev[first_np] = 0.0
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            seen = senses.look(t, frames, first, start)
            tok, lit, sc = seen["tok"], seen["lit"], seen["sc"]
            if tape is not None:
                tape.open(t)
            btn_hist = np.where(prev_forced[:, None], 0.0, (prev_pad[:, 1:1 + nb] > 0).astype(np.float32))
            hist = np.concatenate([hist[:, 1:], btn_hist[:, None, :]], 1)
            blind = np.where(seen["unreadable"], blind + 1, 0)
            stuck = (a.stuck > 0) & (blind >= a.stuck) & ~first_np
            blind[stuck] = 0
            died = np.zeros(n, bool)
            for row, i in seen["deaths"]:
                if row < start[i]:
                    continue
                died[i] = True
                acc["deaths"] += 1
                if tape is not None and tape.end(row, t, i) and row < t:
                    acc["death_charge"] += tape.charge(row, start[i], i)
                end(i, "death")
            ev_tick = np.zeros((n, len(EVENTS)), np.float32)
            for row, i, channel, amount in seen["events"]:
                pay(row, i, channel, amount)
                ev_tick[i, channel] += amount
            for row, i, level in seen["levels"]:
                jsonl(run / "events.jsonl", {"kind": "objective", "tick": int(t), "body": i, "at": row, "held": level, "life": int(lid[i])})
            if archive is not None:
                archive.counter(t, frames, *senses.objective)
            pad_t = torch.as_tensor(prev_pad, device=dev)
            sc_t = torch.as_tensor(sc, device=dev)
            first_t = torch.as_tensor(first, device=dev, dtype=torch.bool)
            lit_t = torch.as_tensor(lit, device=dev, dtype=torch.bool)
            h_now, mem, m_in, read, paused_np = think_trunk(
                tok, pad_t, sc_t, first_t,
                ev_prev=torch.as_tensor(prev_ev, device=dev), died=torch.as_tensor(died, device=dev),
            )
            paused_t = torch.as_tensor(paused_np, device=dev, dtype=torch.bool)
            agency_out = _run_agency(tok, pad_t, h_now, lit_t, first_t, paused_t)
            has_dyn_now = np.zeros(n, dtype=bool)
            if agency_out is not None:
                has_dyn_now = agency_out.has_dynamic_entity.detach().cpu().numpy().astype(bool)
                acc["ag_obs"] += int((agency_out.obstacle_score >= 0.55).sum())
                acc["ag_dyn"] += int(has_dyn_now.sum())
            prev_h.copy_(h_now.detach())
            has_prev_h.copy_(lit_t & ~paused_t)
            goal_ext = has_ext = frontier_arrived = None
            if frontier_mem is not None:
                with torch.no_grad():
                    z_now = net.quasimetric.encode(h_now)
                ev_obj = ev_tick[:, 0].clip(min=0.0) + 0.5 * ev_tick[:, 1].clip(min=0.0)
                asgn_step = disc_step = None
                run_obs = (
                    (t % 4 == 0)
                    or (frontier_mem.size < frontier_mem.cfg.min_nodes_for_quantile)
                    or bool((ev_obj > 0).any())
                )
                if run_obs:
                    with torch.no_grad():
                        pf_raw, pf_std = net.pref_score(h_now)
                        u_pref = torch.sigmoid(pf_raw.float().clamp(-6.0, 6.0))
                        wm_unc = guessed(net, net.roll_init(h_now, spatial=cache.last_spatial)).float().std(dim=-2).mean(-1)
                        unc = wm_unc + 0.5 * pf_std.float()
                    obs_info = frontier_mem.observe(
                        z_now, h_batch=h_now, utility=u_pref, uncertainty=unc, obj_event=ev_obj, sc=sc,
                        valid_mask=lit & ~paused_np, parent_nodes=frontier_state.last_node, frozen=False,
                    )
                    asgn_step = obs_info["assigned"]
                    disc_step = obs_info["discovered_frontier"]
                    ok_asgn = asgn_step >= 0
                    if ok_asgn.any():
                        frontier_state.last_node[ok_asgn] = asgn_step[ok_asgn]
                frontier_state, fr_info = frontier_mem.step_bodies(
                    frontier_state, z_now, first_np, sc_now=sc, died=died,
                    assigned=asgn_step, discovered=disc_step, valid_mask=lit & ~paused_np,
                    rng=frontier_rng, frozen=False,
                )
                frontier_arrived = fr_info["arrived"] | fr_info["explore_mode"]
                goal_ext = frontier_state.goal_z
                has_ext = torch.as_tensor(fr_info["active_goal_mask"], device=dev, dtype=torch.bool)
                acc["fr_arrived"] += int(fr_info["arrived"].sum())
                acc["fr_explore"] += int(fr_info["explore_mode"].sum())
                acc["fr_plateau"] += int(fr_info["plateau"].sum())
            lg = think_act(
                h_now, torch.as_tensor(hist.reshape(n, -1), device=dev),
                torch.as_tensor(np.minimum(since, 255), device=dev), pad_t, sc_t,
                goal_ext=goal_ext, has_ext=has_ext,
            )
            moved = np.ones(n, bool) if prev_tok is None else ((tok.float() - prev_tok.float()).abs().mean((1, 2, 3)) >= STILL_PICTURE).cpu().numpy()
            prev_tok = tok
            off_known = lit & ~paused_np & (read[1] >= 0.5) & (read[2] >= OFF_SIM) if reader is not None else None
            went = ladder.step(read[0], lit & (read[1] < 0.5) & moved & ~paused_np, first, died, off_known=off_known, home=home_ref if reader is not None else None)
            if thompson_head is not None:
                rst_h = torch.as_tensor(first_np | died, device=dev, dtype=torch.bool)
                if rst_h.any():
                    thompson_head[rst_h] = torch.randint(0, thompson_k, (int(rst_h.sum()),), generator=gen, device=dev, dtype=torch.long)
            away = np.where(first_np, 0, np.where(lit & (read[1] < 0.5) & ~paused_np, np.maximum(away - 10, 0), away + 1))
            lost = (a.lost > 0) & (away >= a.lost) & ~first_np & ~stuck
            stuck, away[lost] = stuck | lost, 0
            plan_sw_m = None
            if a.plan > 0:
                plan_m = lit & ~paused_np & ~first_np
                if plan_m.any():
                    use_cg_all = bool(net.search is not None and a.rt and a.frozen and half)
                    if use_cg_all:
                        held_t = torch.as_tensor(prev_pad[:, 0], device=dev, dtype=torch.long)
                        with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                            lg_p, p_info = net.plan(h_now, lg, th, blk_streak=cache.blk_streak, sc=None,
                                                    spatial=cache.last_spatial, action_mask=action_mask, plan_scale=a.plan,
                                                    enable_cg=True, held_stick=held_t,
                                                    goal=active_goal, goal_weight=a.goal_steer if active_goal is not None else None,
                                                    agency_info=agency_out)
                        pm_t = torch.as_tensor(plan_m, device=dev, dtype=torch.bool)
                        lg = lg.clone()
                        lg[:, :net.na] = torch.where(pm_t[:, None], lg_p[:, :net.na].to(lg.dtype), lg[:, :net.na])
                        if "need_sw" in p_info:
                            need_sw = pm_t & p_info["need_sw"]
                        else:
                            since_t = torch.as_tensor(since, device=dev)
                            haz = p_info.get("haz_pi")
                            need_sw = pm_t & (((p_info["kl_shift"] > 0.45) & (since_t >= 6)) | ((haz > 0.12) if haz is not None else False))
                        if need_sw.any():
                            lg[need_sw, net.na] += 1.8
                            plan_sw_m = need_sw.cpu().numpy()
                        acc["wm_plan"] += int(need_sw.sum())
                    else:
                        idx_p = torch.as_tensor(np.flatnonzero(plan_m), device=dev, dtype=torch.long)
                        held_p = torch.as_tensor(prev_pad[plan_m, 0], device=dev, dtype=torch.long)
                        sc_p = None if net.search is not None else torch.as_tensor(sc[plan_m], device=dev)
                        sp_p = None if cache.last_spatial is None else (
                            cache.last_spatial[0][idx_p],
                            None if cache.last_spatial[1] is None else cache.last_spatial[1][idx_p],
                        )
                        goal_p = None if active_goal is None else active_goal[idx_p]
                        agency_p = None if agency_out is None else {
                            "blocked_dir": agency_out.blocked_dir[idx_p],
                            "obstacle_score": agency_out.obstacle_score[idx_p],
                        }
                        head_p = None if thompson_head is None else thompson_head[idx_p]
                        g_scale = float(a.gumbel_scale) if float(getattr(a, "gumbel_scale", 0.0)) > 0.0 else None
                        with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                            lg_p, p_info = net.plan(h_now[idx_p], lg[idx_p], th, blk_streak=cache.blk_streak[idx_p],
                                                    w_v=0.6 * a.plan, w_haz=8.0 * a.plan, sc=sc_p,
                                                    spatial=sp_p, action_mask=action_mask, plan_scale=a.plan,
                                                    held_stick=held_p, goal=goal_p,
                                                    goal_weight=a.goal_steer if goal_p is not None else None,
                                                    agency_info=agency_p,
                                                    head_idx=head_p, gumbel_scale=g_scale,
                                                    gen=gen if g_scale is not None else None)
                        lg = lg.clone()
                        lg[idx_p, :net.na] = lg_p[:, :net.na].to(lg.dtype)
                        if "need_sw" in p_info:
                            need_sw = p_info["need_sw"]
                        else:
                            since_p = torch.as_tensor(since[plan_m], device=dev)
                            haz = p_info.get("haz_pi")
                            need_sw = ((p_info["kl_shift"] > 0.45) & (since_p >= 6)) | ((haz > 0.12) if haz is not None else False)
                        if need_sw.any():
                            hit = idx_p[need_sw]
                            lg[hit, net.na] += 1.8
                            plan_sw_m = np.zeros(n, bool)
                            plan_sw_m[hit.cpu().numpy()] = True
                        acc["wm_plan"] += int(need_sw.sum())
            if hot is not None:
                lg = tempered(lg, torch.as_tensor(hot[ladder.at], device=dev, dtype=lg.dtype), mask=action_mask, stick_n=net.stick_n, stick_scale=0.5)
            if a.calm != 1.0:
                lg = tempered(lg, torch.full((n,), a.calm, device=dev, dtype=lg.dtype), stick_n=net.stick_n, stick_scale=1.0)
            if hints is not None:
                h_bias, h_hit = hints.guide(tok, hint_mask & lit & ~paused_np)
                lg = lg + h_bias.to(lg.dtype)
                acc["hint_hits"] += int(h_hit.sum())
            acc["went"] += float(went.sum())
            acc["paused"] += int(paused_np.sum())
            pa, sw = sample(lg, gen, net.floor, net.stick_n)
            fresh, pa = sw.cpu().numpy(), pa.cpu().numpy()
            hp = np.where(fresh[:, None], pa, prev_pad).astype(np.uint8)
            mu_play = probs(lg, net.floor, net.stick_n).cpu().numpy()
            if plan_sw_m is not None:
                mu_play[plan_sw_m, net.na] = PLAN_SW
            if explorer is not None:
                fr_mask = (hot_rare[ladder.at] >= 1.70) if hot_rare is not None else None
                hp, fresh, mu_play, exp_info = explorer.step(
                    h_now, prev_pad, hp, fresh, mu_play, first_np, lit, paused=paused_np,
                    agency_info=agency_out, frontier_arrived=frontier_arrived, frontier_mask=fr_mask,
                )
                acc["ep_bursts"] += int(exp_info["active"].sum())
                acc["ep_btn_bursts"] += int(exp_info["btn_active"].sum())
                if "detour_active" in exp_info:
                    acc["ep_detours"] += int(exp_info["detour_active"].sum())
                if "entity_probe_active" in exp_info:
                    acc["ep_entity_probes"] += int(exp_info["entity_probe_active"].sum())
            opt = np.zeros(n, np.int8)
            if trials is not None and trials.moves:
                hp, fresh, mu_play, opt = trials.step(lit & ~paused_np & ~first_np & ~stuck, ladder.at, prev_pad, hp, fresh, mu_play, net.na, DRAWN, HELD)
                acc["trials"] += int((opt > 0).sum())
            s_mu_f = mu_play[:, net.na]
            prev_forced = ((np.abs(s_mu_f - DRAWN) < 1e-3) | (np.abs(s_mu_f - HELD) < 1e-3)) & (opt == 0)
            held, since = np.minimum(since, 255).astype(np.uint8), np.where(fresh, 1, since + 1)
            if stuck.any():
                env.restart(stuck)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "body": int(i), "tick": int(t), "why": "off the way" if lost[i] else "lives unreadable"})
            shown = frames.copy() if archive is not None and t % archive.stride == 0 else None
            env.send(hp)
            for row, i, channel, amount in senses.late(t):
                pay(row, i, channel, amount)
                ev_tick[i, channel] += amount
            prev_ev = ev_tick
            sent = env.submitted_sequences() if a.rt and tape is not None else None
            frames = env.recv()
            applied = env.executed_actions().astype(np.uint8) if a.rt else hp
            received = ~env.dones() & ~stuck
            if a.rt:
                received &= env.live() & ~env.late_actions()
                lat = env.latency_ms()
                delays.update(np.rint(lat[np.isfinite(lat)] * 10).astype(np.int64))
            if tape is not None:
                if sent is not None:
                    received &= (sent >= 0) & (env.applied_sequences() == sent) & (applied == hp).all(1)
                tape.fill(t, tok.cpu().numpy(), applied, mu_play.astype(np.float16), m_in.half().cpu().numpy(), sc, first_np, lit, fresh & received,
                          lid.astype(np.int32), held, received, senses.settled(t, tape.oldest, start), went, ladder.at.astype(np.int8), ladder.top.astype(np.int8), opt)
            if shown is not None:
                archive.add(t, shown, applied, first)
            judge.add(t, env.telem())
            prev_pad = applied
            acc["ticks"] += n
            acc["fresh"] += int(fresh.sum())
            t += 1
            now = time.time()
            source = pool if pool is not None else Path(a.reader_from) if a.reader_from else None
            if source is not None and now - t_load >= a.pub_every:
                t_load = now
                if reader is not None and reader.scan():
                    ladder.reset()
                    jsonl(run / "events.jsonl", {"kind": "ladder", "tick": int(t), "goal": reader.goal[0] if reader.goal else None, "places": len(reader.goal[1]) if reader.goal else 0, "by": "the store"})
                if hints is not None:
                    hints.scan(goal=reader.goal[0] if reader is not None and reader.goal else None)
                f = source / "policy.pt"
                if f.exists() and f.stat().st_mtime_ns != pol_mt:
                    try:
                        modified = f.stat().st_mtime_ns
                        got = torch.load(f, map_location=dev, weights_only=False)
                        if pool is not None:
                            net.load_state_dict(got["net"], strict=False)
                            if getattr(net, "search", None) is not None and hasattr(net.search, "invalidate"):
                                net.search.invalidate()
                            new_up = got["updates"]
                            if frontier_mem is not None and new_up != pol_up:
                                frontier_mem.refresh_embeddings(frontier_state)
                            pol_up = new_up
                        else:
                            net.load_state_dict({k: v for k, v in got["net"].items() if k.startswith("where.")}, strict=False)
                        pol_mt = modified
                        if got.get("readable"):
                            readable[:] = False
                            readable[[k for k in got["readable"] if 0 < k < PLACES]] = True
                        if got.get("home") is not None:
                            home_ref = float(got["home"])
                        if got.get("seen") is not None:
                            if a.bold > 1:
                                hot = heat(got["seen"], a.bold)
                            if ep_mode == 3:
                                hot_rare = heat(got["seen"], 2.0)
                        if trials is not None and got.get("trials") is not None:
                            trials.table = got["trials"]
                        if got.get("ladder") is not None and got["ladder"] != goal_seen:
                            if goal_seen is not None:
                                ladder.reset()
                                jsonl(run / "events.jsonl", {"kind": "ladder", "tick": int(t), "goal": got["ladder"][0], "places": len(got["ladder"][1])})
                            goal_seen = got["ladder"]
                    except Exception as error:
                        print(json.dumps({"policy_load_failed": repr(error)}), flush=True)
            if a.lineage and now - t_save >= 900:
                t_save = now
                print(json.dumps({"t": t, "lineage_objectives": saves.merge()}), flush=True)
            if now - t_log >= a.log_every:
                row = {"tick": t, "minutes": round((now - t_wall) / 60, 2), "body_hours": round(t * n / 36000, 3), "steps_per_s": round(acc["ticks"] / (now - t_log), 1), "updates": pol_up,
                       "deaths": acc["deaths"], "decisions": acc["fresh"], "went": acc["went"], "paused": acc["paused"], "hint_hits": acc["hint_hits"],
                       "wm_plan": acc["wm_plan"], "trials": acc["trials"], "ep_bursts": acc["ep_bursts"], "ep_btn_bursts": acc["ep_btn_bursts"],
                       "ep_detours": acc["ep_detours"], "ep_entity_probes": acc["ep_entity_probes"],
                       "ag_obs": acc["ag_obs"], "ag_dyn": acc["ag_dyn"],
                       "plan_explore": int(thompson_head is not None),
                       "fr_size": frontier_mem.size if frontier_mem is not None else 0, "fr_arrived": acc["fr_arrived"], "fr_explore": acc["fr_explore"], "fr_plateau": acc["fr_plateau"],
                       "furthest": np.bincount(ladder.top, minlength=1).tolist()} | {k: round(acc[k], 2) for k in EVENTS}
                if a.rt and delays:
                    ms = np.array(sorted(delays), np.int64)
                    cum = np.cumsum([delays[k] for k in ms])
                    row["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95))}
                jsonl(run / "log.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, t_log = collections.Counter(), now
    finally:
        judge.flush()
        if archive is not None:
            archive.close()
        if a.lineage:
            try:
                print(json.dumps({"lineage_objectives": saves.merge()}), flush=True)
            except Exception as error:
                print(json.dumps({"save_failed": repr(error)}), flush=True)
        out = {"ticks": t, "body_hours": round(t * n / 36000, 4), "wall_seconds": round(time.time() - t_wall, 2), "events": {k: total[:, j].tolist() for j, k in enumerate(EVENTS)},
               "weights": weights, "senses": senses.identity, "checkpoint": str(Path(a.ckpt).resolve()) if a.ckpt else None, "frozen": bool(a.frozen), "starting_saves": starts}
        if senses.pending():
            out["unconfirmed_objectives"] = senses.pending()
        if tape is not None:
            out["tape"] = tape.path
            tape.meta["closed"] = True
            tape.write_meta()
        if a.rt:
            out["latency_samples"] = sum(delays.values())
            out["rt"] = env.deadline_stats()
        if delays:
            ms = np.array(sorted(delays), np.int64)
            cum = np.cumsum([delays[k] for k in ms])
            out["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95), ("p99", .99))}
        env.close()
        json.dump(out, open(run / "meta.json", "w"), indent=1)


class Loader:
    def __init__(self, tapes, kept, front, rng, B, T, P, workers=16, replay=(), share=0.0, seen=None, rare=0.0, choices=16, prio_frac=0.25, paid=None):
        self.tapes, self.kept, self.front, self.rng, self.size, self.stop = tapes, kept, front, rng, (B, T, P), False
        self.paid = paid
        self.replay, self.share, self.seen, self.rare, self.choices = list(replay), share, seen, rare, choices
        self.prio_frac = float(prio_frac)
        from couch.agent.pref import ReplayPriorityScorer
        self.prio_scorer = ReplayPriorityScorer()
        self.prio_bank = collections.deque(maxlen=2048)
        self._prio_lock = threading.Lock()
        self._last_picks = []
        self.pool, self.q = ThreadPoolExecutor(workers), queue.Queue(2)
        threading.Thread(target=self.run, daemon=True).start()

    def record_priorities(self, picks, td_err, pref_std=None, wm_std=None):
        if not picks:
            return
        td = np.asarray(td_err, dtype=np.float32)
        ps = None if pref_std is None else np.asarray(pref_std, dtype=np.float32)
        ws = None if wm_std is None else np.asarray(wm_std, dtype=np.float32)
        with self._prio_lock:
            for i, meta in enumerate(picks):
                if meta is None or i >= len(td):
                    continue
                tp, b, s = meta
                self.prio_bank.append((tp, b, s, float(td[i]), 0.0 if ps is None else float(ps[i]), 0.0 if ws is None else float(ws[i])))

    def _pick_prioritized(self, n):
        B, T, P = self.size
        with self._prio_lock:
            if len(self.prio_bank) < 32:
                return []
            items = list(self.prio_bank)
        valid = [it for it in items if it[0].live(it[2] - P) and it[2] + T + 1 <= int(it[0].ready()[it[1]])]
        if len(valid) < max(n, 8):
            return []
        td = np.array([it[3] for it in valid], dtype=np.float64)
        ps = np.array([it[4] for it in valid], dtype=np.float64)
        ws = np.array([it[5] for it in valid], dtype=np.float64)
        p_win, _, _ = self.prio_scorer.score_windows(td, pref_std=ps if ps.max() > 0 else None, wm_std=ws if ws.max() > 0 else None)
        idx = self.rng.choice(len(valid), size=min(n, len(valid)), replace=False, p=p_win)
        return [(valid[int(i)][0], valid[int(i)][1], valid[int(i)][2]) for i in idx]

    def batch(self):
        B, T, P = self.size
        live = [tp for tp in list(self.tapes.values()) if tp is not None]
        fronts = self.front.ready()
        k, f = min(len(self.kept), B // 8), min(len(fronts), B // 8)
        r = min(int(round(B * self.share)), B - k - f - 1) if self.replay else 0
        n_live = B - k - f - r
        prio_picks = self._pick_prioritized(max(1, int(round(n_live * getattr(self, "prio_frac", 0.0))))) if (live and getattr(self, "prio_frac", 0.0) > 0 and n_live > 1 and hasattr(self, "prio_bank")) else []
        paid_picks = self.paid(max(1, n_live // 6), T, P) if (self.paid is not None and live and n_live > 2) else []
        n_rem = n_live - len(prio_picks) - len(paid_picks)
        picks = (self.pick(live, n_rem) if n_rem > 0 else []) if live else None
        if picks is not None:
            picks = list(picks) + prio_picks + paid_picks
        old = self.pick(self.replay, r) if r > 0 else []
        if picks is None or old is None:
            return None
        odds = None
        if f and self.rare > 0 and self.seen is not None and self.seen.sum() > 0:
            pls = np.clip([self.front.place(x) for x in fronts], 0, len(self.seen) - 1)
            cnts = np.bincount(pls, minlength=len(self.seen)).astype(np.float64)
            w = ((self.seen / self.seen.sum() + 0.002) ** -self.rare)[pls] / np.maximum(cnts[pls], 1.0)
            odds = w / w.sum()
        wins = list(self.pool.map(lambda p: read_window(*p, T, P), picks)) + [self.kept.window(self.rng, T, P) for _ in range(k)] + [self.front.window(self.rng, T, P, fronts, odds) for _ in range(f)]
        olds = list(self.pool.map(lambda p: read_window(*p, T, P), old))
        self._last_picks = list(picks) + [None] * (k + f) + list(old)
        return stack_windows([w | {"rp": np.bool_(False), "clip": np.bool_(i >= len(picks))} for i, w in enumerate(wins)] +
                             [w | {"rp": np.bool_(True), "clip": np.bool_(False)} for w in olds])

    def pick(self, tapes, n):
        B, T, P = self.size
        if self.rare <= 0 or self.seen is None or self.seen.sum() <= 0:
            return pick_windows(tapes, self.rng, n, T, P)
        cand = pick_windows(tapes, self.rng, n * self.choices, T, P)
        if cand is None:
            return None
        share = (self.seen / self.seen.sum() + 0.002) ** -self.rare
        w = np.array([share[np.clip(np.asarray(tp.read("rung", np.arange(s, s + T) % tp.c, b), np.int64), 0, len(share) - 1)].mean() for tp, b, s in cand])
        return [cand[i] for i in self.rng.choice(len(cand), size=n, replace=False, p=w / w.sum())]

    def run(self):
        while not self.stop:
            try:
                batch = self.batch()
                meta = list(self._last_picks) if batch is not None else None
            except Exception as error:
                if self.stop:
                    return
                print(json.dumps({"loader_batch_failed": repr(error)[:300]}), file=sys.stderr, flush=True)
                time.sleep(1)
                continue
            if batch is None:
                time.sleep(0.5)
            while batch is not None and not self.stop:
                try:
                    self.q.put((batch, meta), timeout=0.5)
                    batch = None
                except queue.Full:
                    pass

    def get(self, with_meta=False):
        try:
            item = self.q.get(timeout=2.0)
            return item if with_meta else item[0]
        except queue.Empty:
            return (None, None) if with_meta else None

    def close(self):
        self.stop = True
        self.pool.shutdown(wait=False)


def learn(a):
    dev = torch.device(a.device)
    half = dev.type == "cuda"
    if half:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    run, pool = Path(a.run), Path(a.pool)
    run.mkdir(parents=True, exist_ok=True)
    pool.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    game = adapter.game(a.game)
    stick_n = int(getattr(game, "STICK", STICK))
    nb = len(game.BUTTONS)
    action_mask = getattr(game, "ACTION_MASK", None)
    net, s0, fresh = start_net(a, dev, stick_n=stick_n, n_buttons=nb)
    prices = prices_of(a)
    net.train()
    named = dict(net.named_parameters())
    groups = [[p for name, p in named.items() if name.startswith(pre)] for pre in GROUPS]
    if sum(map(len, groups)) != len(named):
        missing = [k for k in named if not any(k.startswith(pre) for pre in GROUPS)]
        raise SystemExit(f"weights belong to no learning group: {missing}")
    mu_scale = 384.0 / net.d
    rates = (a.lr * mu_scale, a.pi_lr * mu_scale, a.v_lr * mu_scale, a.v_lr * mu_scale, a.dual_lr)
    wds = (a.wd, a.wd, a.wd, a.wd, 0.0)
    init_params = make_init_params(net, saved=s0)
    opt = L2InitAdamW([{"params": g, "lr": lr, "l2_wd": wd} for g, lr, wd in zip(groups, rates, wds, strict=True)], eps=1e-6, weight_decay=a.wd, init_params=init_params)
    resumed = 0
    if "opt" in s0 and not a.fresh_opt:
        try:
            resumed = carry_opt(s0["opt"], opt, net=net if fresh else None, old_keys=set(s0["net"]) if fresh else None)
        except ValueError as why:
            if not fresh:
                raise SystemExit(f"{why}: the optimizer would start cold (say --fresh-opt 1 to allow it)") from why
    th, rng = TwoHot().to(dev), np.random.default_rng([a.seed, 29])
    P, T, B = a.burn, a.T, a.bs
    loaded = (load_net(a.ref, dev)[0] if a.ref else copy.deepcopy(net)).eval()
    loaded.mem.flatten_parameters()
    ema = copy.deepcopy(net).eval()
    ema.mem.flatten_parameters()
    kept = Kept(pool / "kept", stick_n=net.stick_n, n_buttons=net.nb, n_sc=net.n_sc)
    places = Places(pool / "places")
    front = Kept(pool / "front", sure=True, stick_n=net.stick_n, n_buttons=net.nb, n_sc=net.n_sc)
    prefs = Prefs(pool / "prefs")
    self_prefs_pool = []
    reader = Reader(pool / "places", dev) if a.lookup else None
    stepped = np.asarray(np.zeros(256) if s0.get("stepped") is None else s0["stepped"], np.int64).copy()
    fronts = np.zeros(256, np.int64)
    seen = np.asarray(np.zeros(PLACES) if s0.get("seen") is None else s0["seen"], np.float64).copy()
    if len(seen) < PLACES:
        seen = np.pad(seen, (0, PLACES - len(seen)))
    tapes, cursors = {}, ({} if a.clear_cursors else {k: np.asarray(v) for k, v in (s0.get("cursors") or {}).items()})
    moves = [m["name"] for m in game_config(a.game).get("moves", [])]
    ledger, tried, bank = Ledger(PLACES, len(moves), s0.get("ledger") if s0.get("moves") == moves else None), {}, collections.deque(maxlen=4096)
    hint = np.zeros((PLACES, len(moves)))

    def paid(k, T, P):
        z, out = arm_z(ledger.table()), []
        for _ in range(4 * k):
            if len(out) >= k or not bank:
                break
            tp, b, at, p, m = bank[int(rng.integers(len(bank)))]
            s = at - int(rng.integers(8, T - HORIZON - 16))
            if z[p, m] > SURE and tp.live(s - P) and s + T + 1 <= int(tp.ready()[b]):
                out.append((tp, b, s))
        return out
    replay = [Tape(p) for p in a.replay]
    for tp in replay:
        if not tp.native or tp.tok.shape[2:] != (*GRID, K) or tp.pad.shape[2:] != (1 + net.nb,) or tp.c < P + T + 130:
            raise SystemExit(f"{tp.path}: not a tape of this network's play that a window fits in")
    rows, budget, updates, base = int(s0.get("rows") or 0), float(s0.get("budget") or 0.0), 0, int(s0.get("updates", s0.get("rl_updates", 0)) or 0)
    home = s0.get("home")
    json.dump(vars(a) | {"prices": prices, "resumed_optimizer": resumed, "newly_initialised": fresh, "weights": weights_hash({k: v for k, v in net.state_dict().items() if k not in fresh})[:12]}, open(run / "config.json", "w"), indent=1)

    def scan():
        nonlocal rows, budget, home
        before = places.goal
        places.scan()
        prefs.scan(goal=places.goal[0] if places.goal else None)
        if reader is not None:
            reader.scan()
        if before is not None and places.goal is not None and places.goal != before:
            aim = json.load(open(pool / "places" / "goal.json"))
            again = follow(net, stepped, before, places.goal, aim, seen)
            was = aim.get("was") if again else None
            home = None if home is None or was is None else home + (was.index(int(round(home))) - int(round(home)) if int(round(home)) in was[1:] else 0)
            fronts[:] = 0
            jsonl(run / "learn.jsonl", {"goal_changed": places.goal[0], "places": list(places.goal[1]), "renumbered": again})
        for m in sorted(pool.glob("*/meta.json")):
            name = m.parent.name
            if name not in tapes:
                try:
                    tp = Tape(m.parent)
                    if tp.tok.shape[2:] != (*GRID, K) or tp.pad.shape[2:] != (1 + net.nb,) or tp.c < P + T + 130:
                        raise ValueError(f"{m.parent}: other frame tokens or pad, or a ring too short for a window")
                    tapes[name] = tp
                    cursors.setdefault(tp.key, np.full(tp.n, tp.oldest, np.int64))
                except (ValueError, OSError, KeyError) as error:
                    tapes[name] = None
                    jsonl(run / "learn.jsonl", {"skipped_tape": name, "why": str(error)})
            tp = tapes[name]
            if tp is None:
                continue
            if not tp.meta.get("closed"):
                with m.open() as stream:
                    tp.meta["closed"] = json.load(stream)["meta"].get("closed", False)
            hi, lo = tp.ready(), np.maximum(cursors[tp.key], tp.oldest)
            new = int(np.maximum(0, hi - lo).sum())
            rows, budget = rows + new, budget + a.ratio * new
            for b in np.flatnonzero(hi > lo):
                r = np.arange(lo[b], hi[b])
                for at in r[np.asarray(tp.read("ev", r % tp.c, b))[:, 0] > 0]:
                    if kept.offer(tp, int(b), int(at), P + 4 * T):
                        jsonl(run / "learn.jsonl", {"kept_objective": name, "body": int(b), "at": int(at)})
                both = np.asarray(tp.read("rung", np.r_[r[0] - 1, r] % tp.c, b), np.int64)
                if r[0] <= tp.oldest:
                    both[0] = both[1]
                rung = both[1:]
                np.add.at(seen, np.clip(rung, 0, PLACES - 1), 1.0)
                for at in r[np.diff(both) > 0]:
                    k = int(rung[at - r[0]])
                    stepped[k] += 1
                    if a.front and time.time() - t0 >= a.front_wait * 60 and fronts[k] < a.front_cap and stepped[k] * a.front <= stepped.max() and front.offer(tp, int(b), int(at), P + 4 * T):
                        fronts[k] += 1
                        jsonl(run / "learn.jsonl", {"kept_front": name, "body": int(b), "at": int(at), "place": k, "file": f"{tp.key}-{int(b)}-{int(at)}.npz"})
            cursors[tp.key] = np.maximum(hi, cursors[tp.key])
            if moves:
                seen_to = tried.setdefault(tp.key, np.full(tp.n, tp.oldest, np.int64))
                for b in range(tp.n):
                    seen_to[b], won = ledger.scan(tp, max(int(seen_to[b]), tp.oldest), int(hi[b]), b)
                    bank.extend((tp, b, at, p, m) for at, p, m in won)
        f_tries = pool / "places" / "tries.json"
        if moves and f_tries.exists():
            try:
                asked = json.load(open(f_tries))
                hint[:] = 0.0
                if places.goal is not None and asked.get("goal") == places.goal[0] and tuple(asked.get("ladder", ())) == tuple(places.goal[1]):
                    for row in asked["tries"]:
                        for name in row["moves"]:
                            if name in moves and 0 < int(row["place"]) < PLACES:
                                hint[int(row["place"]), moves.index(name)] = 1.0
            except (OSError, ValueError, KeyError):
                pass
        if net.pref_ens is not None:
            avail_tapes = [tp for tp in list(tapes.values()) + list(replay) if tp is not None and tp.t - tp.oldest > 24]
            if avail_tapes:
                from couch.agent.pref import SelfOutcomePairs
                sp_span = min(60, max(16, T // 3))
                sp_gen = SelfOutcomePairs(span=sp_span, stride=max(10, sp_span // 2), seed=a.seed + updates)
                new_sp, _ = sp_gen.generate_pairs(avail_tapes, n_pairs=96, max_per_tape=160, reader=reader, rng=rng)
                if new_sp:
                    # Universal H6 visual-context guard for prog_vs_passive: prevent easy early-stage
                    # went>0 clips (e.g. safe foyer/corridor) from beating unrelated deeper-stage passive clips.
                    filtered_sp = []
                    for sp_item in new_sp:
                        if sp_item.get("source") == "self:prog_vs_passive":
                            ea = Reader.see(torch.as_tensor(sp_item["tok_a"][:1]))
                            eb = Reader.see(torch.as_tensor(sp_item["tok_b"][:1]))
                            if float((ea * eb).sum()) < 0.45:
                                continue
                        filtered_sp.append(sp_item)
                    # Avoid overfitting on a tiny filtered pool: require >=16 diverse pairs (always keep genuine objective wins)
                    if len(filtered_sp) >= 16:
                        self_prefs_pool[:] = filtered_sp
                    else:
                        self_prefs_pool[:] = [sp_item for sp_item in filtered_sp if sp_item.get("source") == "self:obj_vs_other"]

    def state():
        out_st = {"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": base + updates, "opt": opt.state_dict(), "prices": prices, "rows": rows,
                  "budget": budget, "cursors": cursors, "learner_wall_seconds": s0.get("learner_wall_seconds", 0.0) + time.time() - t0, "stepped": stepped, "seen": seen, "ladder": places.goal, "home": home,
                  "ledger": ledger.s, "moves": moves}
        if net.cfg.get("init_seed") is None:
            out_st["init_params"] = {k: opt.init_params[p].detach().cpu() for k, p in named.items() if p in opt.init_params}
        return out_st

    def told():
        t = ledger.table()
        flagged = hint.any(1, keepdims=True)
        before = np.where(hint > 0, t["sd"][:, None], np.where(flagged, -t["mean0"][:, None], -t["sd"][:, None]))
        return {"n": t["n"] + PRIOR, "gain": (t["n"] * t["gain"] + PRIOR * before) / (t["n"] + PRIOR), "sd": t["sd"]}

    def pub():
        publish({"net": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "updates": base + updates, "cfg": net.cfg, "ladder": places.goal,
                 "readable": [int(k) for k in np.flatnonzero(places.files >= NAMED)], "seen": seen.tolist(), "home": home, "trials": told() if moves else None}, pool / "policy.pt")

    t0 = t_pub = t_log = t_keep = time.time()
    if s0.get("ladder") is not None:
        places.goal = (s0["ladder"][0], tuple(s0["ladder"][1]))
    pub()
    scan()
    t_scan = time.time()
    loader = Loader(tapes, kept, front, rng, B, T, P, replay=replay, share=a.replay_share, seen=seen, rare=a.rare, paid=paid if moves else None)
    acc, acc_n, cnt = collections.Counter(), collections.Counter(), 0
    try:
        while not (run / "STOP").exists() and not (a.minutes and time.time() - t0 >= a.minutes * 60) and not (a.updates and updates >= a.updates):
            if time.time() - t_scan >= 20:
                scan()
                t_scan = time.time()
            live = [tp for tp in tapes.values() if tp is not None]
            bt, bt_meta = loader.get(with_meta=True) if budget >= B * T else (None, None)
            if bt is not None:
                bt = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in bt.items()}
                with torch.autocast(dev.type, enabled=False):
                    soft_r, off_r, sim_r, paused = reads(net, bt, torch.as_tensor(places.files >= NAMED), reader, return_paused=True, return_sim=True)
                with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                    ref_lg = own_logits(loaded, bt, P)
                    ref_odds = probs(ref_lg, loaded.floor, loaded.stick_n)
                    ema_lg = own_logits(ema, bt, P)
                    with torch.no_grad():
                        m = bt["mu"][:, P:P + T].float()
                        tick = torch.isfinite(m).all(-1) & (m[..., :net.stick_n].sum(-1) > 0) & bt["fresh"][:, P:P + T]
                        kl_w_win = (kl_pp(m.nan_to_num(0.5), ref_odds.float(), net.stick_n) * tick).sum(1) / tick.sum(1).clamp(min=1)
                        cap_win = torch.where(bt["rp"], torch.full_like(kl_w_win, a.far_kl), torch.full_like(kl_w_win, max(a.far_kl, 4.0)))
                        far = (kl_w_win > cap_win) & ~bt["clip"]
                        bt["pg"], bt["rp"] = bt["pg"] & ~far, bt["rp"] | far
                        acc["far_windows"] += float(far.sum())
                        acc_n["far_windows"] += 1
                    if not bt["pg"].all():
                        odds = bt["mu"][:, P:P + T].clone()
                        odds[~bt["pg"]] = ref_odds[~bt["pg"]].to(odds.dtype)
                        bt["mu"][:, P:P + T] = torch.where((bt["pg"] | bt["rp"])[:, None, None], bt["mu"][:, P:P + T], odds)
                    h, views, prop, sp = unroll(net, bt, P, views=True, return_prop=True, return_spatial=True)
                    taped = bt["went"][:, P + 1:].float()
                    bt["went"], born = repaid(bt, soft_r, off_r, home, paused=paused, sim=sim_r if reader is not None else None)
                    home = float(np.mean(born)) if born and home is None else home if not born else home + 0.02 * len(born) * (float(np.mean(born)) - home)
                    acc["went_taped"] += float(taped.mean()) * 600
                    acc_n["went_taped"] += 1
                    rep_w = bt["went"][:, P + 1:].float()
                    # Fix #6a: filter outliers on BOTH taped and repaid before correlation!
                    steps = ~bt["cut"][:, P + 1:] & (taped.abs() <= 0.0501) & (rep_w.abs() <= 0.0501)
                    if int(steps.sum()) > 2:
                        corr = torch.corrcoef(torch.stack([taped[steps], rep_w[steps]]))[0, 1].nan_to_num(0.0)
                        acc["went_same"] += float(corr)
                        acc_n["went_same"] += 1
                    acc["home"] += home or 0.0
                    acc_n["home"] += 1
                    eff_prices = dict(prices)
                    pref_gate = 0.65 if net.pref_ens is not None else 0.75
                    if eff_prices.get("pref", 0.0) > 0 and (len(prefs) < 16 or prefs.val_acc < pref_gate):
                        eff_prices["pref"] = 0.0
                    if getattr(a, "rl_v7", 1):
                        l_rl, st_rl, q_out = rl_loss_v7(
                            net, th, bt, h, P, eff_prices, a.lam, a.h_v, a.h_pi,
                            paused=paused, prop=prop, spatial=sp, ema_lg=ema_lg, ref_lg=ref_lg,
                            action_mask=action_mask, spo_eps=a.spo_eps, btn_rest_min=a.btn_rest_min, return_q=True,
                        )
                    else:
                        l_rl, st_rl, q_out = rl_loss_v6(net, th, bt, h, P, eff_prices, a.lam, a.h_v, a.h_pi,
                                                        paused=paused, prop=prop, spatial=sp, ema_lg=ema_lg, ref_lg=ref_lg, return_q=True)
                    if getattr(a, "pi_distill", 0.0) > 0 and net.search is not None:
                        l_dist, st_dist = pi_distill_loss(
                            net, th, h, q_out["lg"], bt, P,
                            valid_mask=q_out["valid"] & q_out["f"], spatial=sp,
                            action_mask=action_mask, snr_min=a.distill_snr, weight=0.5 * a.pi_distill,
                        )
                    else:
                        l_dist, st_dist = 0.0, {}
                    if getattr(a, "dream_v7", 0.0) > 0:
                        l_drm, st_drm = dream_loss_v7(
                            net, th, h, bt, P, q_out, ema_lg=ema_lg, spatial=sp,
                            action_mask=action_mask, n_roots=a.dream_roots, n_branches=a.dream_branches,
                            spo_eps=a.spo_eps, weight=0.08 * a.dream_v7,
                        )
                    else:
                        l_drm, st_drm = 0.0, {}
                    l_f, st, wm_std_win = forecast_loss(net, h, bt, P, views=views, paused=paused, prop=prop,
                                                        r_streams=q_out["r_streams"], v_scalar=q_out["v_scalar"], spatial=sp, return_wm_std=True)
                    l_qm, st_qm = quasimetric_loss(net, h, bt, P, lg=q_out["lg"], adv=q_out.get("adv_eff")) if net.quasimetric is not None else (0.0, {})
                    l_ag, st_ag = agency_loss(net, h, bt, P, paused=paused, spatial=sp) if getattr(net, "agency", None) is not None else (0.0, {})
                    lb = places.batch(rng, a.place_bs) if (getattr(net, "where", None) is not None and not a.lookup) else None
                    l_w, st_w = where_loss(net, {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in lb.items()}) if lb is not None else (0.0, {})
                    pb = prefs.batch(rng, 6)
                    if pb is not None:
                        pb_t = {k: (v if k == "names" else torch.as_tensor(v).to(dev, non_blocking=True)) for k, v in pb.items()}
                        l_pf, st_pf = pref_loss(net, pb_t)
                    else:
                        l_pf, st_pf = 0.0, {}
                    if net.pref_ens is not None:
                        sb_f = front.stage_pair_batch(rng, n=6)
                        if sb_f is not None:
                            sb_ft = {k: (v if k == "names" else torch.as_tensor(v).to(dev, non_blocking=True)) for k, v in sb_f.items()}
                            l_st_pf, st_st_pf = pref_loss(net, sb_ft, tail_only=True)
                            l_pf = l_pf + l_st_pf
                            st_pf["stage_pref_acc"] = st_st_pf["pref_acc"]
                        l_way_pf, st_way_pf = way_anchor_pref_loss(net, h, bt, P, soft_r, off_r, paused=paused)
                        if st_way_pf:
                            l_pf = l_pf + 0.5 * l_way_pf
                            st_pf |= st_way_pf
                        has_teacher_prefs = len(prefs) >= 32 or sb_f is not None
                        if self_prefs_pool:
                            pool_use = [p for p in self_prefs_pool if p.get("source") == "self:obj_vs_other"] if has_teacher_prefs else self_prefs_pool
                            if pool_use:
                                sp_idx = rng.integers(len(pool_use), size=min(4, len(pool_use)))
                                sp_picks = [pool_use[int(ii)] for ii in sp_idx]
                                L_sp = min(min(len(p["tok_a"]) for p in sp_picks), min(len(p["tok_b"]) for p in sp_picks))
                                sp_b = {k: torch.as_tensor(np.stack([p[k][-L_sp:] for p in sp_picks])).to(dev, non_blocking=True)
                                        for k in ("tok_a", "pad_a", "sc_a", "first_a", "tok_b", "pad_b", "sc_b", "first_b")}
                                sp_b["y"] = torch.as_tensor(np.array([p["y"] for p in sp_picks], np.float32)).to(dev, non_blocking=True)
                                sp_b["names"] = [p.get("name", f"sp-{ii}") for ii, p in enumerate(sp_picks)]
                                l_sp_pf, st_sp_pf = pref_loss(net, sp_b)
                                l_pf = l_pf + 0.25 * l_sp_pf
                                st_pf["self_tape_pref_acc"] = st_sp_pf["pref_acc"]
                        if not has_teacher_prefs:
                            l_sb_pf, st_sb_pf = self_outcome_batch_pref_loss(net, h, bt, prop, P, paused=paused)
                            if st_sb_pf:
                                l_pf = l_pf + 0.25 * l_sb_pf
                                st_pf |= st_sb_pf
                    if pb is not None and updates % 20 == 0 and prefs.val_items:
                        with torch.no_grad():
                            v_accs, v_cnt = 0.0, 0
                            for vi in range(0, len(prefs.val_items), 16):
                                chunk = prefs.val_items[vi:vi + 16]
                                L_v = min(min(len(it["tok_a"]) for it in chunk), min(len(it["tok_b"]) for it in chunk))
                                vb_t = {k: torch.as_tensor(np.stack([it[k][-L_v:] for it in chunk])).to(dev, non_blocking=True)
                                        for k in ("tok_a", "pad_a", "sc_a", "first_a", "tok_b", "pad_b", "sc_b", "first_b")}
                                vb_t["y"] = torch.as_tensor(np.array([it["y"] for it in chunk], np.float32)).to(dev, non_blocking=True)
                                vb_t["names"] = [it["name"] for it in chunk]
                                v_accs += float(pref_loss(net, vb_t)[1]["pref_acc"]) * len(chunk)
                                v_cnt += len(chunk)
                            if v_cnt > 0:
                                prefs.val_acc = v_accs / v_cnt
                                st_pf["pref_val_acc"] = prefs.val_acc
                    l_tr, st_tr = trial_loss(q_out["lg"], bt, P, ledger.table(), net.stick_n, net.nb) if moves else (0.0, {})
                loss = l_f + l_rl + l_dist + l_drm + l_w + l_pf + l_qm + l_ag + l_tr
                for group, lr in zip(opt.param_groups, rates, strict=True):
                    group["lr"] = lr * min(1.0, (updates + 1) / 200)
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    acc["skipped"] += 1
                    acc_n["skipped"] += 1
                else:
                    loss.backward()
                    norms = [agc_clip_(g, clip_factor=a.agc, eps=0.1, max_group_norm=10.0) for g in groups[:4]]
                    g_dual = float(torch.nn.utils.clip_grad_norm_(groups[4], 5.0)) if groups[4] else 0.0
                    opt.step()
                    net.dual.clamp_()
                    with torch.no_grad():
                        for pe, pn in zip(ema.parameters(), net.parameters(), strict=True):
                            pe.lerp_(pn, a.ema_tau)
                    if bt_meta is not None and "td_err_win" in q_out:
                        pf_std_w = q_out["pref_std"].detach().mean(1).cpu().numpy() if "pref_std" in q_out else None
                        loader.record_priorities(bt_meta, q_out["td_err_win"].detach().cpu().numpy(), pf_std_w, wm_std_win.detach().cpu().numpy())
                    updates, cnt, budget = updates + 1, cnt + 1, budget - B * T
                    st_redo = net.recycle_dormant(opt=opt, tau=a.redo_tau) if (a.redo_every > 0 and updates % a.redo_every == 0) else {}
                    # Fix #6b: track per-key counts so periodic metrics (pref_val_acc, redo, etc.) average cleanly!
                    for k, v in (st | st_rl | st_dist | st_drm | st_w | st_pf | st_qm | st_ag | st_tr | st_redo | {"g_body": norms[0], "g_pi": norms[1], "g_v": norms[2], "g_d": norms[3], "g_dual": g_dual}).items():
                        acc[k] += v
                        acc_n[k] += 1
            elif live and all(tp.meta.get("closed") for tp in live) and budget < B * T:
                break
            else:
                time.sleep(0.2)
            now = time.time()
            if now - t_pub >= a.pub_every:
                pub()
                t_pub = now
            if now - t_keep >= a.keep_min * 60:
                publish(state(), run / f"net_u{base + updates}.pt")
                t_keep = now
            if now - t_log >= a.log_every:
                row = {"minutes": round((now - t0) / 60, 2), "updates": base + updates, "updates_per_s": round(cnt / max(now - t_log, 1e-6), 2), "tapes": len(live), "rows": rows,
                       "budget": round(budget), "kept": len(kept), "front": len(front), "places": len(places), "stepped": stepped[:20].tolist(),
                       "tried": int(ledger.s["n"].sum()), "tried_paid": len(bank)} | {k: round(v / max(acc_n[k], 1), 5) for k, v in acc.items()}
                jsonl(run / "learn.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, acc_n, cnt, t_log = collections.Counter(), collections.Counter(), 0, now
    finally:
        loader.close()
    pub()
    publish(state(), run / "net.pt")


def args(argv=None):
    ap = argparse.ArgumentParser(description="One-v7: unified general video-game learner")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--size", default="S", choices=("S", "M", "L"))
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--spatial", type=int, default=-1, help="1 attaches SpatialTokenizer(M=16)+zero-init readouts; -1 inherits ckpt cfg")
    ap.add_argument("--quasimetric", type=int, default=-1, help="1 attaches QuasimetricModule(IQE+GoalPolicy+SubgoalProposer+RL2); -1 inherits ckpt cfg")
    ap.add_argument("--pref-ens", type=int, default=-1, help="1 attaches 5-head PrefEnsemble; -1 inherits ckpt cfg")
    ap.add_argument("--search", type=int, default=-1, help="1 attaches EpistemicQEnsemble+GumbelPlanner; -1 inherits ckpt cfg")
    ap.add_argument("--agency", type=int, default=-1, help="1 attaches CausalAgency(static obstacle + dynamic entity); -1 inherits ckpt cfg")
    ap.add_argument("--learn", type=int, default=0)
    ap.add_argument("--pool", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    g = ap.add_argument_group("actor")
    g.add_argument("--envs", type=int, default=32)
    g.add_argument("--gpus", default="0")
    g.add_argument("--shards", type=int, default=8)
    g.add_argument("--body-hours", "--hours", dest="hours", type=float, default=0.0)
    g.add_argument("--frozen", type=int, default=0)
    g.add_argument("--rt", type=int, default=0)
    g.add_argument("--record-tape", action="store_true")
    g.add_argument("--reader-from", default="")
    g.add_argument("--bold", type=float, default=1.0)
    g.add_argument("--lookup", type=int, default=1)
    g.add_argument("--stuck", type=int, default=0)
    g.add_argument("--lost", type=int, default=0)
    g.add_argument("--restart-every", type=float, default=0.0)
    g.add_argument("--lineage", default="")
    g.add_argument("--tape-cap", type=int, default=13500)
    g.add_argument("--hints", type=int, default=0)
    g.add_argument("--hint-half", type=int, default=0)
    g.add_argument("--epistemic-exp", type=int, default=0, help="learning actors only: 0=off, 1=full Mode1+Mode2 probes, 2=entity-only Mode2 probes (H7 refused on frozen/rt)")
    g.add_argument("--frontier", type=int, default=0, help="learning actors only: pixel-only FrontierMemory H4-clean Go-Explore (H7 refused on frozen/rt)")
    g.add_argument("--plan", type=float, default=0.0)
    g.add_argument("--plan-explore", type=int, default=0, help="learning actors only: 1 uses pure Osband Bootstrapped Thompson Sampling inside GumbelPlanner (H7 refused on frozen/rt)")
    g.add_argument("--gumbel-scale", type=float, default=0.0, help="learning actors only: Gumbel root noise scale in GumbelPlanner (H7 refused on frozen/rt)")
    g.add_argument("--goal-steer", type=float, default=0.0, help=">0 enables SubgoalProposer goal-conditioned steering in act/plan (0.0 preserves One-v6 warm-starts bit-exact)")
    g.add_argument("--calm", type=float, default=1.0, help="frozen play only: the temperature the pad is drawn at; under 1 the trained agent plays what its policy is sure of and leaves out the presses it gives a few percent to")
    g.add_argument("--trials", type=float, default=0.0, help="learning actors only: the chance a tick that a body starts one of the manual's moves on purpose (couch/configs/<game>.yaml moves), chosen by what the fleet's ledger says each move did at this place")
    g.add_argument("--archive", type=int, default=10)
    g.add_argument("--archive-size", type=int, default=96)
    g = ap.add_argument_group("learner")
    g.add_argument("--ema-tau", type=float, default=0.005)
    g.add_argument("--h-v", type=float, default=0.05)
    g.add_argument("--h-pi", type=float, default=0.05)
    g.add_argument("--objective-pay", type=float, default=50.0)
    g.add_argument("--progress-pay", type=float, default=0.0)
    g.add_argument("--death-cost", type=float, default=0.5)
    g.add_argument("--hurt-cost", type=float, default=0.1)
    g.add_argument("--place-pay", type=float, default=0.5)
    g.add_argument("--pref-pay", type=float, default=1.0)
    g.add_argument("--front", type=float, default=20.0)
    g.add_argument("--replay", nargs="*", default=[])
    g.add_argument("--replay-share", type=float, default=0.33)
    g.add_argument("--rare", type=float, default=0.5)
    g.add_argument("--front-wait", type=float, default=15.0)
    g.add_argument("--front-cap", type=int, default=20)
    g.add_argument("--place-bs", type=int, default=256)
    g.add_argument("--T", type=int, default=192)
    g.add_argument("--burn", type=int, default=448)
    g.add_argument("--bs", type=int, default=12)
    g.add_argument("--ratio", type=float, default=8.0)
    g.add_argument("--updates", type=int, default=0)
    g.add_argument("--lr", type=float, default=1e-5)
    g.add_argument("--pi-lr", type=float, default=1e-4)
    g.add_argument("--v-lr", type=float, default=3e-4)
    g.add_argument("--dual-lr", type=float, default=1e-2)
    g.add_argument("--wd", type=float, default=1e-2)
    g.add_argument("--agc", type=float, default=0.1)
    g.add_argument("--redo-every", type=int, default=500)
    g.add_argument("--redo-tau", type=float, default=0.05)
    g.add_argument("--fresh-opt", type=int, default=0)
    g.add_argument("--clear-cursors", type=int, default=0)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--far-kl", type=float, default=1.0)
    g.add_argument("--ref", default="")
    g.add_argument("--keep-min", type=float, default=30.0)
    g.add_argument("--rl-v7", type=int, default=1, help="1 uses One-v7 two-sided factored SPO + resting-hand control; 0 uses legacy v6 V-MPO")
    g.add_argument("--spo-eps", type=float, default=0.2, help="SPO symmetric trust-region epsilon")
    g.add_argument("--btn-rest-min", type=float, default=0.005, help="minimum floor for per-state A<=0 resting-hand Bernoulli KL prior")
    g.add_argument("--pi-distill", type=float, default=0.0)
    g.add_argument("--distill-snr", type=float, default=1.5)
    g.add_argument("--dream-v7", type=float, default=0.0)
    g.add_argument("--dream-roots", type=int, default=32)
    g.add_argument("--dream-branches", type=int, default=4)
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = args()
    learn(a) if a.learn else play(a)
