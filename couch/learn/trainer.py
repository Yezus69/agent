import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F_
from torch import nn

from couch.assessor.psi_kappa import endpoints, kappa_loss, psi_loss
from couch.assessor.thresholds import tau_from_fpr
from couch.assessor.versions import Version, next_w
from couch.learn import gate, losses, overfit, qh, recovery, rewards, vtrace
from couch.learn.anchors import Approved, host_copy
from couch.learn.imagine import imagine
from couch.learn.streams import idm_pairs
from couch.memory.replay import SCRIPTED_SOURCE
from couch.memory.skills import windows
from couch.student.blocks import ckpt
from couch.student.heads import twohot_ce, twohot_decode
from couch.student.model import PERCEPTION, flat, unflat
from couch.student.rssm import probs

CONTROL_N, ANCHOR_DRIFT_CAP = 64, 1.0
HER_COUNTERS = "her_place_windows her_caption_windows her_completion_steps".split()


def kl_factors(ref, x, sizes, unimix, mask):
    total = 0.0
    for j, (a, b) in enumerate(zip(ref.split(sizes), x.split(sizes), strict=True)):
        if not mask[j]:
            p, q = probs(a, unimix), probs(b, unimix)
            total += float((p * (p.log() - q.log())).sum())
    return total


REWARD_KEYS = ("completion", "completion_paid", "life_lost", "life_valid", "reset", "r_root", "phi", "phi_next", "mask")
COLS = ("keep", "nxt", "r", "disc", "cont", "valid", "seg_end")
WIN = PERCEPTION + (
    "a",
    "t",
    "flags",
    "ambiguous",
    "mu_logprob",
    "scripted",
    "scripted_source",
    "override_mask",
    "pause_mask",
    "a_exposure",
    "goal_instance_id",
)
WM_LAB = ("ledger_in", "ledger_mask", "ledger_flags", "completion", "life_lost", "reset", "loc_target", "loc_valid")
SEM_LAB = ("patch_target", "visible", "ground_valid", "ground_e_g", "ground_type")
SEM_LAB += ("tnode_target", "tnode_valid", "e_g_next", "intent_valid")
SEM_LAB += ("type", "succ", "elem", "k", "k_valid", "contract_valid")
AC_LAB = ("dijkstra_next", "dijkstra_dist", "plan_valid", "nmask", "phi", "completion")
STATE = (
    "version_id S S_H step metrics idm_acc idm_count idm_armed idm_steps idm_eval_t f_star f_star_t loc_cos "
    "lambda_prior w_im H_eff anchor_refs skill_probe_t skill_scores skill_scale plasticity_baseline"
).split()


def decay_ids(module):
    return {id(m.weight) for m in module.modules() if isinstance(m, (nn.Linear, nn.Conv2d))}


def adamw(params, lr, o, decay):
    groups = [{"params": [p for p in params if (id(p) in decay) == d], "weight_decay": o["wd"] * d} for d in (1, 0)]
    opt = torch.optim.AdamW(groups, lr=lr, betas=tuple(o["betas"]), eps=o["eps"], fused=params[0].is_cuda)
    for g in opt.param_groups:
        g["base_lr"] = lr
    return opt


def frozen(m):
    return copy.deepcopy(m).requires_grad_(False)


@torch.no_grad()
def ema_(dst, src, decay):
    for d, s in zip(dst.parameters(), src.parameters(), strict=True):
        d.lerp_(s, 1 - decay)


def npy(x):
    return x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def bce(logit, target, valid=None):
    loss = F_.binary_cross_entropy_with_logits(logit.float(), target.float(), reduction="none")
    return loss.mean() if valid is None else losses.masked_mean(loss, valid)


def prange(x, valid):
    x = x.float().masked_fill(~valid, torch.nan).flatten()
    return torch.nanquantile(x, 0.95) - torch.nanquantile(x, 0.05)


def pack(d):
    keys = [(k, len(v) if isinstance(v, (tuple, list)) else 0) for k, v in d.items()]
    return keys, [x for v in d.values() for x in (v if isinstance(v, (tuple, list)) else (v,))]


def unpack(keys, xs):
    it = iter(xs)
    return {k: tuple(next(it) for _ in range(n)) if n else next(it) for k, n in keys}


def capture(fn, params, xs, pool):
    ins = [x.detach().clone().requires_grad_(x.requires_grad) for x in xs]
    req = [x for x in ins if x.requires_grad] + params
    ac = torch.autocast("cuda", torch.bfloat16, enabled=torch.is_autocast_enabled("cuda"), cache_enabled=False)
    torch.autograd.graph.set_override_stale_capture_stream(True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            with ac:
                out = fn(*ins)
            if req:
                go = [torch.empty_like(o) for o in out]
                torch.autograd.grad(
                    [o for o in out if o.requires_grad],
                    req,
                    [g for o, g in zip(out, go, strict=True) if o.requires_grad],
                    allow_unused=True,
                )
    torch.cuda.current_stream().wait_stream(s)
    fwd, bwd, gin = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), ()
    with torch.cuda.graph(fwd, pool=pool, capture_error_mode="thread_local"), ac:
        out = fn(*ins)
    gout = [torch.empty_like(o) for o in out]
    if req:
        with torch.cuda.graph(bwd, pool=fwd.pool(), capture_error_mode="thread_local"):
            gin = torch.autograd.grad(
                [o for o in out if o.requires_grad],
                req,
                [g for o, g in zip(out, gout, strict=True) if o.requires_grad],
                allow_unused=True,
            )
    it = iter(gin)
    ret = tuple(next(it) if x.requires_grad else None for x in ins) + tuple(it)

    class Graphed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *xs):
            for dst, src in zip(ins, xs[: len(ins)], strict=True):
                dst.copy_(src)
            fwd.replay()
            return tuple(o.detach() for o in out)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, *gs):
            for dst, src in zip(gout, gs, strict=True):
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)
            bwd.replay()
            return ret

    return Graphed.apply


class Trainer:
    attempts = qh.loss

    def __init__(self, student, assessor, replay, cfg, device, providers, graph=None):
        self.student, self.assessor, self.replay, self.cfg = student, assessor, replay, cfg
        self.device, self.providers = torch.device(device), providers
        self.lc = lc = cfg["learn"]
        o, w = lc["opt"], lc["loss_w"]
        self.w = dict(w, actor=w["real_ac"], critic=w["real_ac"], psi=1.0, actor_im=1.0, critic_im=1.0)
        self.gamma, self.lam = cfg["rewards"]["gamma_L"], lc["lambda"]
        self.groups = dict(student.groups(), ASSESSOR=list(assessor.parameters()))
        decay = decay_ids(student) | decay_ids(assessor)
        self.opt = {k: adamw(ps, o[f"lr_{k.lower()}"], o, decay) for k, ps in self.groups.items()}
        self.clip = {k: o["clip_wm"] if k == "WM" else o["clip_other"] for k in self.groups}
        self.v1_ema, self.v2_ema, self.mgr_ema = frozen(student.v1), frozen(student.v2), frozen(student.mgr)
        self.S, self.S_H, self.step = 1.0, float(cfg["manager"]["S_H_init"]), 0
        self.version, self.version_id = Version(assessor, cfg["potential"]["w_schedule"]["start"]), 0
        self.pair_hits = self.pair_n = 0
        self.rng, self.graphs, self.pending = np.random.default_rng(0), {}, {}
        self.open_starts = lc["open_loop"]["starts_per_window"]
        self.host, self.devb, self.stream = {}, {}, torch.cuda.Stream() if self.device.type == "cuda" else None
        self.pool, self.batch, self.n_sampled = ThreadPoolExecutor(1), None, 0
        if self.stream is not None:
            self.done, self.copied = torch.cuda.Event(), (torch.cuda.Event(), torch.cuda.Event())
        self.graph = (self.device.type == "cuda" and self.lc.get("cuda_graphs", True)) if graph is None else graph
        self.sw = dict(recent_s=int(lc["mixture_recent_min"] * 60), holdout_s=int(lc["holdout_recent_min"] * 60))
        self.sw["tick_hz"] = cfg["runtime"]["tick_hz"]
        self.idm_acc, self.loc_cos, self.f_star, self.f_star_t = None, None, -1, 0.0
        self.idm_chance = 1 / np.array(student.sizes)
        self.mempool = torch.cuda.graph_pool_handle() if self.graph else None
        self.params = list(student.parameters())
        self.idm_count, self.idm_armed, self.idm_steps, self.idm_eval_t = (
            np.zeros(len(student.sizes), np.int64),
            False,
            0,
            -1e9,
        )
        self.metrics = dict(
            intent_cos=0.0,
            intent_switches=0,
            contract_type_acc=0.0,
            contract_success_acc=0.0,
            grounder_iou=0.0,
            acc_pair=0.0,
            camera_same_acc=0.0,
            kappa_negatives=0,
            kappa_fpr=None,
            kappa_recall=None,
            tau_K=None,
            kappa_validated=False,
        )
        self.counters = dict.fromkeys(
            (
                "labeled_batches full_updates idm_only_updates labeled_live_clips labeled_retro_clips "
                "consistent_pair_batches kappa_batches hud_batches idm_batches skill_batches carried_rewards "
                "blocked_publishes anchor_checks imagined_updates imagined_starts"
            ).split()
            + HER_COUNTERS,
            0,
        )
        self.kappa_sources = ("verify", "code_completion", "pre_completion", "timeout", "same", "different_instance")
        self.counters.update({f"kappa_{source}_pairs": 0 for source in self.kappa_sources})
        self.approved, self.anchor_refs, self.anchor_fails = Approved(), {}, 0
        self.skill_probe_t, self.skill_scores, self.skill_scale = 0.0, {}, {}
        self.lambda_prior, self.w_im, self.H_eff = cfg["manager"]["lambda_prior"]["start"], 0.0, 0
        self.recovery = self.plasticity_baseline = None
        self.approved.state = host_copy(self.state_dict(), self.device.type == "cuda")

    def graphed(self, name, fn, params, d):
        if not self.graph:
            return fn(d)
        grad = torch.is_grad_enabled()
        keys, xs = pack(d)
        params = params if grad else []
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        key = (name, grad, dtype, self.open_starts, *((tuple(x.shape), x.dtype) for x in xs))
        if key not in self.graphs:
            out_keys = []

            def run(*ys):
                o = fn(unpack(keys, ys))
                out_keys[:] = pack(o)[0]
                return pack(o)[1]

            with torch.random.fork_rng(devices=[self.device]):
                self.graphs[key] = capture(run, params, xs, None if grad else self.mempool), out_keys
        apply, out_keys = self.graphs[key]
        out = apply(*xs, *params)
        return unpack(out_keys, out if grad else [o.clone() for o in out])

    def pin(self, d, name):
        out = {}
        for k, v in d.items():
            if v is None or isinstance(v, dict):
                out[k] = v and self.pin(v, name + (k,))
                continue
            if isinstance(v, np.ndarray) and any(s < 0 or s % v.itemsize for s in v.strides):
                v = v.copy()
            v = torch.as_tensor(v)
            if self.stream is None:
                out[k] = v.to(self.device)
                continue
            key = (name, k, v.shape, v.dtype)
            if key not in self.host:
                self.host[key] = torch.empty(v.shape, dtype=v.dtype, pin_memory=True)
            self.host[key].copy_(v)
            out[k] = key
        return out

    def dev(self, v):
        if isinstance(v, dict):
            return {k: self.dev(x) for k, x in v.items()}
        if isinstance(v, tuple) and v in self.host:
            if v not in self.devb:
                self.devb[v] = torch.empty_like(self.host[v], device=self.device)
            return self.devb[v].copy_(self.host[v], non_blocking=True)
        return v

    def h2d(self, b):
        if self.stream is None:
            return b
        self.stream.wait_event(self.done)
        self.done.record()
        with torch.cuda.stream(self.stream):
            out = self.dev(b)
            self.copied[b["parity"]].record()
        return out

    def rows(self, win, lab):
        lc, T, rw, g = self.lc, self.lc["T"], self.cfg["rewards"], self.gamma
        inst = win["goal_instance_id"][:, lc["burnin"] :]
        B = inst.shape[0]
        c = dict(seg_id=np.zeros((B, T + 1), np.int64), r_rl=np.zeros((B, T), np.float32))
        c.update(keep=np.zeros((B, T), np.int64), nxt=np.zeros((B, T), np.int64), r=np.zeros((B, T), np.float32))
        c.update(disc=np.ones((B, T), np.float32), cont=np.ones((B, T), np.float32))
        c.update(valid=np.zeros((B, T), bool), seg_end=np.zeros((B, T), bool))
        for b in range(B):
            seg, kind = rewards.segments(inst[b], *(lab[k][b] for k in ("completion", "life_lost", "reset")))
            Fb = (
                g * lab["phi_next"][b][:T] * (kind[:T] == 0) - lab["phi"][b][:T]
                if "phi_next" in lab
                else rewards.shaping(lab["phi"][b][: T + 1], g, kind[:T])
            )
            paid = lab.get("completion_paid", lab["completion"])
            args = (paid[b][:T], Fb, lab["r_root"][b][:T], lab["life_lost"][b][:T])
            r_l = rewards.compose(*args, rw["completion"], rw["root_in_local"], rw["death"])
            c["seg_id"][b], c["r_rl"][b] = seg, rewards.compose(*args, 0.0, rw["root_in_local"], rw["death"])
            rb, db, kb = rewards.carry_forward(r_l, lab["mask"][b][:T], seg[:T], g)
            n = len(kb)
            if n:
                self.counters["carried_rewards"] += int(
                    np.count_nonzero(lab["mask"][b][:T] & (r_l != 0) & np.isin(seg[:T], seg[kb]))
                )
            if n == 0:
                continue
            sk, span = seg[kb], np.rint(np.log(db) / np.log(g)).astype(np.int64)
            row = dict(keep=kb, nxt=kb + span, r=rb, disc=db, cont=kind[kb + span - 1] == 0, valid=np.ones(n, bool))
            if "life_valid" in lab:
                unknown = np.r_[0, np.cumsum(~lab["life_valid"][b][:T].astype(bool))]
                row["valid"] &= unknown[kb + span] == unknown[kb]
            row["seg_end"] = np.append(sk[1:] != sk[:-1], True)
            for k, v in row.items():
                c[k][b, :n] = v
        return c

    def sample(self):
        lc, cfg, pv, n = self.lc, self.cfg, self.providers, self.n_sampled % 2
        replay = self.replay
        prior = getattr(self, "rehearsal", [])
        self.n_sampled += 1
        if prior and self.n_sampled % self.rehearsal_period == 0:
            index = (self.n_sampled // self.rehearsal_period - 1) % len(prior)
            replay, pv = prior[index]["replay"], prior[index]["providers"]
            self.rehearsal_counts[index] += 1
        try:
            if "begin" in pv:
                pv["begin"]()
            win = replay.sample_windows(lc["B"], lc["T"] + lc["T_extra"], lc["burnin"], self.rng, **self.sw)
            if lc["bc"].get("motor_feedback") and "motor_mix" in pv:
                win = pv["motor_mix"](win, self.rng)
            version = self.version
            lab = pv["labels"](win, version)
            g = replay.goal_inputs(win["goal_instance_id"][:, lc["burnin"] :])
            b = dict(d=win, lab=lab, g=g, g_sem=g)
            b.update(local_valid=np.ones(g.shape[:2], bool), critic_weight=np.ones(g.shape[:2], np.float32))
            relabel = pv["her"](win, lab, version, self.rng) if "her" in pv else None
            counts = (0, 0, 0)
            if relabel is not None:
                keys = "d lab g g_sem wm_seg_id local_valid critic_weight plan".split()
                b.update({k: relabel[k] for k in keys})
                win, lab, kind = b["d"], b["lab"], relabel["kind"]
                positives = lab["completion"][:, : lc["T"]] & b["local_valid"][:, : lc["T"]] & (kind[:, None] > 0)
                counts = (int((kind == 1).sum()), int((kind == 2).sum()), int(positives.sum()))
            b["rows"] = self.rows(win, {k: npy(lab[k]) for k in REWARD_KEYS if k in lab})
            b.setdefault("wm_seg_id", b["rows"]["seg_id"])
            b["bootstrap"] = pv["bootstrap"](win, lab, b["rows"]) if "bootstrap" in pv else None
            if b["bootstrap"] is not None and b.get("plan") is not None:
                b["bootstrap"]["stats_valid"] = b["plan"]["stats_valid"][np.arange(lc["B"])[:, None], b["rows"]["nxt"]]
            at, cl, hb, kb = pv["attempts"](), pv["labeled"](), pv["hud"](), pv["skill"]()
            b.update(at=at, hb=hb, kb=kb and dict(d=kb[0], lab=kb[1]), cl=None)
            if kb:
                b["kb"]["g"] = replay.goal_inputs(kb[0]["goal_instance_id"][:, lc["skill_batch"]["burnin"] :])
            if cl:
                b["cl"] = dict(clips=cl[0], pairs=cl[1])
            b["idm"] = idm_pairs(replay, cfg["perception"]["idm"]["stream_B"], self.rng)
            n_loop = int(self.rng.integers(1, cfg["student"]["planner"]["loops_train_max"] + 1))
            out = dict(self.pin(b, ("b", n)), n_loop=n_loop, parity=n, her_counts=counts)
            if kb:
                out["kb"]["historical"] = replay is not self.replay
            return out
        finally:
            if "end" in pv:
                pv["end"]()

    def core(self, d):
        st, B = self.student, d["a"].shape[0]
        x = {k: flat(d[k]) for k in PERCEPTION}
        n = x["F"].shape[0]
        E = torch.cat([st.compress({k: v[i : i + 1024] for k, v in x.items()}) for i in range(0, n, 1024)])
        h, z, _, _, h_last = st.rssm.scan(d["h"], unflat(E, B), d["a"].long())
        hz = torch.cat([h, z], -1)
        s_prime, ring = st.ring(hz, d["t"], st.ring.init_state(B, self.device))
        return dict(hz=hz, h=h_last, ring=ring, s_prime=s_prime)

    @torch.no_grad()
    def burnin(self, parts, graph=True):
        def cat(k):
            return torch.cat([d[k][:, sl] for d, sl in parts])

        h0 = torch.cat([d["hz0"][:, : self.student.d_h] for d, _ in parts]).float()
        inputs = dict({k: cat(k) for k in PERCEPTION + ("a", "t")}, h=h0)
        return self.graphed("core", self.core, [], inputs) if graph else self.core(inputs)

    def plan(self, d, lab, gctx, u, burnin, n_loop):
        st, B = self.student, u.shape[0]
        pl = {k: lab[k] for k in ("node_desc", "nmask", "desc_goal", "goal_is_place")}
        pl.update(node_feats=d["planner_feats"][:, burnin:], adj=d["planner_adj"][:, burnin:])
        pl["desc_cur"] = d["desc"][:, burnin:]
        p, nl, dist = st.plan({k: flat(v) for k, v in pl.items()}, flat(gctx.detach()), flat(u.detach()), n_loop)
        return unflat(p, B), unflat(nl, B), dist.view(B, -1)

    def wm(self, d):
        st, lc, T = self.student, self.lc, self.lc["T"]
        x, a, amb = {k: d[k] for k in PERCEPTION}, d["a"].long(), d["ambiguous"]
        wm, _ = st.wm_forward(x, a, dict(h=d["h"]))
        hz = wm["hz"]
        gc, _ = st.goal_path(hz, d["t"], d["g_in"], d["ledger_in"], d["ledger_mask"], d["ring"])
        L = dict(pred=losses.pred_loss(wm["F_hat"], x["F"], wm["c_hat"], x["c"]))
        L["dyn"], L["rep"] = losses.kl_balanced(wm["q_logits"], wm["p_logits"], lc["free_bits"], st.unimix)
        K = lc["open_loop"]["K"]
        ts = torch.arange(T - K + 1, device=self.device)
        if self.open_starts:
            ts = torch.linspace(0, T - K, self.open_starts, device=self.device).round().long()
        idx = ts[:, None] + torch.arange(K + 1, device=self.device)
        F_hat = st.open_loop(
            hz[:, ts, : st.d_h].flatten(0, 1), hz[:, ts, st.d_h :].flatten(0, 1), a[:, idx[:, :K]].flatten(0, 1)
        )
        seg_id = d["seg_id"]
        ok = (amb[:, idx[:, 1:]] == 0).cumprod(-1).bool() & (seg_id[:, idx[:, 1:]] == seg_id[:, idx[:, :1]])
        L["open"] = losses.open_loop_loss(
            F_hat, x["F"][:, idx[:, 1:]].flatten(0, 1), ok.flatten(0, 1), lc["open_loop"]["decay"]
        )
        comp, life, reset = (d[k][:, :T].float() for k in ("completion", "life_lost", "reset"))
        reward_valid = d["local_valid"][:, :T]
        if "life_valid" in d:
            reward_valid = reward_valid & d["life_valid"][:, :T]
        L["RL"] = losses.masked_mean(twohot_ce(gc["R_L"][:, :T], d["r_rl"][:, :T]), reward_valid)
        L["D"] = bce(gc["D_goal"][:, :T], comp, d["local_valid"][:, :T])
        L["cont"] = bce(
            wm["cont_logit"][:, :T],
            1 - torch.maximum(life, reset),
            d["life_valid"][:, :T] if "life_valid" in d else None,
        )
        L["loc"] = losses.cos_loss(wm["loc"][:, :T], d["loc_target"][:, :T], d["loc_valid"][:, :T])
        L.update(self.sem(hz, x["F"], d["g_sem"], gc["lt"], d))
        return dict(L, hz=hz, s_prime=gc["s_prime"], gctx=gc["gctx"])

    def sem(self, hz, F, g_in, lt, lab):
        st, cfg = self.student, self.cfg
        hz, g_in, lt = hz.detach().flatten(0, 1), g_in.flatten(0, 1).float(), lt.detach().flatten(0, 1)
        e_g, lf = g_in[:, :256], lab["ledger_flags"].flatten(0, 1).float()
        force = torch.rand(e_g.shape[0], 1, device=self.device) < cfg["student"]["contract_heads"]["student_forcing_p"]
        s = st.sem_forward(hz, e_g, lt, lf, force)
        fl = {k: lab[k].flatten(0, 1) for k in SEM_LAB}
        logits, visible = ckpt(st.grounder, F.flatten(0, 1), fl["ground_e_g"], fl["ground_type"])
        L = dict(ground=losses.ground_loss(logits, fl["patch_target"], visible, fl["visible"], fl["ground_valid"]))
        L["tnode"] = losses.cos_loss(s["tnode"], fl["tnode_target"], fl["tnode_valid"])
        L["intent"] = losses.cos_loss(s["intent"], fl["e_g_next"], fl["intent_valid"])
        tg = (fl["type"].long(), fl["succ"].long(), fl["elem"].long(), fl["k"], fl["k_valid"], fl["contract_valid"])
        L["contract"] = losses.contract_loss(s["type"], s["success"], s["elem"], s["k"], *tg)
        return L

    def ac(self, d):
        st, lc, T = self.student, self.lc, self.lc["T"]
        B = d["a"].shape[0]
        ar = torch.arange(B, device=self.device)[:, None]
        a, fl, p, gctx, S = d["a"].long(), d["flags"].float(), d["p"], d["gctx"], d["S"]
        u = torch.cat([d["hz"], d["s_prime"]], -1)
        pi_logits, V1, V2 = st.policy(u, p, gctx, d["flags"])
        nl = d["next_logits"].clamp(min=-1e4).flatten(0, 1)
        pv = (d["plan_valid"].bool() & d["nmask"].bool().any(-1)).flatten()
        dn, dd, ds = d["dijkstra_next"].long().flatten(), d["dijkstra_dist"].flatten(), d["dist"].flatten()
        L = dict(plan=losses.plan_loss(nl, dn, ds, dd, pv))
        keep, nxt, r, disc, cont, valid, seg_end = (d[k] for k in COLS)
        pi = [lg[ar, keep] for lg in pi_logits]
        ak = a[ar, keep]
        pm = d["pause_mask"][ar, keep].bool()
        lp = st.logprob(pi, ak, pm)
        log_ratio = (lp - d["mu_logprob"][ar, keep].float()).sum(-1).detach()
        with torch.no_grad():
            inst = d["goal_instance_id"]
            same = (inst[ar, nxt] == inst[ar, keep])[..., None]
            pb = d.get("bootstrap_p", torch.where(same, p[ar, nxt], p[ar, keep]))
            fb = d.get("bootstrap_flags", torch.where(same, fl[ar, nxt], fl[ar, keep]))
            xk = torch.cat([u[ar, keep], p[ar, keep], gctx[ar, keep], fl[ar, keep]], -1)
            xb = torch.cat([u[ar, nxt], pb, gctx[ar, keep], fb], -1)
            v1e, v2e = twohot_decode(self.v1_ema(xk)), twohot_decode(self.v2_ema(xk))
            vb = torch.minimum(twohot_decode(self.v1_ema(xb)), twohot_decode(self.v2_ema(xb)))
            v = (twohot_decode(V1[ar, keep]) + twohot_decode(V2[ar, keep])) / 2
            targets, adv = vtrace.vtrace(r, v, vb, log_ratio, cont, disc, seg_end, valid, self.lam)
        L["critic"] = vtrace.critic_loss(
            V1[ar, keep], V2[ar, keep], targets, v1e, v2e, valid, d["critic_weight"][ar, keep]
        )
        L["actor"] = vtrace.actor_loss(lp, st.entropy(pi, pm).sum(-1), adv, S, valid, lc["entropy"])
        bc = lc["bc"]
        segment = d["seg_id"]
        start = torch.ones_like(segment, dtype=torch.bool)
        start[:, 1:] = segment[:, 1:] != segment[:, :-1]
        first = torch.where(start, torch.arange(inst.shape[1], device=self.device), 0).cummax(1).values
        good = d["phi"] - d["phi"].gather(1, first) > bc["phi_rise"]
        good[:, :T] |= d["completion"][:, :T].bool()
        good &= d["local_valid"]
        rise = ((segment[ar, keep, None] == segment[:, None]) & good[:, None]).any(-1)
        if bc.get("held_gain"):
            local = losses.held_gain(d, bc["hold_ticks"], bc["min_gain"], bc["area_ratio"])
            completed = d["completion"].bool() & (inst > 0) & d["local_valid"]
            verified = ((segment[ar, keep, None] == segment[:, None]) & completed[:, None]).any(-1)
            rise = local[ar, keep] | verified
        override = d["override_mask"][ar, keep].bool() & ~pm
        motor = torch.zeros_like(valid)
        if bc.get("motor_feedback"):
            motor = d["motor_positive"][ar, keep].bool() & (inst[ar, keep] > 0) & d["local_valid"][ar, keep]
            rise |= motor
            rise &= ~d["motor_holdout"][ar, keep].bool()
        negative = torch.zeros_like(valid)
        if bc.get("motor_feedback") and bc.get("motor_negative_weight", 0) > 0:
            negative = d["motor_negative"][ar, keep].bool() & (inst[ar, keep] > 0) & d["local_valid"][ar, keep]
            negative &= ~d["motor_holdout"][ar, keep].bool()
            rise &= ~negative
        prior_review = torch.zeros_like(valid)
        if bc.get("motor_feedback") and bc.get("motor_prior_weight", 0) > 0:
            prior_review = d["motor_prior"][ar, keep].bool()
            completed = d["completion"].bool() & (inst > 0) & d["local_valid"]
            verified = ((segment[ar, keep, None] == segment[:, None]) & completed[:, None]).any(-1)
            rise &= ~prior_review | motor | verified
        student_motor = motor & (d["scripted_source"][ar, keep] == SCRIPTED_SOURCE.index("none"))
        override |= student_motor[..., None] & ~pm
        injected = d["scripted_source"][ar, keep] == SCRIPTED_SOURCE.index("injected")
        m = valid & override.any(-1) & rise & ~injected
        wb = (bc["beta"] * adv / S).exp().clamp(max=bc["clip"])
        wb = torch.where(motor, torch.ones_like(wb), wb)
        xd = torch.cat([u[ar, keep].detach(), p[ar, keep].detach(), gctx[ar, keep], fl[ar, keep]], -1)
        bc_lp = st.logprob(st.actor(xd), ak, pm)
        L["bc"] = -((wb.detach() * (bc_lp * override).sum(-1)) * m).sum() / m.sum().clamp(min=1)
        source = d["scripted_source"][ar, keep]
        student_negative = (source == SCRIPTED_SOURCE.index("none")) & ~d["override_mask"][ar, keep].bool().any(-1)
        scripted_negative = (source == SCRIPTED_SOURCE.index("macro")) | (source == SCRIPTED_SOURCE.index("mixed"))
        scripted_negative &= d["override_mask"][ar, keep].bool().any(-1)
        nm = valid & negative & ~motor & (student_negative | scripted_negative) & (~pm).any(-1)
        rho = (bc_lp.detach() - d["mu_logprob"][ar, keep].float()).sum(-1).clamp(max=0).exp()
        penalty = (rho * bc_lp.sum(-1) * nm).sum() / nm.sum().clamp(min=1)
        L["bc"] += bc.get("motor_negative_weight", 0) * penalty
        prior = torch.zeros_like(valid)
        if bc.get("motor_feedback") and bc.get("motor_prior_weight", 0) > 0:
            prior = prior_review & valid & d["local_valid"][ar, keep]
            prior &= (inst[ar, keep] > 0) & ~d["motor_holdout"][ar, keep].bool()
            prior &= (source == SCRIPTED_SOURCE.index("macro")) & override.any(-1) & ~negative & ~motor & ~m
            prior_loss = -((bc_lp * override).sum(-1) * prior).sum() / prior.sum().clamp(min=1)
            L["bc"] += bc["motor_prior_weight"] * prior_loss
        return dict(
            L,
            S=prange(targets, valid),
            bc_ticks=m.sum(),
            bc_factors=(override & m[..., None]).sum(),
            motor_bc_ticks=(m & motor).sum(),
            motor_negative_ticks=nm.sum(),
            motor_negative_student_ticks=(nm & student_negative).sum(),
            motor_negative_scripted_ticks=(nm & scripted_negative).sum(),
            motor_negative_rho=(rho * nm).sum() / nm.sum().clamp(min=1),
            motor_prior_ticks=prior.sum(),
        )

    def main(self, b, state):
        lc, d, lab, c = self.lc, b["d"], b["lab"], b["rows"]
        bi = lc["burnin"]
        w = {k: d[k][:, bi:] for k in WIN}
        wd = dict(w, **state, g_in=b["g"], seg_id=b["wm_seg_id"], r_rl=c["r_rl"])
        wd.update({k: b[k] for k in ("g_sem", "local_valid")})
        wd.update({k: lab[k] for k in WM_LAB + SEM_LAB})
        wd["life_valid"] = lab.get("life_valid", torch.ones_like(lab["life_lost"], dtype=torch.bool))
        o = self.graphed("wm", self.wm, self.params, wd)
        hz, s_prime, gctx = o.pop("hz").detach(), o.pop("s_prime"), o.pop("gctx")
        u = torch.cat([hz, s_prime.detach()], -1)
        if b.get("plan") is None:
            p, nl, dist = self.plan(d, lab, gctx, u, bi, b["n_loop"])
        else:
            p, nl, dist = self.student.plan(
                {k: flat(v) for k, v in b["plan"].items()}, flat(gctx.detach()), flat(u), b["n_loop"]
            )
            p, nl, dist = unflat(p, hz.shape[0]), unflat(nl, hz.shape[0]), dist.view(hz.shape[:2])
        S = torch.full((), max(1.0, self.S), device=self.device)
        ad = dict(w, hz=hz, s_prime=s_prime, gctx=gctx, p=p, next_logits=nl, dist=dist, S=S)
        ad.update({k: b[k] for k in ("critic_weight", "local_valid")})
        if b.get("bootstrap") is not None:
            with torch.no_grad():
                ar = torch.arange(hz.shape[0], device=self.device)[:, None]
                u = torch.cat([hz, s_prime], -1)[ar, c["nxt"]]
                bp = {k: flat(v) for k, v in b["bootstrap"].items() if k != "flags"}
                pb, _, _ = self.student.plan(bp, flat(gctx[ar, c["keep"]]), flat(u), self.student.n_loop)
                ad.update(bootstrap_p=unflat(pb, hz.shape[0]), bootstrap_flags=b["bootstrap"]["flags"])
        ad.update(seg_id=c["seg_id"], **{k: c[k] for k in COLS}, **{k: lab[k] for k in AC_LAB})
        if lc["bc"].get("motor_feedback"):
            ad.update({k: lab[k] for k in ("motor_positive", "motor_holdout")})
            if lc["bc"].get("motor_negative_weight", 0) > 0:
                ad["motor_negative"] = lab["motor_negative"]
            if lc["bc"].get("motor_prior_weight", 0) > 0:
                ad["motor_prior"] = lab["motor_prior"]
        o2 = self.graphed("ac", self.ac, self.params, ad)
        self.pending["S"] = o2.pop("S")
        for key in (
            "bc_ticks",
            "bc_factors",
            "motor_bc_ticks",
            "motor_negative_ticks",
            "motor_negative_student_ticks",
            "motor_negative_scripted_ticks",
            "motor_negative_rho",
            "motor_prior_ticks",
        ):
            self.pending[key] = o2.pop(key)
        if self.w_im > 0:
            terminal = lab["completion"].bool() | lab["life_lost"].bool() | lab["reset"].bool()
            valid = b["local_valid"].bool() & ~lab["mask"].bool() & ~terminal
            o2.update(imagine(self, dict(ad, goal=b["g"], valid=valid)))
            self.counters["imagined_updates"] += 1
            self.counters["imagined_starts"] += int(valid[:, : lc["T"]].sum())
        return dict(o, **o2)

    def skill(self, k):
        st, bi = self.student, self.lc["skill_batch"]["burnin"]
        d, lab = k["d"], k["lab"]
        gctx = st.goal(k["g"].float())
        with torch.no_grad():
            o = self.burnin([(d, slice(None))])
            u = torch.cat([o["hz"], o["s_prime"]], -1)[:, bi:]
            p, _, _ = self.plan(d, lab, gctx, u, bi, st.n_loop)
        xd = torch.cat([u, p, gctx, d["flags"][:, bi:].float()], -1)
        lp = st.logprob(st.actor(xd), d["a"][:, bi:].long(), d["pause_mask"][:, bi:]).sum(-1)
        valid = d.get("cons_valid", torch.ones_like(lp, dtype=torch.bool))
        scale = torch.ones_like(lp)
        if "schema_id" in d and not k.get("historical", False):
            for schema, weight in self.skill_scale.items():
                scale = torch.where(d["schema_id"] == schema, weight, scale)
        return {"cons": -(lp * valid * scale).sum() / valid.sum().clamp_min(1)}

    def labeled(self, clips, pairs):
        w, bp = self.w, self.cfg["assessor"]["bootstrap_prior"]
        bw = bp["w"] * (not bp["first_hour_only"] or len(self.replay) < 3600 * self.cfg["runtime"]["tick_hz"])
        out = {}
        if clips is not None:
            weights = dict(end=w["psi_ordinal"], pair=w["psi_pair_consistent"], within=w["psi_within"], bootstrap=bw)
            out["psi"] = psi_loss(self.assessor, clips, weights)[0]
            self.counters["labeled_batches"] += 1
            valid = (clips["within"] > -2) | (clips["end_w"] > 0)
            if bw > 0:
                valid |= clips["bootstrap_mask"].bool().any(-1)
            pairs_ok = clips.get("pair_valid", torch.ones_like(clips["preferred"], dtype=torch.bool)).bool()
            self.counters["consistent_pair_batches"] += int(pairs_ok.any())
            valid[clips["pair_idx"][pairs_ok].flatten()] = True
            if "kind" in clips:
                counts = torch.bincount(clips["kind"][valid].long(), minlength=2).cpu().tolist()
                self.counters["labeled_retro_clips"] += counts[0]
                self.counters["labeled_live_clips"] += counts[1]
        if pairs is not None:
            out["kappa"] = kappa_loss(self.assessor, pairs)
            self.counters["kappa_batches"] += 1
            if "source" in pairs:
                counts = torch.bincount(pairs["source"].long(), minlength=len(self.kappa_sources)).cpu().tolist()
                for source, count in zip(self.kappa_sources, counts, strict=True):
                    self.counters[f"kappa_{source}_pairs"] += count
        return out

    def idm(self, pairs):
        lg = self.student.idm(pairs["f0"], pairs["f1"])
        return losses.idm_loss(lg, pairs["a"].long(), torch.ones_like(pairs["t"], dtype=torch.bool))

    def idm_only_step(self):
        if self.recovery is not None:
            return None
        pairs = idm_pairs(self.replay, self.cfg["perception"]["idm"]["stream_B"], self.rng)
        if pairs is None:
            return None
        d = {k: torch.as_tensor(v).to(self.device) for k, v in pairs.items()}
        opt, o = self.opt["WM"], self.lc["opt"]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            loss = self.w["idm"] * self.idm(d)
        loss.backward()
        nn.utils.clip_grad_norm_(self.student.idm.parameters(), self.clip["WM"])
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * min(1, (self.idm_steps + 1) / o["warmup"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        self.idm_steps += 1
        self.counters["idm_only_updates"] += 1
        self.counters["idm_batches"] += 1
        self.evaluate_idm()
        return float(loss.detach())

    def parts(self, b=None):
        b = b or self.h2d(self.sample())
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
        for key, count in zip(HER_COUNTERS, b.get("her_counts", (0, 0, 0)), strict=True):
            self.counters[key] += count
        lc, d, at = self.lc, b["d"], b["at"]
        B = d["a"].shape[0]
        ds = [(d, slice(None, lc["burnin"]))] + ([(at["start"], slice(None)), (at["end"], slice(None))] if at else [])
        o = self.burnin(ds)
        state = dict(h=o["h"][:B], ring=tuple(x[:B] for x in o["ring"]))
        L = {}
        if at:
            Ba = at["start"]["a"].shape[0]
            L.update(qh.loss(self, at, o["hz"][B : B + Ba, -1], o["hz"][B + Ba :, -1]))
        if b["cl"]:
            L.update(self.labeled(b["cl"]["clips"], b["cl"]["pairs"]))
        if b["hb"]:
            self.counters["hud_batches"] += 1
            hb = b["hb"]
            L["hud"] = losses.hud_loss(self.student.hud_forward(hb["crops"]), hb["vals"], hb["val_mask"], hb["is_bar"])
        if b["kb"]:
            self.counters["skill_batches"] += 1
            L.update(self.skill(b["kb"]))
        if b.get("idm"):
            self.counters["idm_batches"] += 1
            L["idm"] = self.idm(b["idm"])
        L.update(self.main(b, state))
        return L

    def step_groups(self):
        o, out = self.lc["opt"], {}
        scale = min(1.0, (self.step + 1) / o["warmup"])
        for k, opt in self.opt.items():
            out[f"gnorm_{k}"] = nn.utils.clip_grad_norm_(self.groups[k], self.clip[k]).to(self.device)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale
            opt.step()
            opt.zero_grad(set_to_none=True)
        ema_(self.v1_ema, self.student.v1, o["critic_ema"])
        ema_(self.v2_ema, self.student.v2, o["critic_ema"])
        ema_(self.mgr_ema, self.student.mgr, o["qh_ema"])
        self.step += 1
        self.counters["full_updates"] += 1
        if self.step % self.cfg["potential"]["version_refresh_updates"] == 0:
            self.refresh()
        return out

    def update(self):
        if self.recovery is not None:
            return recovery.update(self)
        self.pending = {}
        b = self.batch or self.h2d(self.sample())
        if self.stream is not None:
            self.copied[b["parity"]].synchronize()
        fut = self.pool.submit(self.sample)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            L = self.parts(b)
        total = sum(self.w[k] * v for k, v in L.items())
        total.backward()
        out = dict(L, total=total, **self.step_groups(), **self.pending)
        self.batch = self.h2d(fut.result())
        out = dict(zip(out, torch.stack([v.detach().float() for v in out.values()]).tolist(), strict=True))
        ema = self.lc["return_norm"]["ema"]
        for k in ("S", "S_H"):
            if np.isfinite(out.get(k, np.nan)):
                setattr(self, k, ema * getattr(self, k) + (1 - ema) * out[k])
        self.evaluate_idm()
        self.metrics.update(overfit.measure(self))
        if self.step % self.lc["imagination"]["every"] == 0:
            self.metrics.update(qh.measure(self))
        if len(self.replay) / self.cfg["runtime"]["tick_hz"] - self.skill_probe_t >= 3600:
            self.skill_probe()
        if self.lc["imagination"]["enabled"] == "gate" and self.step % self.lc["imagination"]["every"] == 0:
            self.metrics.update(gate.measure(self))
            self.H_eff, self.w_im = self.metrics["H_eff"], self.metrics["w_im"]
        repair = recovery.monitor(self) if self.step % self.lc["plasticity"]["monitor_every"] == 0 else None
        if self.step % self.cfg["anchors"]["check_every_updates"] == 0:
            self.evaluate()
            self.anchor_check()
        if repair is not None:
            recovery.start(self, *repair)
        out.update(S=self.S, S_H=self.S_H, **self.counters)
        return out

    @torch.no_grad()
    def holdout_eval(self, n_windows=8):
        return gate.holdout(self, n_windows)

    @torch.no_grad()
    def evaluate_idm(self, force=False):
        now = len(self.replay) / self.cfg["runtime"]["tick_hz"]
        rc, ic = self.cfg["runtime"]["controllability"], self.cfg["perception"]["idm"]
        if not force and now - self.idm_eval_t < rc["arm_recheck_s"]:
            return
        pairs = idm_pairs(self.replay, 8192, self.rng, holdout=True)
        if pairs is None:
            return
        a = torch.as_tensor(pairs["a"], device=self.device).long()
        hit, count = np.zeros(len(self.student.sizes)), np.zeros(len(self.student.sizes), np.int64)
        for i in range(0, len(a), ic["stream_B"]):
            d = {k: torch.as_tensor(v[i : i + ic["stream_B"]]).to(self.device) for k, v in pairs.items()}
            lg = self.student.idm(d["f0"], d["f1"])
            nz = d["a"] != torch.tensor(self.student.neutral, device=self.device)
            count += nz.sum(0).cpu().numpy()
            hit += (
                torch.stack([((x.argmax(-1) == d["a"][:, j]) & nz[:, j]).sum() for j, x in enumerate(lg)]).cpu().numpy()
            )
        self.idm_count, self.idm_acc = (
            count,
            np.divide(hit, count, out=np.full(len(count), np.nan), where=count > 0).astype(np.float32),
        )
        eligible = count >= ic["arm_min_holdout_ticks"]
        if self.f_star < 0 or now - self.f_star_t >= rc["factor_reselect_min"] * 60:
            if eligible.any():
                self.f_star = int(np.nanargmax(np.where(eligible, self.idm_acc, np.nan)))
                self.f_star_t = now
        f = self.f_star
        if f >= 0:
            threshold = ic["disarm_x_chance"] if self.idm_armed else ic["arm_x_chance"]
            self.idm_armed = bool(eligible[f] and self.idm_acc[f] > threshold * self.idm_chance[f])
        self.idm_eval_t = now

    def evaluate(self):
        _, lc = self.holdout_eval()
        if np.isfinite(lc):
            self.loc_cos = float(lc)
        self.evaluate_idm()
        self.semantic_eval()
        self.ground_eval()
        self.assessor_eval()
        self.motor_eval()

    @torch.no_grad()
    def motor_eval(self):
        if not self.lc["bc"].get("motor_feedback"):
            return
        self.metrics.update(self.providers.get("motor_counts", lambda: {})())
        ticks = self.providers.get("motor_holdout", lambda: [])()
        ticks = [t for t in ticks if t >= 64 and t // 16 * 16 + 16 < len(self.replay)]
        self.metrics["motor_holdout_ticks"] = len(ticks)
        if not ticks:
            return
        ticks = np.asarray(ticks)[np.linspace(0, len(ticks) - 1, min(128, len(ticks))).round().astype(int)].tolist()
        prediction = self.policy_at(self.anchor_inputs(ticks))
        logits = torch.stack([x for x, _ in prediction]).split(self.student.sizes, -1)
        action = torch.as_tensor(self.replay.m["a"][ticks]).long()
        pause = torch.as_tensor(self.replay.m["pause_mask"][ticks]).bool()
        override = torch.as_tensor(self.replay.m["override_mask"][ticks]).bool()
        student_motor = torch.as_tensor(self.replay.m["scripted_source"][ticks]) == SCRIPTED_SOURCE.index("none")
        override = (override | student_motor[:, None]) & ~pause
        lp = self.student.logprob(logits, action, pause)
        correct = torch.stack([x.argmax(-1) == action[:, j] for j, x in enumerate(logits)], -1)
        active = override & (action != torch.as_tensor(self.student.neutral)[None])
        self.metrics.update(
            motor_holdout_sampled_ticks=len(ticks),
            motor_holdout_factors=int(override.sum()),
            motor_holdout_nll=float(-lp[override].mean()),
            motor_holdout_accuracy=float(correct[override].float().mean()),
            motor_holdout_action_accuracy=float((correct | ~override).all(-1).float().mean()),
            motor_holdout_active_factors=int(active.sum()),
            motor_holdout_active_accuracy=float(correct[active].float().mean()) if active.any() else None,
            motor_holdout_active_nll=float(-lp[active].mean()) if active.any() else None,
        )

    def refresh(self):
        acc = float(self.pair_hits) / max(1, self.pair_n)
        self.version = Version(self.assessor, next_w(self.version.w, acc, self.pair_n, **self.w_gate()))
        self.version_id += 1
        self.pair_hits = self.pair_n = 0

    def w_gate(self):
        s = self.cfg["potential"]["w_schedule"]
        return dict(gate=s["acc_pair_gate"], min_pairs=s["min_pairs"], step=s["step"])

    def cache_stats(self):
        out = dict(
            graph_count=len(self.graphs),
            core_graph_count=sum(k[0] == "core" for k in self.graphs),
            fp32_core_graph_count=sum(k[0] == "core" and k[2] is None for k in self.graphs),
            host_cache_bytes=sum(v.numel() * v.element_size() for v in self.host.values()),
            device_cache_bytes=sum(v.numel() * v.element_size() for v in self.devb.values()),
        )
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            out.update(
                cuda_allocated_bytes=torch.cuda.memory_allocated(self.device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(self.device),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                cuda_free_bytes=free,
                cuda_total_bytes=total,
            )
        return out

    def state_dict(self):
        if self.recovery is not None:
            return self.approved.state
        return dict(
            student=self.student.state_dict(),
            assessor=self.assessor.state_dict(),
            opt={k: o.state_dict() for k, o in self.opt.items()},
            v1_ema=self.v1_ema.state_dict(),
            v2_ema=self.v2_ema.state_dict(),
            mgr_ema=self.mgr_ema.state_dict(),
            psi_version=self.version.state_dict(),
            w_v=self.version.w,
            pairs=(float(self.pair_hits), self.pair_n),
            **{k: copy.deepcopy(getattr(self, k)) for k in STATE},
        )

    def load_state_dict(self, sd):
        self.recovery = None
        started = self.metrics.get("anchor_started", False)
        self.student.load_state_dict(sd["student"])
        self.assessor.load_state_dict(sd["assessor"])
        for k, o in self.opt.items():
            o.load_state_dict(copy.deepcopy(sd["opt"][k]) if self.device.type == "cpu" else sd["opt"][k])
        for m, k in ((self.v1_ema, "v1_ema"), (self.v2_ema, "v2_ema"), (self.mgr_ema, "mgr_ema")):
            m.load_state_dict(sd[k])
        self.version = Version(self.assessor, sd["w_v"])
        self.version.net.load_state_dict(sd["psi_version"])
        self.pair_hits, self.pair_n = sd["pairs"]
        for k in STATE:
            setattr(self, k, copy.deepcopy(sd.get(k)) if k == "plasticity_baseline" else copy.deepcopy(sd[k]))
        self.metrics["anchor_started"] = started or self.metrics.get("anchor_started", False)

    def anchor_inputs(self, steps):
        batches = []
        for off in range(0, len(steps), 16):
            ticks = np.asarray(steps[off : off + 16])
            starts = ticks // 16 * 16 - 64
            d = windows(self.replay, starts, 80)
            lab = self.providers["labels"](d, self.version, 64)
            goal = self.replay.goal_inputs(d["goal_instance_id"][:, 64:])
            d = {k: torch.as_tensor(v).to(self.device) for k, v in d.items()}
            lab = {k: torch.as_tensor(v).to(self.device) for k, v in lab.items()}
            batches.append((ticks, d, lab, torch.as_tensor(goal).to(self.device)))
        return batches

    @torch.no_grad()
    def policy_at(self, batches):
        st, result = self.student, []
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            for ticks, d, lab, goal in batches:
                with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                    torch.manual_seed(0)
                    o = self.burnin([(d, slice(None))], graph=False)
                u = torch.cat([o["hz"], o["s_prime"]], -1)[:, 64:]
                gc = st.goal(goal.float())
                plan, _, _ = self.plan(d, lab, gc, u, 64, st.n_loop)
                pi, v1, v2 = st.policy(u, plan, gc, d["flags"][:, 64:])
                j, ar = torch.as_tensor(ticks % 16, device=self.device), torch.arange(len(ticks), device=self.device)
                logits = torch.cat([x[ar, j] for x in pi], -1).float().cpu()
                values = ((twohot_decode(v1[ar, j]) + twohot_decode(v2[ar, j])) / 2).cpu()
                result.extend(zip(logits, values, strict=True))
        return result

    def anchor_check(self):
        records = self.providers.get("anchors", lambda: [])()
        started = bool(records) or self.metrics.get("anchor_started", False)
        records = [(s, t, inst) for s, t, inst in records if t >= 64 and t // 16 * 16 + 16 < len(self.replay)]
        ac = self.cfg["anchors"]
        held = [(s, t, inst) for s, t, inst in records if t % 9 == 0][: ac["holdout"]]
        if not held:
            self.metrics.update(
                anchor_started=started,
                anchor_measured=False,
                anchor_n=0,
                anchor_kl=None,
                anchor_baseline_kl=None,
                anchor_rise=None,
            )
            self.approved.blocked = started
            if not started:
                self.counters["anchor_checks"] += 1
                self.approved.accept(self, None)
            return not started
        self.anchor_refs = {t: self.anchor_refs[t] for _, t, _ in records if t in self.anchor_refs}
        chosen = [held[i] for i in self.rng.choice(len(held), min(len(held), ac["sample"]), replace=False)]
        ts = [t for _, t, _ in chosen]
        batch = self.anchor_inputs(ts)
        pool = np.arange(64, max(65, len(self.replay) - 32))
        cticks = self.rng.choice(pool, min(CONTROL_N, len(pool)), replace=False).tolist()
        control = self.anchor_inputs(cticks)
        now, now_c = self.policy_at(batch), self.policy_at(control)
        live = {k: v.detach().cpu().clone() for k, v in self.student.state_dict().items()}
        self.student.load_state_dict(self.approved.state["student"])
        missing = [(s, t, inst) for s, t, inst in records if t not in self.anchor_refs]
        for off in range(0, len(missing), 16):
            chunk = missing[off : off + 16]
            values = self.policy_at(self.anchor_inputs([t for _, t, _ in chunk]))
            for (schema, t, _), (_, value) in zip(chunk, values, strict=True):
                self.anchor_refs[t] = dict(
                    logits=torch.tensor(self.replay.m["logits"][t].astype(np.float32)),
                    V=float(value),
                    goal=self.replay.goal_inputs(int(self.replay.m["goal_instance_id"][t])).copy(),
                    schema=schema,
                    heldout=t % 9 == 0,
                )
        old, old_c = self.policy_at(batch), self.policy_at(control)
        self.student.load_state_dict(live)
        sizes, um = self.student.sizes, self.student.unimix
        masks = [self.replay.m["pause_mask"][t].astype(bool) for t in ts]
        cmasks = [self.replay.m["pause_mask"][t].astype(bool) for t in cticks]
        refs = [self.anchor_refs[t]["logits"] for t in ts]
        old_kl = [kl_factors(r, o, sizes, um, m) for r, (o, _), m in zip(refs, old, masks, strict=True)]
        new_kl = [kl_factors(r, n, sizes, um, m) for r, (n, _), m in zip(refs, now, masks, strict=True)]
        drift = [kl_factors(o, n, sizes, um, m) for (o, _), (n, _), m in zip(old, now, masks, strict=True)]
        cdrift = [kl_factors(o, n, sizes, um, m) for (o, _), (n, _), m in zip(old_c, now_c, cmasks, strict=True)]
        baseline, current = map(float, np.maximum(0, [np.mean(old_kl), np.mean(new_kl)]))
        da, dc, se = float(np.mean(drift)), float(np.mean(cdrift)), float(np.std(drift) / np.sqrt(len(drift)))
        finite = bool(np.isfinite([current, baseline, da, dc, se]).all())
        ok = finite and da <= ANCHOR_DRIFT_CAP and da <= (1 + ac["max_kl_rise"]) * dc + 2 * se + 1e-7
        forced = finite and not ok and self.anchor_fails >= 2
        ok, self.anchor_fails = ok or forced, 0 if ok or forced else self.anchor_fails + 1
        measured = dict(
            anchor_started=True,
            anchor_measured=True,
            anchor_kl=current,
            anchor_baseline_kl=baseline,
            anchor_rise=current - baseline,
            anchor_drift=da,
            control_drift=dc,
            anchor_se=se,
            anchor_ok=ok,
            anchor_forced=forced,
            anchor_n=len(ts),
            anchor_records=len(self.anchor_refs),
            anchor_holdout=sum(r["heldout"] for r in self.anchor_refs.values()),
        )
        self.metrics.update(measured)
        self.counters["anchor_checks"] += 1
        if ok:
            self.approved.accept(self, current)
        else:
            self.approved.reject(self)
            self.batch = None
            self.metrics.update(measured)
        self.metrics["anchor_restores"] = self.approved.restores
        return ok

    @torch.no_grad()
    def skill_probe(self):
        records = [(t, r) for t, r in self.anchor_refs.items() if not r["heldout"]]
        if not records:
            return
        result = [
            item
            for off in range(0, len(records), 16)
            for item in self.policy_at(self.anchor_inputs([t for t, _ in records[off : off + 16]]))
        ]
        scores, refs = {}, {}
        for (t, ref), (lg, _) in zip(records, result, strict=True):
            a = torch.tensor(self.replay.m["a"][t]).long()
            mask = torch.tensor(self.replay.m["pause_mask"][t]).bool()
            schema = ref["schema"]
            for source, table in ((lg, scores), (ref["logits"], refs)):
                lp = self.student.logprob(list(source.split(self.student.sizes)), a, mask)
                table.setdefault(schema, []).append(float(lp.sum() / (~mask).sum().clamp_min(1)))
        now = {s: float(np.mean(v)) for s, v in scores.items()}
        ratio = {s: float(np.exp(v - self.skill_scores.get(s, np.mean(refs[s])))) for s, v in now.items()}
        self.skill_scale = {s: 2.0 if v < 0.5 else 1.0 for s, v in ratio.items()}
        self.skill_scores, self.skill_probe_t = now, len(self.replay) / self.cfg["runtime"]["tick_hz"]
        self.metrics.update(skill_likelihood_ratio=ratio, skill_doubled=sum(v == 2 for v in self.skill_scale.values()))

    @torch.no_grad()
    def assessor_eval(self):
        cl = self.providers.get("labeled_holdout", lambda: None)()
        if cl is None:
            return
        clips, pairs = cl
        if clips is not None:
            c = {k: torch.as_tensor(v).to(self.device) for k, v in clips.items()}
            start, end = endpoints(self.assessor, c)
            a, b = c["pair_idx"].unbind(1)
            d, pref = end.sigmoid()[a] - end.sigmoid()[b], c["preferred"]
            valid = c["pair_valid"].bool()
            correct = torch.where(pref == 2, d.abs() < 0.1, (d > 0) == (pref == 0))
            self.pair_hits, self.pair_n = int(correct[valid].sum()), int(valid.sum())
            same = (c["within"] == 0) & (c["camera_only"] == 1)
            self.metrics.update(
                acc_pair=self.pair_hits / max(1, self.pair_n),
                camera_same_acc=float(((end.sigmoid() - start.sigmoid()).abs()[same] < 0.1).float().mean())
                if same.any()
                else 0.0,
            )
        if pairs is not None:
            p = {k: torch.as_tensor(v).to(self.device) for k, v in pairs.items()}
            yes = (
                self.assessor.kappa(p["f_before"], p["f_after"], p["goal_inputs"], p["dt"])
                .softmax(-1)[:, 1]
                .cpu()
                .numpy()
            )
            neg, pos = yes[pairs["answer"] == 0], yes[pairs["answer"] == 1]
            c = self.cfg["assessor"]["kappa"]
            tau = tau_from_fpr(neg, pos, c["fpr_target"], c["min_holdout_negatives"], c["min_recall"])
            self.metrics.update(
                tau_K=tau,
                kappa_validated=tau is not None,
                kappa_negatives=len(neg),
                kappa_fpr=float((neg >= tau).mean()) if tau is not None else None,
                kappa_recall=float((pos >= tau).mean()) if tau is not None else None,
            )

    @torch.no_grad()
    def semantic_eval(self):
        provider = self.providers.get("semantic_holdout")
        if provider is None:
            return
        data = provider()
        if data is None:
            return
        win, lab, switches = data
        st, bi, totals = self.student, self.lc["burnin"], np.zeros(5)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            for start in range(0, len(win["t"]), 4):
                sl = slice(start, start + 4)
                d = {k: torch.as_tensor(v[sl]).to(self.device) for k, v in win.items()}
                labels = {k: torch.as_tensor(v[sl]).to(self.device) for k, v in lab.items()}
                hz = self.burnin([(d, slice(None))], graph=False)["hz"][:, bi:]
                goal = self.replay.goal_inputs(win["goal_instance_id"][sl, bi:])
                g = torch.as_tensor(goal).to(self.device)
                lt = st.ledger(flat(labels["ledger_in"]), flat(labels["ledger_mask"]))
                n = hz.shape[0] * hz.shape[1]
                sem = st.sem_forward(
                    flat(hz),
                    flat(g)[..., :256],
                    lt,
                    flat(labels["ledger_flags"]),
                    torch.ones(n, 1, device=self.device, dtype=torch.bool),
                )
                iv, cv = (labels[k].flatten().bool() for k in ("intent_valid", "contract_valid"))
                values = (
                    F_.cosine_similarity(sem["intent"].float(), flat(labels["e_g_next"]).float())[iv].sum(),
                    (sem["type"].argmax(-1) == labels["type"].flatten())[cv].sum(),
                    (sem["success"].argmax(-1) == labels["succ"].flatten())[cv].sum(),
                    iv.sum(),
                    cv.sum(),
                )
                totals += torch.stack(values).float().cpu().numpy()
        self.metrics.update(
            intent_cos=float(totals[0] / max(1, totals[3])),
            intent_switches=int(switches),
            contract_type_acc=float(totals[1] / max(1, totals[4])),
            contract_success_acc=float(totals[2] / max(1, totals[4])),
        )

    @torch.no_grad()
    def ground_eval(self):
        data = self.providers.get("ground_holdout", lambda: None)()
        if data is None:
            return
        d = {k: torch.as_tensor(v).to(self.device) for k, v in data.items()}
        onehot = F_.one_hot(d["type"].long(), 8).float()
        lg, visible = self.student.grounder(d["F"], d["e_g"], onehot)
        pred, R, C = lg.argmax(-1), self.student.idm.rows, self.student.idm.cols
        yy, xx = torch.arange(R, device=self.device)[:, None], torch.arange(C, device=self.device)[None]
        mask = ((yy[None] - (pred // C)[:, None, None]).abs() <= 1) & (
            (xx[None] - (pred % C)[:, None, None]).abs() <= 1
        )
        mask = mask.flatten(1) & (visible.sigmoid() >= 0.5)[:, None]
        target = d["target"] > 0
        iou = (mask & target).sum(-1) / (mask | target).sum(-1).clamp_min(1)
        present = d.get("visible", torch.ones_like(iou)).bool()
        localized = present & target.any(-1)
        if localized.any():
            self.metrics["grounder_iou"] = float(iou[localized].mean())
        if "visible" in d:
            predicted = visible.sigmoid() >= 0.5
            self.metrics.update(
                grounder_presence_n=int(present.sum()),
                grounder_absence_n=int((~present).sum()),
                grounder_visibility_acc=float((predicted == present).float().mean()),
                grounder_presence_recall=float(predicted[present].float().mean()) if present.any() else None,
                grounder_absence_recall=float((~predicted[~present]).float().mean()) if (~present).any() else None,
            )

    def sidecar(self):
        side = dict(
            self.metrics,
            S=self.S,
            S_H=self.S_H,
            w_v=self.version.w,
            params=sum(p.numel() for p in self.student.parameters()),
            assessor_params=sum(p.numel() for p in self.assessor.parameters()),
            lambda_prior=self.lambda_prior,
            w_im=self.w_im,
            H_eff=self.H_eff,
            step=self.step,
            assessor_version=self.version_id,
            f_star=self.f_star,
            idm_acc=[] if self.idm_acc is None else [float(x) if np.isfinite(x) else None for x in self.idm_acc],
            idm_count=self.idm_count.tolist(),
            idm_armed=self.idm_armed,
            loc_cos=self.loc_cos,
            idm_updates=self.idm_steps,
        )
        return side

    def publish_blob(self):
        out = self.approved.publish()
        if out is None:
            self.counters["blocked_publishes"] += 1
        return out
