import copy
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F_
from torch import nn

from couch.assessor.psi_kappa import kappa_loss, psi_loss
from couch.assessor.versions import Version, next_w
from couch.learn import losses, rewards, vtrace
from couch.student.heads import twohot_ce, twohot_decode
from couch.student.model import PERCEPTION, flat, unflat

REWARD_KEYS = ("completion", "completion_paid", "life_lost", "reset", "r_root", "phi", "mask")
COLS = ("keep", "nxt", "r", "disc", "cont", "valid", "seg_end")
WIN = PERCEPTION + ("a", "t", "flags", "ambiguous", "mu_logprob", "macro", "goal_instance_id")
WM_LAB = ("ledger_in", "ledger_mask", "ledger_flags", "completion", "life_lost", "reset", "loc_target", "loc_valid")
SEM_LAB = ("patch_target", "visible", "ground_valid", "tnode_target", "tnode_valid", "e_g_next", "intent_valid")
SEM_LAB += ("type", "succ", "elem", "k", "k_valid", "contract_valid")
AC_LAB = ("dijkstra_next", "dijkstra_dist", "plan_valid", "nmask", "phi", "completion")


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


def bce(logit, target):
    return F_.binary_cross_entropy_with_logits(logit.float(), target.float())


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
                torch.autograd.grad([o for o in out if o.requires_grad], req, go, allow_unused=True)
    torch.cuda.current_stream().wait_stream(s)
    fwd, bwd, gin = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), ()
    with torch.cuda.graph(fwd, pool=pool, capture_error_mode="thread_local"), ac:
        out = fn(*ins)
    gout = [torch.empty_like(o) for o in out]
    if req:
        with torch.cuda.graph(bwd, pool=fwd.pool(), capture_error_mode="thread_local"):
            gin = torch.autograd.grad([o for o in out if o.requires_grad], req, gout, allow_unused=True)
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
    def __init__(self, student, assessor, replay, cfg, device, providers, graph=None):
        self.student, self.assessor, self.replay, self.cfg = student, assessor, replay, cfg
        self.device, self.providers = torch.device(device), providers
        self.lc = lc = cfg["learn"]
        o, w = lc["opt"], lc["loss_w"]
        self.w = dict(w, actor=w["real_ac"], critic=w["real_ac"], psi=1.0)
        self.gamma, self.lam = cfg["rewards"]["gamma_L"], lc["lambda"]
        self.groups = dict(student.groups(), ASSESSOR=list(assessor.parameters()))
        decay = decay_ids(student) | decay_ids(assessor)
        self.opt = {k: adamw(ps, o[f"lr_{k.lower()}"], o, decay) for k, ps in self.groups.items()}
        self.clip = {k: o["clip_wm"] if k == "WM" else o["clip_other"] for k in self.groups}
        self.v1_ema, self.v2_ema, self.mgr_ema = frozen(student.v1), frozen(student.v2), frozen(student.mgr)
        self.S, self.S_H, self.step = 1.0, float(cfg["manager"]["S_H_init"]), 0
        self.version, self.version_id = Version(assessor, cfg["potential"]["w_schedule"]["start"]), 0
        self.pair_hits = self.pair_n = 0
        self.rng, self.graphs, self.pending, self.open_starts = np.random.default_rng(0), {}, {}, None
        self.host, self.devb, self.stream = {}, {}, torch.cuda.Stream() if self.device.type == "cuda" else None
        self.pool, self.batch, self.n_sampled = ThreadPoolExecutor(1), None, 0
        if self.stream is not None:
            self.done, self.copied = torch.cuda.Event(), (torch.cuda.Event(), torch.cuda.Event())
        self.graph = self.device.type == "cuda" if graph is None else graph
        self.sw = dict(recent_s=int(lc["mixture_recent_min"] * 60), holdout_s=int(lc["holdout_recent_min"] * 60))
        self.sw["tick_hz"] = cfg["runtime"]["tick_hz"]
        self.idm_acc, self.loc_cos, self.f_star, self.f_star_t = None, None, -1, 0.0
        self.idm_chance = 1 / np.array(student.sizes)
        self.mempool = torch.cuda.graph_pool_handle() if self.graph else None
        self.params = list(student.parameters())

    def graphed(self, name, fn, params, d):
        if not self.graph:
            return fn(d)
        grad = torch.is_grad_enabled()
        keys, xs = pack(d)
        params = params if grad else []
        key = (name, grad, self.open_starts, *((tuple(x.shape), x.dtype) for x in xs))
        if key not in self.graphs:
            out_keys = []

            def run(*ys):
                o = fn(unpack(keys, ys))
                out_keys[:] = pack(o)[0]
                return pack(o)[1]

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
            Fb = rewards.shaping(lab["phi"][b][: T + 1], g, kind[:T])
            paid = lab.get("completion_paid", lab["completion"])
            args = (paid[b][:T], Fb, lab["r_root"][b][:T], lab["life_lost"][b][:T])
            r_l = rewards.compose(*args, 1.0, rw["root_in_local"], rw["death"])
            c["seg_id"][b], c["r_rl"][b] = seg, rewards.compose(*args, 0.0, rw["root_in_local"], rw["death"])
            rb, db, kb = rewards.carry_forward(r_l, lab["mask"][b][:T], seg[:T], g)
            n = len(kb)
            if n == 0:
                continue
            sk, span = seg[kb], np.rint(np.log(db) / np.log(g)).astype(np.int64)
            row = dict(keep=kb, nxt=kb + span, r=rb, disc=db, cont=kind[kb + span - 1] == 0, valid=np.ones(n, bool))
            row["seg_end"] = np.append(sk[1:] != sk[:-1], True)
            for k, v in row.items():
                c[k][b, :n] = v
        return c

    def sample(self):
        lc, cfg, pv, n = self.lc, self.cfg, self.providers, self.n_sampled % 2
        self.n_sampled += 1
        win = self.replay.sample_windows(lc["B"], lc["T"] + lc["T_extra"], lc["burnin"], self.rng, **self.sw)
        lab = pv["labels"](win, self.version)
        b = dict(d=win, lab=lab, rows=self.rows(win, {k: npy(lab[k]) for k in REWARD_KEYS if k in lab}))
        b["g"] = self.replay.goal_inputs(win["goal_instance_id"][:, lc["burnin"] :])
        at, cl, hb, kb = pv["attempts"](), pv["labeled"](), pv["hud"](), pv["skill"]()
        b.update(at=at, hb=hb, kb=kb and dict(d=kb[0], lab=kb[1]), cl=None)
        if kb:
            b["kb"]["g"] = self.replay.goal_inputs(kb[0]["goal_instance_id"][:, lc["skill_batch"]["burnin"] :])
        if cl:
            clips, pairs = cl
            pi, pref = npy(clips["pair_idx"]), npy(clips["preferred"])
            ho = npy(clips["pair_holdout"]).astype(bool) if "pair_holdout" in clips else np.zeros(len(pi), bool)
            clips = dict(clips, pair_idx=pi[~ho], preferred=pref[~ho], ho_idx=pi[ho], ho_pref=pref[ho])
            b["cl"] = dict(clips=clips, pairs=pairs)
        n_loop = int(self.rng.integers(1, cfg["student"]["planner"]["loops_train_max"] + 1))
        return dict(self.pin(b, ("b", n)), n_loop=n_loop, parity=n)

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
    def burnin(self, parts):
        def cat(k):
            return torch.cat([d[k][:, sl] for d, sl in parts])

        h0 = torch.cat([d["hz0"][:, : self.student.d_h] for d, _ in parts]).float()
        return self.graphed("core", self.core, [], dict({k: cat(k) for k in PERCEPTION + ("a", "t")}, h=h0))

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
        L["RL"] = twohot_ce(gc["R_L"][:, :T], d["r_rl"][:, :T]).mean()
        L["D"] = bce(gc["D_goal"][:, :T], comp)
        L["cont"] = bce(wm["cont_logit"][:, :T], 1 - torch.maximum(life, reset))
        L["loc"] = losses.cos_loss(wm["loc"][:, :T], d["loc_target"][:, :T], d["loc_valid"][:, :T])
        L["idm"] = losses.idm_loss(wm["idm_logits"], a[:, :T], amb[:, 1 : T + 1] == 0)
        L.update(self.sem(hz, x["F"], d["g_in"], gc["lt"], d))
        return dict(L, hz=hz, s_prime=gc["s_prime"], gctx=gc["gctx"])

    def sem(self, hz, F, g_in, lt, lab):
        st, cfg = self.student, self.cfg
        hz, g_in, lt = hz.detach().flatten(0, 1), g_in.flatten(0, 1).float(), lt.detach().flatten(0, 1)
        e_g, ty1h, lf = g_in[:, :256], g_in[:, 259:267], lab["ledger_flags"].flatten(0, 1).float()
        force = torch.rand(e_g.shape[0], 1, device=self.device) < cfg["student"]["contract_heads"]["student_forcing_p"]
        s = st.sem_forward(hz, F.flatten(0, 1), e_g, ty1h, lt, lf, force)
        fl = {k: lab[k].flatten(0, 1) for k in SEM_LAB}
        L = dict(
            ground=losses.ground_loss(
                s["ground_logits"], fl["patch_target"], s["visible"], fl["visible"], fl["ground_valid"]
            )
        )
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
        lp = st.logprob(pi, ak)
        log_ratio = (lp - d["mu_logprob"][ar, keep].float()).sum(-1).detach()
        with torch.no_grad():
            inst = d["goal_instance_id"]
            same = (inst[ar, nxt] == inst[ar, keep])[..., None]
            pb = torch.where(same, p[ar, nxt], p[ar, keep])
            xk = torch.cat([u[ar, keep], p[ar, keep], gctx[ar, keep], fl[ar, keep]], -1)
            xb = torch.cat([u[ar, nxt], pb, gctx[ar, keep], torch.where(same, fl[ar, nxt], fl[ar, keep])], -1)
            v1e, v2e = twohot_decode(self.v1_ema(xk)), twohot_decode(self.v2_ema(xk))
            vb = torch.minimum(twohot_decode(self.v1_ema(xb)), twohot_decode(self.v2_ema(xb)))
            v = (twohot_decode(V1[ar, keep]) + twohot_decode(V2[ar, keep])) / 2
            targets, adv = vtrace.vtrace(r, v, vb, log_ratio, cont, disc, seg_end, valid, self.lam)
        L["critic"] = vtrace.critic_loss(V1[ar, keep], V2[ar, keep], targets, v1e, v2e, valid)
        L["actor"] = vtrace.actor_loss(lp, st.entropy(pi).sum(-1), adv, S, valid, lc["entropy"])
        bc = lc["bc"]
        rise = (d["phi"][:, 1:] - d["phi"][:, :1]).max(1).values > bc["phi_rise"]
        rise = rise | d["completion"][:, :T].bool().any(1)
        m = valid & d["macro"][ar, keep].bool() & rise[:, None]
        wb = (bc["beta"] * adv / S).exp().clamp(max=bc["clip"])
        xd = torch.cat([u[ar, keep].detach(), p[ar, keep].detach(), gctx[ar, keep], fl[ar, keep]], -1)
        L["bc"] = -((wb * st.logprob(st.actor(xd), ak).sum(-1)) * m).sum() / m.sum().clamp(min=1)
        return dict(L, S=prange(targets, valid))

    def main(self, b, state):
        lc, d, lab, c = self.lc, b["d"], b["lab"], b["rows"]
        bi = lc["burnin"]
        w = {k: d[k][:, bi:] for k in WIN}
        wd = dict(w, **state, g_in=b["g"], seg_id=c["seg_id"], r_rl=c["r_rl"])
        wd.update({k: lab[k] for k in WM_LAB + SEM_LAB})
        o = self.graphed("wm", self.wm, self.params, wd)
        hz, s_prime, gctx = o.pop("hz").detach(), o.pop("s_prime"), o.pop("gctx")
        p, nl, dist = self.plan(d, lab, gctx, torch.cat([hz, s_prime.detach()], -1), bi, b["n_loop"])
        S = torch.full((), max(1.0, self.S), device=self.device)
        ad = dict(w, hz=hz, s_prime=s_prime, gctx=gctx, p=p, next_logits=nl, dist=dist, S=S)
        ad.update({k: c[k] for k in COLS}, **{k: lab[k] for k in AC_LAB})
        o2 = self.graphed("ac", self.ac, self.params, ad)
        self.pending["S"] = o2.pop("S")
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
        return {"cons": -st.logprob(st.actor(xd), d["a"][:, bi:].long()).sum(-1).mean()}

    def attempts(self, at, hz_s, hz_e):
        st = self.student
        lt_s = st.ledger(at["ledger_in_start"], at["ledger_mask_start"])
        with torch.no_grad():
            lt_e = st.ledger(at["ledger_in_end"], at["ledger_mask_end"])
            q1, q2, _, _ = self.mgr_ema(
                hz_e, at["desc_node_end"].float(), lt_e, at["ledger_flags_end"].float(), st.goal(at["cands"].float())
            )
            q = torch.minimum(twohot_decode(q1), twohot_decode(q2)).masked_fill(~at["cand_mask"].bool(), -torch.inf)
            q = q.max(1).values.nan_to_num(neginf=0.0)
            tau = at["tau"].float()
            y = at["R_root"].float() + (-tau / self.cfg["manager"]["gamma_H_seconds"]).exp() * at["c"].float() * q
            self.pending["S_H"] = prange(y, torch.ones_like(y, dtype=torch.bool))
        m = st.mgr_forward(
            hz_s, at["desc_node_start"], lt_s, at["ledger_flags_start"], st.goal(at["goal"].float()).detach()[:, None]
        )
        L = dict(qh=losses.qh_loss(m["Q_H1"][:, 0], m["Q_H2"][:, 0], y))
        L["succ"] = losses.succ_loss(m["P_succ"][:, 0], m["log_dur"][:, 0], at["outcome"].long(), tau)
        return L

    def labeled(self, clips, pairs):
        w, ac = self.w, self.cfg["assessor"]
        bp = ac["bootstrap_prior"]
        bw = bp["w"] * (not bp["first_hour_only"] or len(self.replay) < 3600 * self.cfg["runtime"]["tick_hz"])
        wts = {
            "end": w["psi_ordinal"],
            "pair": w["psi_pair"],
            "within": w["psi_within"],
            "camera": w["psi_camera"],
            "bootstrap": bw,
        }
        with torch.no_grad():
            f, n, k = clips["f"], clips["valid"].sum(1).long(), self.assessor.temb.shape[0]
            idx = (n[:, None] - k + torch.arange(k, device=f.device))[:, :, None].expand(-1, k, f.shape[2])
            p_end = self.assessor.psi(f.gather(1, idx), clips["goal_inputs"])
            a, b = clips["ho_idx"].unbind(1)
            self.pair_hits = self.pair_hits + ((p_end[a] > p_end[b]) == clips["ho_pref"].bool()).sum()
            self.pair_n += len(a)
        return dict(psi=psi_loss(self.assessor, clips, wts)[0], kappa=kappa_loss(self.assessor, pairs))

    def parts(self, b=None):
        b = b or self.h2d(self.sample())
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
        lc, d, at = self.lc, b["d"], b["at"]
        B = d["a"].shape[0]
        ds = [(d, slice(None, lc["burnin"]))] + ([(at["start"], slice(None)), (at["end"], slice(None))] if at else [])
        o = self.burnin(ds)
        state = dict(h=o["h"][:B], ring=tuple(x[:B] for x in o["ring"]))
        L = {}
        if at:
            Ba = at["start"]["a"].shape[0]
            L.update(self.attempts(at, o["hz"][B : B + Ba, -1], o["hz"][B + Ba :, -1]))
        if b["cl"]:
            L.update(self.labeled(b["cl"]["clips"], b["cl"]["pairs"]))
        if b["hb"]:
            hb = b["hb"]
            L["hud"] = losses.hud_loss(self.student.hud_forward(hb["crops"]), hb["vals"], hb["val_mask"], hb["is_bar"])
        if b["kb"]:
            L.update(self.skill(b["kb"]))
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
        if self.step % self.cfg["potential"]["version_refresh_updates"] == 0:
            self.refresh()
        return out

    def update(self):
        self.pending = {}
        b = self.batch or self.h2d(self.sample())
        if self.stream is not None:
            self.copied[self.n_sampled % 2].synchronize()
        fut = self.pool.submit(self.sample)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            L = self.parts(b)
        total = sum(self.w[k] * v for k, v in L.items())
        total.backward()
        out = dict(L, total=total, **self.step_groups(), **self.pending)
        self.batch = self.h2d(fut.result())
        if self.step % self.cfg["anchors"]["check_every_updates"] == 0:
            self.evaluate()
        out = dict(zip(out, torch.stack([v.detach().float() for v in out.values()]).tolist(), strict=True))
        ema = self.lc["return_norm"]["ema"]
        for k in ("S", "S_H"):
            if np.isfinite(out.get(k, np.nan)):
                setattr(self, k, ema * getattr(self, k) + (1 - ema) * out[k])
        out.update(S=self.S, S_H=self.S_H)
        return out

    @torch.no_grad()
    def holdout_eval(self, n_windows=8):
        st, lc, T, bi = self.student, self.lc, self.lc["T"], self.lc["burnin"]
        win = self.replay.sample_windows(n_windows, T + lc["T_extra"], bi, self.rng, **self.sw, holdout=True)
        lab = self.providers["labels"](win, self.version)
        d = {k: torch.as_tensor(win[k]).to(self.device) for k in PERCEPTION + ("a", "ambiguous", "hz0")}
        tgt, valid = (torch.as_tensor(lab[k][:, :T]).to(self.device) for k in ("loc_target", "loc_valid"))
        x = {k: d[k] for k in PERCEPTION}
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            h = st.wm_core({k: v[:, :bi] for k, v in x.items()}, d["a"][:, :bi], d["hz0"][:, : st.d_h].float())[-1]
            wm, _ = st.wm_forward({k: v[:, bi:] for k, v in x.items()}, d["a"][:, bi:], dict(h=h))
        a, ok = d["a"][:, bi : bi + T].long(), d["ambiguous"][:, bi + 1 : bi + T + 1] == 0
        nz = ok[..., None] & (a != torch.tensor(st.neutral, device=a.device))
        hit = [
            ((lg.argmax(-1) == a[..., f]) & nz[..., f]).sum() / nz[..., f].sum()
            for f, lg in enumerate(wm["idm_logits"])
        ]
        acc = torch.stack(hit).float().cpu().numpy()
        cos, v = F_.cosine_similarity(wm["loc"][:, :T].float(), tgt.float(), -1), valid.bool()
        return acc, cos[v].mean().item() if v.any() else float("nan")

    def evaluate(self):
        rc = self.cfg["runtime"]["controllability"]
        acc, lc = self.holdout_eval()
        if self.idm_acc is None:
            self.idm_acc = acc
        else:
            f, old = np.isfinite(acc), self.idm_acc
            self.idm_acc[f] = np.where(np.isfinite(old[f]), rc["ema"] * old[f] + (1 - rc["ema"]) * acc[f], acc[f])
        if np.isfinite(lc):
            self.loc_cos = lc if self.loc_cos is None else rc["ema"] * self.loc_cos + (1 - rc["ema"]) * lc
        due = self.f_star < 0 or time.time() - self.f_star_t >= rc["factor_reselect_min"] * 60
        if due and np.isfinite(self.idm_acc).any():
            self.f_star, self.f_star_t = int(np.nanargmax(self.idm_acc)), time.time()

    def refresh(self):
        acc = float(self.pair_hits) / max(1, self.pair_n)
        self.version = Version(self.assessor, next_w(self.version.w, acc, self.pair_n, **self.w_gate()))
        self.version_id += 1
        self.pair_hits = self.pair_n = 0

    def w_gate(self):
        s = self.cfg["potential"]["w_schedule"]
        return dict(gate=s["acc_pair_gate"], min_pairs=s["min_pairs"], step=s["step"])

    def state_dict(self):
        return dict(
            student=self.student.state_dict(),
            assessor=self.assessor.state_dict(),
            opt={k: o.state_dict() for k, o in self.opt.items()},
            v1_ema=self.v1_ema.state_dict(),
            v2_ema=self.v2_ema.state_dict(),
            mgr_ema=self.mgr_ema.state_dict(),
            psi_version=self.version.state_dict(),
            w_v=self.version.w,
            version_id=self.version_id,
            S=self.S,
            S_H=self.S_H,
            step=self.step,
            pairs=(float(self.pair_hits), self.pair_n),
        )

    def load_state_dict(self, sd):
        self.student.load_state_dict(sd["student"])
        self.assessor.load_state_dict(sd["assessor"])
        for k, o in self.opt.items():
            o.load_state_dict(sd["opt"][k])
        for m, k in ((self.v1_ema, "v1_ema"), (self.v2_ema, "v2_ema"), (self.mgr_ema, "mgr_ema")):
            m.load_state_dict(sd[k])
        self.version = Version(self.assessor, sd["w_v"])
        self.version.net.load_state_dict(sd["psi_version"])
        self.version_id, self.S, self.S_H, self.step = sd["version_id"], sd["S"], sd["S_H"], sd["step"]
        self.pair_hits, self.pair_n = sd["pairs"]

    def publish_blob(self):
        ps = [torch.cat([p.detach().reshape(-1) for p in m.parameters()]) for m in (self.student, self.assessor)]
        flat = torch.cat(ps).to(torch.bfloat16).cpu()
        side = dict(tau_K=None, kappa_validated=False, S=self.S, S_H=self.S_H, w_v=self.version.w, params=ps[0].numel())
        side["assessor_params"] = ps[1].numel()
        side.update(lambda_prior=self.cfg["manager"]["lambda_prior"]["start"], w_im=0.0, H_eff=0, step=self.step)
        side["assessor_version"] = self.version_id
        rc, f = self.cfg["runtime"]["controllability"], self.f_star
        acc = [] if self.idm_acc is None else [float(x) if np.isfinite(x) else None for x in self.idm_acc]
        armed = f >= 0 and acc[f] is not None and acc[f] >= rc["arm_at_idm_acc_x_chance"] * self.idm_chance[f]
        side.update(f_star=f, idm_acc=acc, idm_armed=bool(armed), loc_cos=self.loc_cos)
        return flat, side
