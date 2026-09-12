import copy

import numpy as np
import torch
import torch.nn.functional as F_
from torch import nn

from couch.assessor.psi_kappa import kappa_loss, psi_loss
from couch.assessor.versions import Version, next_w
from couch.learn import losses, rewards, vtrace
from couch.student.heads import twohot_ce, twohot_decode

PERCEPTION = ("F", "c", "hud_feat", "hud_mask", "tgt_feat", "tfeats", "tgt_mask")
REWARD_KEYS = ("completion", "life_lost", "reset", "r_root", "phi", "mask")


def decay_ids(module):
    return {id(m.weight) for m in module.modules() if isinstance(m, (nn.Linear, nn.Conv2d))}


def adamw(params, lr, o, decay):
    groups = [{"params": [p for p in params if (id(p) in decay) == d], "weight_decay": o["wd"] * d} for d in (1, 0)]
    opt = torch.optim.AdamW(groups, lr=lr, betas=tuple(o["betas"]), eps=o["eps"])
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


def leaves(args):
    return [x for a in args for x in (a if isinstance(a, tuple) else (a,))]


def clone(out):
    return out.clone() if torch.is_tensor(out) else tuple(clone(o) for o in out)


def detach(args):
    return tuple(a.detach().requires_grad_(a.requires_grad) if torch.is_tensor(a) else detach(a) for a in args)


class Wrap(nn.Module):
    def __init__(self, module, fn):
        super().__init__()
        self.module, self.fn = module, fn

    def forward(self, *args):
        with torch.autocast("cuda", enabled=False):
            return self.fn(self.module, *args)


def capture(module, fn, args, grad):
    run = Wrap(module, fn)
    if grad:
        torch.autograd.graph.set_override_stale_capture_stream(True)
        return torch.cuda.make_graphed_callables(run, detach(args))
    static, s = leaves(args), torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            run(*args)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run(*args)

    def replay(*xs):
        for dst, src in zip(static, leaves(xs), strict=True):
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
        g.replay()
        return clone(out)

    return replay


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
        self.rng, self.graphs, self.pending = np.random.default_rng(0), {}, {}
        if self.device.type == "cuda" if graph is None else graph:
            student.rssm.scan = lambda h0, E, a: self.graphed("scan", student.rssm, type(student.rssm).scan, h0, E, a)
            student.ring.forward = lambda hz, t, st: self.graphed(
                "ring", student.ring, type(student.ring).forward, hz, t, st
            )

    def graphed(self, name, module, fn, *args):
        grad = torch.is_grad_enabled()
        key = (name, grad, *(tuple(a.shape) for a in leaves(args)))
        if key not in self.graphs:
            self.graphs[key] = capture(module, fn, args, grad)
        return self.graphs[key](*args)

    def to(self, d):
        return {k: torch.as_tensor(v, device=self.device) for k, v in d.items()}

    @torch.no_grad()
    def latent(self, d, sl, h0):
        st = self.student
        a, t = d["a"][:, sl].long(), d["t"][:, sl]
        B, n = a.shape[:2]
        _, E = st.compress({k: d[k][:, sl].flatten(0, 1) for k in PERCEPTION})
        h, z, _, _, h_last = st.rssm.scan(h0.float(), E.view(B, n, -1), a)
        hz = torch.cat([h, z], -1)
        _, ring = st.ring(hz, t, st.ring.init_state(B, self.device))
        return hz, dict(st.init_state(B, self.device), h=h_last, ring=ring)

    def path(self, win, lab, burnin, n_loop):
        st, d = self.student, self.to(win)
        _, state = self.latent(d, slice(None, burnin), d["hz0"][:, : st.d_h])
        x = {k: d[k][:, burnin:] for k in PERCEPTION}
        a, t = d["a"][:, burnin:].long(), d["t"][:, burnin:]
        wm, _ = st.wm_forward(x, a, state)
        g_in = torch.as_tensor(self.replay.goal_inputs(win["goal_instance_id"][:, burnin:]), device=self.device)
        planner = dict(
            node_desc=lab["node_desc"],
            node_feats=d["planner_feats"][:, burnin:],
            adj=d["planner_adj"][:, burnin:],
            nmask=lab["nmask"],
            desc_cur=d["desc"][:, burnin:],
            desc_goal=lab["desc_goal"],
            goal_is_place=lab["goal_is_place"],
        )
        flags = d["flags"][:, burnin:]
        gc, _ = st.goal_path(
            wm["hz"], t, g_in, flags, planner, lab["ledger_in"], lab["ledger_mask"], state["ring"], n_loop
        )
        return dict(d, x=x, a=a, flags=flags, g_in=g_in, wm=wm, gc=gc, seg_in=slice(burnin, None))

    def main(self, win, lab):
        st, lc, cfg, T = self.student, self.lc, self.cfg, self.lc["T"]
        lab_np, lab = {k: npy(lab[k]) for k in REWARD_KEYS}, self.to(lab)
        p = self.path(
            win, lab, lc["burnin"], int(self.rng.integers(1, cfg["student"]["planner"]["loops_train_max"] + 1))
        )
        x, a, wm, gc, hz = p["x"], p["a"], p["wm"], p["gc"], p["wm"]["hz"]
        B = a.shape[0]
        ar = torch.arange(B, device=self.device)[:, None]
        amb = p["ambiguous"][:, p["seg_in"]]
        L = dict(pred=losses.pred_loss(wm["F_hat"], x["F"], wm["c_hat"], x["c"]))
        L["dyn"], L["rep"] = losses.kl_balanced(wm["q_logits"], wm["p_logits"], lc["free_bits"], st.unimix)
        inst = win["goal_instance_id"][:, lc["burnin"] :]
        rows = []
        rw = cfg["rewards"]
        for b in range(B):
            seg, kind = rewards.segments(inst[b], *(lab_np[k][b] for k in ("completion", "life_lost", "reset")))
            Fb = rewards.shaping(lab_np["phi"][b][: T + 1], self.gamma, kind[:T])
            args = (lab_np["completion"][b][:T], Fb, lab_np["r_root"][b][:T], lab_np["life_lost"][b][:T])
            r_l = rewards.compose(*args, 1.0, rw["root_in_local"], rw["death"])
            r_rl = rewards.compose(*args, 0.0, rw["root_in_local"], rw["death"])
            rows.append((seg, kind, r_rl, *rewards.carry_forward(r_l, lab_np["mask"][b][:T], seg[:T], self.gamma)))
        seg_id = torch.as_tensor(np.stack([r[0] for r in rows]), device=self.device)
        r_rl = torch.as_tensor(np.stack([r[2] for r in rows]), device=self.device).float()
        K = lc["open_loop"]["K"]
        ts = torch.linspace(0, T - K, 4, device=self.device).round().long().unique()
        idx = ts[:, None] + torch.arange(K + 1, device=self.device)
        F_hat = st.open_loop(
            hz[:, ts, : st.d_h].flatten(0, 1), hz[:, ts, st.d_h :].flatten(0, 1), a[:, idx[:, :K]].flatten(0, 1)
        )
        ok = (amb[:, idx[:, 1:]] == 0).cumprod(-1).bool() & (seg_id[:, idx[:, 1:]] == seg_id[:, idx[:, :1]])
        L["open"] = losses.open_loop_loss(
            F_hat, x["F"][:, idx[:, 1:]].flatten(0, 1), ok.flatten(0, 1), lc["open_loop"]["decay"]
        )
        comp, life, reset = (lab[k][:, :T].float() for k in ("completion", "life_lost", "reset"))
        L["RL"] = twohot_ce(gc["R_L"][:, :T], r_rl[:, :T]).mean()
        L["D"] = bce(gc["D_goal"][:, :T], comp)
        L["cont"] = bce(wm["cont_logit"][:, :T], 1 - torch.maximum(life, reset))
        L["loc"] = losses.cos_loss(wm["loc"][:, :T], lab["loc_target"][:, :T], lab["loc_valid"][:, :T])
        L["idm"] = losses.idm_loss(wm["idm_logits"], a[:, :T], amb[:, 1 : T + 1] == 0)
        nl = gc["next_logits"].clamp(min=-1e4).flatten(0, 1)
        pv = (lab["plan_valid"].bool() & lab["nmask"].bool().any(-1)).flatten()
        dn, dd, ds = lab["dijkstra_next"].long().flatten(), lab["dijkstra_dist"].flatten(), gc["dist_symlog"].flatten()
        L["plan"] = losses.plan_loss(nl, dn, ds, dd, pv)
        L.update(self.sem(p, lab))
        keep = torch.zeros(B, T, dtype=torch.long, device=self.device)
        cols = dict(keep=keep, nxt=keep.clone(), r=keep.float(), disc=keep.float() + 1, cont=keep.float() + 1)
        cols.update(valid=keep.bool(), seg_end=keep.bool())
        for b, (seg, kind, _, rb, db, kb) in enumerate(rows):
            n = len(kb)
            if n == 0:
                continue
            sk, span = seg[kb], np.rint(np.log(db) / np.log(self.gamma)).astype(np.int64)
            row = dict(keep=kb, nxt=kb + span, r=rb, disc=db, cont=kind[kb + span - 1] == 0, valid=np.ones(n, bool))
            row["seg_end"] = np.append(sk[1:] != sk[:-1], True)
            for k, v in row.items():
                cols[k][b, :n] = torch.as_tensor(v, device=self.device)
        nxt, r, disc, cont, valid, seg_end = (cols[k] for k in ("nxt", "r", "disc", "cont", "valid", "seg_end"))
        pi = [lg[ar, keep] for lg in gc["pi_logits"]]
        ak = a[ar, keep]
        lp = st.logprob(pi, ak)
        log_ratio = (lp - p["mu_logprob"][ar, keep].float()).sum(-1).detach()
        u, fl = torch.cat([hz, gc["s_prime"]], -1), p["flags"].float()
        with torch.no_grad():
            inst_t = torch.as_tensor(inst, device=self.device)
            same = (inst_t[ar, nxt] == inst_t[ar, keep])[..., None]
            pb = torch.where(same, gc["p"][ar, nxt], gc["p"][ar, keep])
            xk = torch.cat([u[ar, keep], gc["p"][ar, keep], gc["gctx"][ar, keep], fl[ar, keep]], -1)
            xb = torch.cat([u[ar, nxt], pb, gc["gctx"][ar, keep], torch.where(same, fl[ar, nxt], fl[ar, keep])], -1)
            v1e, v2e = twohot_decode(self.v1_ema(xk)), twohot_decode(self.v2_ema(xk))
            vb = torch.minimum(twohot_decode(self.v1_ema(xb)), twohot_decode(self.v2_ema(xb)))
            v = (twohot_decode(gc["V1"][ar, keep]) + twohot_decode(gc["V2"][ar, keep])) / 2
            targets, adv = vtrace.vtrace(r, v, vb, log_ratio, cont, disc, seg_end, valid, self.lam)
            self.pending["S"] = prange(targets, valid)
        L["critic"] = vtrace.critic_loss(gc["V1"][ar, keep], gc["V2"][ar, keep], targets, v1e, v2e, valid)
        L["actor"] = vtrace.actor_loss(lp, st.entropy(pi).sum(-1), adv, self.S, valid, lc["entropy"])
        bc = lc["bc"]
        rise = ((lab["phi"][:, 1:] - lab["phi"][:, :1]).max(1).values > bc["phi_rise"]) | comp.bool().any(1)
        m = valid & p["macro"][ar, keep].bool() & rise[:, None]
        wb = (bc["beta"] * adv / max(1.0, self.S)).exp().clamp(max=bc["clip"])
        xd = torch.cat([u[ar, keep].detach(), gc["p"][ar, keep].detach(), gc["gctx"][ar, keep], fl[ar, keep]], -1)
        L["bc"] = -((wb * st.logprob(st.actor(xd), ak).sum(-1)) * m).sum() / m.sum().clamp(min=1)
        return L

    def sem(self, p, lab):
        st, cfg = self.student, self.cfg
        hz, gc, g_in = p["wm"]["hz"].detach().flatten(0, 1), p["gc"], p["g_in"].flatten(0, 1).float()
        e_g, ty1h, lt = g_in[:, :256], g_in[:, 259:267], gc["lt"].detach().flatten(0, 1)
        lf = lab["ledger_flags"].flatten(0, 1).float()
        s = st.sem_forward(hz, p["x"]["F"].flatten(0, 1), e_g, ty1h, lt, lf, e_g)
        fl = {k: v.flatten(0, 1) for k, v in lab.items() if v.dim() >= 2 and v.shape[:2] == p["wm"]["hz"].shape[:2]}
        L = dict(
            ground=losses.ground_loss(
                s["ground_logits"], fl["patch_target"], s["visible"], fl["visible"], fl["ground_valid"]
            )
        )
        L["tnode"] = losses.cos_loss(s["tnode"], fl["tnode_target"], fl["tnode_valid"])
        L["intent"] = losses.cos_loss(s["intent"], fl["e_g_next"], fl["intent_valid"])
        force = torch.rand(e_g.shape[0], 1, device=self.device) < cfg["student"]["contract_heads"]["student_forcing_p"]
        _, _, ty, su, el, k = st.sem(e_g, st.aux(hz).detach(), lt, lf, torch.where(force, s["intent"].detach(), e_g))
        tg = (fl["type"].long(), fl["succ"].long(), fl["elem"].long(), fl["k"], fl["k_valid"], fl["contract_valid"])
        L["contract"] = losses.contract_loss(ty, su, el, k, *tg)
        return L

    def skill(self, win, lab):
        p = self.path(win, self.to(lab), self.lc["skill_batch"]["burnin"], self.student.n_loop)
        st, gc = self.student, p["gc"]
        u = torch.cat([p["wm"]["hz"], gc["s_prime"]], -1).detach()
        xd = torch.cat([u, gc["p"].detach(), gc["gctx"], p["flags"].float()], -1)
        return {"cons": -st.logprob(st.actor(xd), p["a"]).sum(-1).mean()}

    def attempts(self, at):
        st, s, e = self.student, self.to(at["start"]), self.to(at["end"])
        at = self.to({k: v for k, v in at.items() if k not in ("start", "end")})
        hz_s = self.latent(s, slice(None), s["hz0"][:, : st.d_h])[0][:, -1]
        hz_e = self.latent(e, slice(None), e["hz0"][:, : st.d_h])[0][:, -1]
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
        w, ac, clips, pairs = self.w, self.cfg["assessor"], self.to(clips), self.to(pairs)
        bp = ac["bootstrap_prior"]
        bw = bp["w"] * (not bp["first_hour_only"] or len(self.replay) < 3600 * self.cfg["runtime"]["tick_hz"])
        wts = {
            "end": w["psi_ordinal"],
            "pair": w["psi_pair"],
            "within": w["psi_within"],
            "camera": w["psi_camera"],
            "bootstrap": bw,
        }
        pi, pref = clips["pair_idx"], clips["preferred"]
        ho = clips.get("pair_holdout", torch.zeros(len(pi), dtype=torch.bool, device=pi.device)).bool()
        with torch.no_grad():
            f, n, k = clips["f"], clips["valid"].sum(1).long(), self.assessor.temb.shape[0]
            idx = (n[:, None] - k + torch.arange(k, device=f.device))[:, :, None].expand(-1, k, f.shape[2])
            p_end = self.assessor.psi(f.gather(1, idx), clips["goal_inputs"])
            a, b = pi[ho].unbind(1)
            self.pair_hits = self.pair_hits + ((p_end[a] > p_end[b]) == pref[ho].bool()).sum()
            self.pair_n += int(ho.sum())
        clips = dict(clips, pair_idx=pi[~ho], preferred=pref[~ho])
        return dict(psi=psi_loss(self.assessor, clips, wts)[0], kappa=kappa_loss(self.assessor, pairs))

    def parts(self):
        lc, cfg = self.lc, self.cfg
        win = self.replay.sample_windows(
            lc["B"],
            lc["T"] + lc["T_extra"],
            lc["burnin"],
            self.rng,
            recent_s=int(lc["mixture_recent_min"] * 60),
            holdout_s=int(lc["holdout_recent_min"] * 60),
            tick_hz=cfg["runtime"]["tick_hz"],
        )
        L = {}
        at = self.providers["attempts"]()
        if at is not None:
            L.update(self.attempts(at))
        cl = self.providers["labeled"]()
        if cl is not None:
            L.update(self.labeled(*cl))
        hb = self.providers["hud"]()
        if hb is not None:
            hb = self.to(hb)
            L["hud"] = losses.hud_loss(self.student.hud_forward(hb["crops"]), hb["vals"], hb["val_mask"], hb["is_bar"])
        kb = self.providers["skill"]()
        if kb is not None:
            L.update(self.skill(*kb))
        L.update(self.main(win, self.providers["labels"](win, self.version)))
        return L

    def step_groups(self):
        o, out = self.lc["opt"], {}
        scale = min(1.0, (self.step + 1) / o["warmup"])
        for k, opt in self.opt.items():
            out[f"gnorm_{k}"] = nn.utils.clip_grad_norm_(self.groups[k], self.clip[k])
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
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False):
            L = self.parts()
        total = sum(self.w[k] * v for k, v in L.items())
        total.backward()
        out = dict(L, total=total, **self.step_groups(), **self.pending)
        out = dict(zip(out, torch.stack([v.detach().float() for v in out.values()]).tolist(), strict=True))
        ema = self.lc["return_norm"]["ema"]
        for k in ("S", "S_H"):
            if np.isfinite(out.get(k, np.nan)):
                setattr(self, k, ema * getattr(self, k) + (1 - ema) * out[k])
        out.update(S=self.S, S_H=self.S_H)
        return out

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
        flat = torch.cat([p.detach().reshape(-1) for p in self.student.parameters()]).to(torch.bfloat16).cpu()
        side = dict(tau_K=None, kappa_validated=False, S=self.S, S_H=self.S_H, w_v=self.version.w, params=flat.numel())
        side.update(lambda_prior=self.cfg["manager"]["lambda_prior"]["start"], w_im=0.0, H_eff=0, step=self.step)
        side["assessor_version"] = self.version_id
        return flat, side
