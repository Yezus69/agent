import torch
import torch.nn.functional as F_
from torch import nn

from couch.student.compressor import Compressor
from couch.student.goal_encoder import GoalEncoder
from couch.student.grounder import Grounder
from couch.student.heads import (
    IDM,
    ActorHead,
    AuxTrunk,
    Bern,
    Critic,
    Decoder,
    HUDHead,
    LedgerTokens,
    Loc,
    MgrHeads,
    SemHeads,
    TwoHotHead,
)
from couch.student.hudcnn import HUDCNN
from couch.student.kvring import KVRing
from couch.student.planner import Planner
from couch.student.rssm import RSSM, subfactors

GROUPS = {
    "WM": ["compressor", "rssm", "aux", "decoder", "r_l", "d_goal", "c_phys", "loc", "idm"],
    "MEM": ["ring"],
    "PLAN": ["planner"],
    "ACTOR": ["actor", "goal"],
    "CRITIC": ["v1", "v2"],
    "SEM": ["grounder", "sem", "hudcnn", "hud_head"],
    "MGR": ["ledger", "mgr"],
}
SIZES_57 = [
    ("HUDCNN", ["hudcnn"], 0.5),
    ("compressor + pools", ["compressor"], 10.0),
    ("posterior, prior, gru_in, LNGRU", ["rssm"], 74.8),
    ("KV ring", ["ring"], 4.5),
    ("planner", ["planner"], 10.0),
    ("aux trunk + decoder + WM heads", ["aux", "decoder", "r_l", "d_goal", "c_phys", "loc"], 20.1),
    ("IDM", ["idm"], 2.2),
    ("SEM: grounder, target-node, intent_next, contract", ["grounder", "sem"], 3.2),
    ("goal encoder + actor trunk + heads", ["goal", "actor"], 8.3),
    ("critics V1, V2", ["v1", "v2"], 15.7),
    ("MGR: ledger tokens + A_H + Q_H + P_succ", ["ledger", "mgr"], 6.0),
]


def split_logits(flat_logits, sizes):
    return list(flat_logits.split(sizes, -1))


def probs(logits, unimix):
    return F_.softmax(logits.float(), -1) * (1 - unimix) + unimix / logits.shape[-1]


def sample(logits, unimix=0.01, generator=None):
    a = []
    for p in (probs(x, unimix) for x in logits):
        u = torch.rand(p.shape, generator=generator, device=p.device).clamp_min(1e-20)
        a.append((p.log() - (-u.log()).log()).argmax(-1))
    return torch.stack(a, -1)


def logprob(logits, a, unimix=0.01):
    return torch.stack([probs(x, unimix).log().gather(-1, a[..., i, None])[..., 0] for i, x in enumerate(logits)], -1)


def entropy(logits, unimix=0.01):
    return torch.stack([-(p * p.log()).sum(-1) for p in (probs(x, unimix) for x in logits)], -1)


def flat(x):
    return x.reshape(-1, *x.shape[2:])


def unflat(x, B):
    return x.view(B, -1, *x.shape[1:])


class Student(nn.Module):
    def __init__(self, P, R, C, factors, cfg_student):
        super().__init__()
        c = cfg_student
        d, heads, width, depth = c["d"], c["heads"], c["trunk"]["width"], c["trunk"]["depth"]
        d_z = c["z"]["groups"] * c["z"]["classes"]
        d_hz, d_g, d_lt, bins = c["h"] + d_z, c["goal_encoder"]["out"], c["ledger_tokens"]["d"], c["twohot"]["bins"]
        d_pi = d_hz + d + d + d_g + c["flags_dim"]
        ai = c["action_init"]
        self.sizes, self.unimix, self.n_loop = subfactors(factors), c["z"]["unimix"], c["planner"]["loops_infer"]
        self.d_h, self.d_z = c["h"], d_z
        self.compressor = Compressor(P, R, C, d, c["n_queries"], c["compressor_blocks"], heads)
        self.rssm = RSSM(
            factors,
            c["h"],
            c["z"]["groups"],
            c["z"]["classes"],
            self.unimix,
            c["action_emb"]["per_subfactor"],
            c["action_emb"]["out"],
            2 * d,
        )
        self.aux = AuxTrunk(d_hz, width)
        self.decoder = Decoder(P, R, C, d, c["n_queries"], c["compressor_blocks"], heads, width)
        self.r_l, self.d_goal = TwoHotHead(width + d_g, width, bins), Bern(width + d_g, width)
        self.c_phys, self.loc = Bern(width), Loc(width, 256)
        self.idm = IDM(factors, 4 * d, width)
        self.ring = KVRing(d_hz, d, c["kv_ring"]["len"], c["kv_ring"]["heads"])
        self.planner = Planner(d, c["planner"]["layers_per_loop"], heads, c["planner"]["max_nodes"])
        self.goal = GoalEncoder(c["goal_encoder"]["in_dim"], d_g)
        self.actor = ActorHead(factors, d_pi, width, depth, tuple(ai["button_bias"]), ai["stick_center_bias"])
        self.v1, self.v2 = Critic(d_pi, width, depth, bins), Critic(d_pi, width, depth, bins)
        self.hudcnn, self.hud_head = HUDCNN(), HUDHead(out=bins + 1)
        self.grounder = Grounder(P, R, C, c["grounder"]["d"], c["grounder"]["blocks"])
        self.sem = SemHeads(width, d_g, d_lt, c["ledger_flags_dim"])
        self.ledger = LedgerTokens(520, d_lt)
        self.mgr = MgrHeads(d_hz, d, d + d_lt + d_lt + c["ledger_flags_dim"] + d_g, width)

    def groups(self):
        g = {k: [p for n in v for p in getattr(self, n).parameters()] for k, v in GROUPS.items()}
        assert sorted(id(p) for ps in g.values() for p in ps) == sorted(id(p) for p in self.parameters())
        return g

    def print_sizes(self):
        for name, mods, spec in SIZES_57:
            n = sum(p.numel() for m in mods for p in getattr(self, m).parameters()) / 1e6
            print(f"{name:52s} {n:7.2f}M  spec {spec:5.1f}M")
        total = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"{'total trainable (+ HUD head)':52s} {total:7.2f}M  spec 160.0M")

    def init_state(self, B, device):
        return dict(
            h=torch.zeros(B, self.d_h, device=device),
            z=torch.zeros(B, self.d_z, device=device),
            ring=self.ring.init_state(B, device),
            E_pool_prev=torch.zeros(B, 2 * self.compressor.d, device=device),
            t=torch.zeros(B, dtype=torch.long, device=device),
        )

    def compress(self, x):
        return self.compressor(x["F"], x["c"], x["hud_feat"], x["hud_mask"], x["tgt_feat"], x["tfeats"], x["tgt_mask"])

    def plan(self, p, gctx_sg, u_sg, n_loop):
        return self.planner(
            p["node_desc"].float(),
            p["node_feats"].float(),
            p["adj"],
            p["nmask"],
            p["desc_cur"].float(),
            p["desc_goal"].float(),
            gctx_sg,
            p["goal_is_place"].bool(),
            u_sg,
            n_loop,
        )

    @torch.no_grad()
    def step(self, x, state, generator=None):
        h = self.rssm.gru(state["h"], state["z"], self.rssm.action_emb(x["a_prev"].long()))
        E, E_pool = self.compress(x)
        z = self.rssm.sample(self.rssm.posterior(h, E_pool), generator)
        hz = torch.cat([h, z], -1)
        A = self.aux(hz)
        gctx = self.goal(x["goal_inputs"].float())
        s_prime, ring = self.ring.step(hz, state["t"], state["ring"])
        u = torch.cat([hz, s_prime], -1)
        p, _, _ = self.plan(x, gctx, u, self.n_loop)
        xa = torch.cat([u, p, gctx, x["flags"].float()], -1)
        ag = torch.cat([A, gctx], -1)
        lt = self.ledger(x["ledger_in"], x["ledger_mask"])
        e_g, lf = x["goal_inputs"][:, :256].float(), x["ledger_flags"].float()
        intent = self.sem(e_g, A, lt, lf, e_g)[1]
        tnode, intent, ty, su, el, k = self.sem(e_g, A, lt, lf, intent)
        out = dict(
            pi_logits=self.actor(xa),
            V1=self.v1(xa),
            V2=self.v2(xa),
            R_L=self.r_l(ag),
            D_goal=self.d_goal(ag)[:, 0],
            C_phys=self.c_phys(A)[:, 0],
            loc=self.loc(A),
            E_pool=E_pool,
            tnode=tnode,
            intent_next=intent,
            contract=(ty, su, el, k),
            hud=self.hud_head(x["hud_feat"].float()),
            idm_logits=self.idm(state["E_pool_prev"], E_pool),
            h=h,
            z=z,
        )
        state["h"].copy_(h)
        state["z"].copy_(z)
        for old, new in zip(state["ring"], ring, strict=True):
            old.copy_(new)
        state["E_pool_prev"].copy_(E_pool)
        state["t"].add_(1)
        return out, state

    def wm_forward(self, x, a, state):
        B = a.shape[0]
        E, E_pool = self.compress({k: flat(v) for k, v in x.items()})
        E_pool = unflat(E_pool, B)
        h, z, q_logits, p_logits, h_last = self.rssm.scan(state["h"], E_pool, a.long())
        hz = torch.cat([h, z], -1)
        A = self.aux(hz)
        F_hat, c_hat = self.decoder(flat(A))
        wm = dict(
            hz=hz,
            E_pool=E_pool,
            q_logits=q_logits,
            p_logits=p_logits,
            F_hat=unflat(F_hat, B),
            c_hat=unflat(c_hat, B),
            cont_logit=self.c_phys(A)[..., 0],
            loc=self.loc(A),
            idm_logits=self.idm(E_pool[:, :-1], E_pool[:, 1:]),
        )
        return wm, dict(state, h=h_last)

    def open_loop(self, h0, z0, a):
        h, out = self.rssm.gru(h0, z0, self.rssm.action_emb(a[:, 0].long())), []
        for k in range(a.shape[1]):
            z = self.rssm.sample(self.rssm.prior(h))
            out.append(self.decoder(self.aux(torch.cat([h, z], -1)))[0])
            if k + 1 < a.shape[1]:
                h = self.rssm.gru(h, z, self.rssm.action_emb(a[:, k + 1].long()))
        return torch.stack(out, 1)

    def goal_path(self, hz, t, goal_inputs, flags, planner, ledger_in, ledger_mask, ring_state, n_loop):
        B = hz.shape[0]
        gctx = self.goal(goal_inputs.float())
        hz_sg = hz.detach()
        s_prime, ring_state = self.ring(hz_sg, t, ring_state)
        u = torch.cat([hz_sg, s_prime], -1)
        planner = {k: flat(v) for k, v in planner.items()}
        p, next_logits, dist = self.plan(planner, flat(gctx.detach()), flat(u.detach()), n_loop)
        p, next_logits, dist = unflat(p, B), unflat(next_logits, B), dist.view(B, -1)
        xa = torch.cat([u, p, gctx, flags.float()], -1)
        xc = torch.cat([u, p.detach(), gctx.detach(), flags.float()], -1)
        ag = torch.cat([self.aux(hz), gctx.detach()], -1)
        out = dict(
            gctx=gctx,
            s_prime=s_prime,
            p=p,
            pi_logits=self.actor(xa),
            V1=self.v1(xc),
            V2=self.v2(xc),
            R_L=self.r_l(ag),
            D_goal=self.d_goal(ag)[..., 0],
            next_logits=next_logits,
            dist_symlog=dist,
            lt=unflat(self.ledger(flat(ledger_in), flat(ledger_mask)), B),
        )
        return out, ring_state

    def sem_forward(self, hz_sg, F, e_g, type_onehot, lt_sg, ledger_flags, e_g_in):
        ground_logits, visible = self.grounder(F.float(), e_g.float(), type_onehot.float())
        A_sg = self.aux(hz_sg).detach()
        tnode, intent, ty, su, el, k = self.sem(e_g.float(), A_sg, lt_sg, ledger_flags.float(), e_g_in)
        sem = dict(ground_logits=ground_logits, visible=visible, tnode=tnode, intent=intent)
        return dict(sem, type=ty, success=su, elem=el, k=k)

    def hud_forward(self, crops):
        return self.hud_head(self.hudcnn(crops))

    def mgr_forward(self, hz_sg, desc_node, lt, ledger_flags, gctx_cand_sg):
        q1, q2, p_succ, log_dur = self.mgr(hz_sg, desc_node.float(), lt, ledger_flags.float(), gctx_cand_sg)
        return dict(Q_H1=q1, Q_H2=q2, P_succ=p_succ, log_dur=log_dur)

    def split_logits(self, flat_logits):
        return split_logits(flat_logits, self.sizes)

    def sample(self, logits, generator=None):
        return sample(logits, self.unimix, generator)

    def logprob(self, logits, a):
        return logprob(logits, a, self.unimix)

    def entropy(self, logits):
        return entropy(logits, self.unimix)
