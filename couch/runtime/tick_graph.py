import numpy as np
import torch
import torch.nn.functional as tf

from couch.runtime.publish import state_tensors
from couch.student.heads import twohot_decode
from couch.student.model import logprob, sample


class TickGraph:
    def __init__(self, actor):
        self.a = actor
        dev, enc, cfg = actor.device, actor.enc, actor.cfg
        self.rgb = torch.zeros(1, *enc.hw, 3, dtype=torch.uint8, device=dev)
        self.image_mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.image_std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        self.crops = torch.zeros(1, 8, 3, 64, 64, dtype=torch.uint8, device=dev)
        self.ready = torch.zeros((), device=dev)
        self.mu_p, self.mu_c, self.mu_m = [torch.zeros(768, device=dev) for _ in range(3)]
        self.W_p, self.W_c, self.W_m = [torch.zeros(768, n, device=dev) for n in (128, 192, 64)]
        self.tick = torch.zeros((), dtype=torch.long, device=dev)
        self.views = torch.zeros(cfg["map"]["max_nodes"], cfg["map"]["max_views"], 256, device=dev)
        self.view_mask = torch.zeros(self.views.shape[:2], dtype=torch.bool, device=dev)
        self.hud_vals, self.hud_mask = torch.zeros(8, device=dev), torch.zeros(8, device=dev)
        self.tail = torch.zeros(4, device=dev)
        self.window = torch.zeros(8, 340, device=dev)
        self.before = torch.zeros_like(self.window)
        self.dt = torch.zeros(1, device=dev)
        self.exposure = torch.zeros(len(actor.sizes), dtype=torch.long, device=dev)
        self.ambiguous = torch.zeros((), dtype=torch.bool, device=dev)
        self.pause = torch.zeros(1, len(actor.sizes), dtype=torch.bool, device=dev)
        self.candidates = torch.zeros(1, cfg["manager"]["max_candidates"], 945, device=dev)
        self.map_ids = np.full(len(self.views), -1, np.int64)
        self.map_prior = torch.zeros(len(self.views), device=dev)
        self.map_near = torch.zeros(len(self.views), dtype=torch.bool, device=dev)
        self.map_current = torch.zeros(1, dtype=torch.long, device=dev)
        self.map_mode = torch.zeros((), dtype=torch.long, device=dev)
        self.map_tau = torch.ones((), device=dev)
        self.loc_enabled = torch.zeros((), device=dev)
        self.loc_prev = torch.zeros(256, device=dev)
        self.mgr_desc = torch.zeros(1, 256, device=dev)
        self.effect_reset = torch.zeros((), dtype=torch.uint8, device=dev)
        self.rgb_state = torch.zeros(16, device=dev)
        self.rgb_hist = torch.zeros(50, device=dev)
        self.rgb_counts = torch.tensor([8, 3, 12, 11], device=dev)
        names = (
            "rgb crops ready mu_p mu_c mu_m W_p W_c W_m tick views view_mask hud_vals hud_mask tail before dt "
            "exposure ambiguous pause candidates map_prior map_near map_current map_mode map_tau loc_enabled "
            "mgr_desc effect_reset rgb_state rgb_hist"
        ).split()
        self.uploads = {
            k: (getattr(self, k), torch.zeros_like(getattr(self, k), device="cpu", pin_memory=True)) for k in names
        }
        self.h = {k: host for k, (_, host) in self.uploads.items()}
        actor.cpu = {
            k: torch.zeros_like(v, device="cpu", pin_memory=True)
            for k, v in actor.x.items()
            if k not in ("F", "c", "desc_cur", "hud_feat", "tgt_feat", "tfeats", "tgt_mask")
        }
        self.uploads.update({"x_" + k: (actor.x[k], v) for k, v in actor.cpu.items()})
        self.out, self.ranges = {}, {}
        stream = torch.cuda.Stream(dev, priority=-1)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream), torch.no_grad(), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            for _ in range(3):
                self.forward()
        torch.cuda.current_stream(dev).wait_stream(stream)
        offset = 0
        for key, value in self.out.items():
            self.ranges[key] = (slice(offset, offset + value.numel()), value.shape)
            offset += value.numel()
        self.host = torch.empty(offset, pin_memory=True)
        self.graph = torch.cuda.CUDAGraph()
        self.graph.register_generator_state(actor.gen)
        with (
            torch.cuda.graph(self.graph, stream=stream),
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, cache_enabled=False),
        ):
            self.forward()
            self.packed = torch.cat([v.float().reshape(-1) for v in self.out.values()])
            self.host.copy_(self.packed, non_blocking=True)
        self.syncs = 0

    def warmup(self):
        for _ in range(8):
            self.graph.replay()
        for value in state_tensors(self.a.state):
            value.zero_()
        self.window.zero_()
        self.loc_prev.zero_()
        self.a.effects.reset()
        self.a.tracker.clear_all()
        self.a.tracker.counters.zero_()
        torch.cuda.current_stream().synchronize()

    def forward(self):
        a, x = self.a, self.a.x
        for dst, host in self.uploads.values():
            dst.copy_(host, non_blocking=True)
        raw, cls = a.enc((self.rgb.permute(0, 3, 1, 2).float() / 255 - self.image_mean) / self.image_std)
        raw = raw.float()
        with torch.autocast("cuda", enabled=False):
            F = ((raw - self.mu_p) @ self.W_p) * self.ready
            c = ((cls.float() - self.mu_c) @ self.W_c) * self.ready
            desc = tf.normalize(torch.cat([c, (raw.mean(1) - self.mu_m) @ self.W_m], -1), dim=-1) * self.ready
        motion = (F - a.state["F_prev"]).square().sum((-1, -2)).sqrt()
        x["F"].copy_(F)
        x["c"].copy_(c)
        x["desc_cur"].copy_(desc)
        x["hud_feat"].copy_(a.student.hudcnn(self.crops))
        template, target, active = a.tracker.update(F[0], self.tick)
        if a.rgb_tracker is not None:
            before = a.tracker.s[0].index_select(0, self.rgb_counts)
            after = self.rgb_state.index_select(0, self.rgb_counts)
            a.tracker.counters.add_(after * after[0] - before * before[0])
            a.tracker.s[0].copy_(self.rgb_state)
            a.tracker.hist[0].copy_(self.rgb_hist)
            target, active = a.tracker.s[:, :8], a.tracker.s[:, 8].to(torch.uint8)
        x["tgt_feat"][0].copy_(template)
        x["tfeats"][0].copy_(target)
        x["tgt_mask"][0].copy_(active)
        x["flags"][:, 8:16].copy_(target[0])
        x["flags"][:, 23].copy_(((target[:3, 3] == 0) & active[:3].bool()).sum() / 3)
        x["flags"][:, 24].copy_(((target[3:, 3] == 0) & active[3:].bool()).sum() / 3)
        cos = (self.views.reshape(-1, 256) @ desc[0].float()).view_as(self.view_mask)
        cos = cos.masked_fill(~self.view_mask, -2)
        rawscore, vi = cos.max(1)
        score = (
            rawscore
            + self.map_prior
            + a.cfg["map"]["lochead_weight"] * self.loc_enabled * (self.views[:, 0] @ self.loc_prev)
        )
        score = score.masked_fill(~self.view_mask.any(1), -torch.inf)
        translation = score.argmax()
        translation = torch.where(score.gather(0, translation.reshape(1))[0] >= self.map_tau, translation, -1)
        camera = rawscore.masked_fill(~self.map_near, -torch.inf).argmax()
        current = self.map_current[0]
        camera = torch.where(
            (rawscore.gather(0, camera.reshape(1))[0] >= self.map_tau)
            & (
                rawscore.gather(0, camera.reshape(1))[0]
                >= rawscore.gather(0, current.reshape(1))[0]
                + a.cfg["map"]["camera_only_ticks"]["neighbour_switch_margin"]
            ),
            camera,
            current,
        )
        winner = torch.where(self.map_mode == 2, camera, torch.where(self.map_mode == 1, translation, current))
        selected = torch.stack([winner, vi.gather(0, winner.clamp_min(0).reshape(1))[0]])
        a.out, _ = a.student.step(x, a.state, a.gen)
        o = a.out
        self.loc_prev.copy_(o["loc"][0])
        act = sample(o["pi_logits"], a.student.unimix, a.gen, pause_mask=self.pause)
        onehot = tf.one_hot(o["contract"][0].argmax(-1), 8).float()
        ground, visible = a.student.grounder(x["F"], o["intent_next"].float(), onehot)
        gc = a.student.goal(self.candidates)
        lt = a.student.ledger(x["ledger_in"], x["ledger_mask"])
        mgr = a.student.mgr_forward(torch.cat([o["h"], o["z"]], -1), self.mgr_desc, lt, x["ledger_flags"].float(), gc)
        hv = self.hud_vals.sign() * self.hud_vals.abs().log1p() * self.hud_mask
        f = torch.cat([c[0], template[0].float(), target[0], hv, self.tail])
        self.window.copy_(torch.cat([self.window[1:], f[None]]))
        psi = a.assessor.psi(self.window[None], x["goal_inputs"]) if a.assessor is not None else self.ready * 0
        kappa = (
            a.assessor.kappa(self.before[None], self.window[None], x["goal_inputs"], self.dt).softmax(-1)
            if a.assessor is not None
            else torch.zeros(1, 3, device=a.device)
        )
        a.effects.update(target[0], active[0], self.exposure, self.ambiguous, self.effect_reset, a.tracker.s[0, 11])
        index = (self.tick % a.ring.L).reshape(1)
        for key, dst in a.ring.x.items():
            dst.index_copy_(0, index, x[key])
        h = o["hud"][0].float()
        hp = h[:, :-1].softmax(-1)
        self.out = dict(
            F=F,
            c=c,
            desc=desc,
            hud_feat=x["hud_feat"],
            tgt_feat=template,
            tfeats=target,
            tgt_mask=active,
            tracker=a.tracker.s,
            tracker_hist=a.tracker.hist,
            tracker_counts=a.tracker.counters,
            cos=cos,
            selected=selected,
            a=act,
            logits=torch.cat(o["pi_logits"], -1),
            mu=logprob(o["pi_logits"], act, a.student.unimix, pause_mask=self.pause),
            h=o["h"],
            z=o["z"],
            loc=o["loc"],
            intent=o["intent_next"],
            tnode=o["tnode"],
            contract=torch.cat([*o["contract"][:3], o["contract"][3][:, None]], -1),
            ground=ground,
            visible=visible.sigmoid(),
            V=torch.stack([twohot_decode(o[k]) for k in ("V1", "V2")]),
            Q=torch.minimum(twohot_decode(mgr["Q_H1"]), twohot_decode(mgr["Q_H2"])),
            succ=mgr["P_succ"].float().softmax(-1)[..., 0],
            flags=x["flags"],
            psi=psi,
            kappa=kappa,
            f=f,
            hud_value=twohot_decode(h[:, :-1]),
            hud_bar=h[:, -1].sigmoid(),
            hud_entropy=-(hp * hp.clamp_min(1e-9).log()).sum(-1),
            idm=torch.cat(o["idm_logits"], -1),
            motion=motion,
            effects=a.effects.estimate(),
            effect_count=a.effects.count,
            effect_streak=a.effects.streak,
            trusted=a.effects.trusted,
            camera=a.effects.camera(),
            trust_resets=a.effects.resets,
        )

    def pca(self, pca):
        for key in ("mu_p", "mu_c", "mu_m", "W_p", "W_c", "W_m"):
            self.h[key].copy_(getattr(pca, key).cpu())
        self.h["ready"].fill_(1)

    def map(self, topo):
        alive = np.flatnonzero(topo.merged_into[: topo.next_id] == -1)
        n = len(alive)
        rows = np.flatnonzero((self.map_ids[:n] != alive) | np.isin(alive, list(topo.dirty)))
        self.map_ids[:n], self.map_ids[n:] = alive, -1
        self.h["views"].numpy()[rows] = topo.views[alive[rows]]
        mask = self.h["view_mask"].numpy()
        mask[rows] = np.arange(topo.cfg["max_views"])[None] < topo.view_count[alive[rows], None]
        mask[n:] = False
        topo.dirty.clear()
        prior, near = self.h["map_prior"].numpy(), self.h["map_near"].numpy()
        prior.fill(0)
        near.fill(False)
        if topo.cur >= 0:
            nodes = np.asarray([topo.cur, *topo.out.get(topo.cur, ())])
            slots = np.searchsorted(alive, nodes)
            valid = slots < n
            valid[valid] &= alive[slots[valid]] == nodes[valid]
            prior[slots[valid]], near[slots[valid]] = topo.cfg["prior_weight"], True
            if valid[0]:
                self.h["map_current"][0] = int(slots[0])
            self.h["map_tau"].fill_(topo.tau_loc)

    def replay(self):
        with self.a.ring.lock:
            self.graph.replay()
            torch.cuda.current_stream().synchronize()
            self.a.ring.n += 1
            self.syncs += 1
        host = self.host.numpy()
        return {key: host[s].reshape(shape) for key, (s, shape) in self.ranges.items()}
