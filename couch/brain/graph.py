import heapq
from dataclasses import dataclass

import numpy as np
import torch

from couch.brain.embodied import cross_mnn_sim


@dataclass
class Edge:
    dt_ema: float = 20.0
    hits: int = 1
    tries: int = 1
    is_portal: bool = False

    def cost(self):
        sr = max(self.hits / max(self.tries, 1), 0.15)
        return float(self.dt_ema) / sr


class EpisodicWaypointGraph:
    """Hippocampal topological waypoint graph (H1-strict pixels-only, H4-strict no savestates, H6-universal).

    Builds a directed graph of experienced places from DualEye + self-supervised ProximityHead,
    captures fade-to-black scene transitions automatically, plans short (2-5 s) local visual-homing chains
    from current location to any frontier target, and self-corrects unreliable edges / dead ends.
    """

    def __init__(self, n_bodies, cap=1536, d=128, device="cuda", add_prox=0.45, add_cmnn=0.76, arrive_prox=0.45, arrive_cmnn=0.75, merge_cmnn=0.82):
        self.nb = int(n_bodies)
        self.cap = int(cap)
        self.d = int(d)
        self.dev = torch.device(device)
        self.add_prox = float(add_prox)
        self.add_cmnn = float(add_cmnn)
        self.arrive_prox = float(arrive_prox)
        self.arrive_cmnn = float(arrive_cmnn)
        self.merge_cmnn = float(merge_cmnn)

        self.S = torch.zeros(self.cap, 64, self.d, dtype=torch.float16, device=self.dev)
        self.V = torch.zeros(self.cap, 64, self.d, dtype=torch.float16, device=self.dev)
        self.n = 0
        self.rgb = []
        self.visits = np.zeros(self.cap, dtype=np.float32)
        self.discoveries = np.zeros(self.cap, dtype=np.float32)
        self.teacher_score = np.zeros(self.cap, dtype=np.float32)
        self.rated = np.zeros(self.cap, dtype=bool)
        self.dead_end = np.zeros(self.cap, dtype=np.float32)
        self.scene_depth = np.zeros(self.cap, dtype=np.int32)
        self.adj = {}  # u -> {v: Edge}

        # Per-body tracking
        self.last_node = [-1] * self.nb
        self.last_tick = [0] * self.nb
        self.saw_fade = [False] * self.nb
        self.plans = [[] for _ in range(self.nb)]  # list of waypoint node IDs
        self.wp_age = [0] * self.nb
        self.target_node = [-1] * self.nb
        self.target_disc_before = [0] * self.nb

    def reset_body(self, b):
        self.last_node[b] = -1
        self.last_tick[b] = 0
        self.saw_fade[b] = False
        self.plans[b] = []
        self.wp_age[b] = 0
        self.target_node[b] = -1

    @torch.no_grad()
    def localize_batch(self, S_q, V_q, prox_head):
        # S_q, V_q: (B, 64, d) -> best_id (B,), best_prox (B,), best_cmnn (B,)
        B = S_q.shape[0]
        if self.n == 0:
            return np.full(B, -1, np.int64), np.zeros(B, np.float32), np.zeros(B, np.float32)
        Sn = self.S[:self.n].float()
        Vn = self.V[:self.n].float()
        # Fast pre-filter by cross-MNN or global dot when n > 64 so latency stays < 0.3 ms!
        best_id = np.full(B, -1, np.int64)
        best_p = np.zeros(B, np.float32)
        best_c = np.zeros(B, np.float32)
        vp = torch.nn.functional.normalize(Vn.mean(1), dim=-1)  # (N, d)
        qp = torch.nn.functional.normalize(V_q.float().mean(1), dim=-1)  # (B, d)
        coarse = qp @ vp.T  # (B, N)
        k = min(self.n, 48)
        top_idx = coarse.topk(k, dim=-1).indices  # (B, k)
        for b in range(B):
            cand = top_idx[b]
            Sc = Sn[cand]
            Vc = Vn[cand]
            logits = prox_head.score_against_bank(S_q[b].float(), V_q[b].float(), Sc, Vc)
            ps = torch.sigmoid(logits)
            cs = cross_mnn_sim(V_q[b:b + 1].float().expand(k, -1, -1), Vc)
            score = 0.65 * ps + 0.35 * cs
            j = int(score.argmax())
            best_id[b] = int(cand[j])
            best_p[b] = float(ps[j])
            best_c[b] = float(cs[j])
        return best_id, best_p, best_c

    def _add_edge(self, u, v, dt, is_portal=False):
        if u < 0 or v < 0 or u == v:
            return
        d = self.adj.setdefault(u, {})
        if v not in d:
            d[v] = Edge(dt_ema=float(max(dt, 4)), hits=1, tries=1, is_portal=is_portal)
        else:
            e = d[v]
            e.dt_ema = 0.8 * e.dt_ema + 0.2 * float(max(dt, 4))
            e.hits += 1
            e.tries += 1
            e.is_portal = e.is_portal or is_portal

    def _evict_slot(self):
        # Evict lowest-value depth-0 trap/unimportant node so deeper scenes/frontiers are NEVER blocked!
        scores = (
            self.scene_depth[:self.n].astype(np.float32) * 10.0
            + self.teacher_score[:self.n] * 5.0
            + self.discoveries[:self.n] * 0.5
            - self.dead_end[:self.n] * 2.0
            - 0.02 * self.visits[:self.n]
        )
        # Protect node 0 (spawn), active body nodes, AND internal routing nodes (out-degree > 0) so paths NEVER break!
        protected = {0} | {x for x in self.last_node if x >= 0} | {x for x in self.target_node if x >= 0}
        for u, edges in self.adj.items():
            if len(edges) > 0:
                scores[u] += 25.0
        for p in protected:
            if 0 <= p < self.n:
                scores[p] += 1000.0
        vic = int(np.argmin(scores))
        self.adj.pop(vic, None)
        for u in list(self.adj.keys()):
            self.adj[u].pop(vic, None)
        self.visits[vic] = 0.0
        self.discoveries[vic] = 0.0
        self.teacher_score[vic] = 0.0
        self.rated[vic] = False
        self.dead_end[vic] = 0.0
        self.scene_depth[vic] = 0
        return vic

    @torch.no_grad()
    def observe_batch(self, tick, S_q, V_q, rgbs, is_dark, first_mask, prox_head, allow_add=True):
        B = S_q.shape[0]
        for b in range(B):
            if first_mask[b]:
                self.reset_body(b)
        best_id, best_p, best_c = self.localize_batch(S_q, V_q, prox_head)
        new_nodes = []
        for b in range(B):
            if is_dark[b]:
                self.saw_fade[b] = True
                continue
            nid, pp, cc = int(best_id[b]), float(best_p[b]), float(best_c[b])
            # Also check against nodes newly added earlier in this same batch (prevents 16 duplicate Spawn nodes on tick 0!)
            if new_nodes:
                Sn_new = self.S[new_nodes].float()
                Vn_new = self.V[new_nodes].float()
                ps_n = torch.sigmoid(prox_head.score_against_bank(S_q[b].float(), V_q[b].float(), Sn_new, Vn_new))
                cs_n = cross_mnn_sim(V_q[b:b + 1].float().expand(len(new_nodes), -1, -1), Vn_new)
                j_n = int((0.5 * ps_n + 0.5 * cs_n).argmax())
                pn_j, cn_j = float(ps_n[j_n]), float(cs_n[j_n])
                if (pn_j >= self.add_prox and cn_j >= self.add_cmnn) or cn_j >= self.merge_cmnn:
                    if (0.5 * pn_j + 0.5 * cn_j) > (0.5 * pp + 0.5 * cc):
                        nid, pp, cc = int(new_nodes[j_n]), pn_j, cn_j
            same_place = (nid >= 0) and ((pp >= self.add_prox and cc >= self.add_cmnn) or (cc >= self.merge_cmnn))
            need_new = allow_add and (not same_place)
            if need_new:
                if self.n < self.cap:
                    nid = self.n
                    self.rgb.append(rgbs[b].copy())
                    self.n += 1
                else:
                    # Only evict when genuinely distinct (fade transition or low similarity)
                    if not (self.saw_fade[b] or cc < self.add_cmnn - 0.04):
                        need_new = False
                    else:
                        nid = self._evict_slot()
                        self.rgb[nid] = rgbs[b].copy()
            if need_new:
                self.S[nid] = S_q[b].half()
                self.V[nid] = V_q[b].half()
                self.visits[nid] = 1.0
                prev = self.last_node[b]
                if prev >= 0:
                    self.scene_depth[nid] = self.scene_depth[prev] + (1 if self.saw_fade[b] else 0)
                    self._add_edge(prev, nid, tick - self.last_tick[b], is_portal=self.saw_fade[b])
                    self.discoveries[prev] += 1.0
                new_nodes.append(nid)
                self.last_node[b] = nid
                self.last_tick[b] = tick
                self.saw_fade[b] = False
            elif nid >= 0:
                prev = self.last_node[b]
                if prev >= 0 and prev != nid:
                    dt = tick - self.last_tick[b]
                    if dt <= 60 or self.saw_fade[b]:
                        self._add_edge(prev, nid, dt, is_portal=self.saw_fade[b])
                self.visits[nid] += 1.0
                self.last_node[b] = nid
                self.last_tick[b] = tick
                self.saw_fade[b] = False
        return best_id, best_p, best_c, new_nodes

    def shortest_path(self, src, dst, max_hops=24):
        if src < 0 or dst < 0 or src == dst:
            return []
        pq = [(0.0, src)]
        dist = {src: 0.0}
        prev = {}
        while pq:
            c, u = heapq.heappop(pq)
            if c > dist.get(u, 1e18):
                continue
            if u == dst:
                break
            for v, e in self.adj.get(u, {}).items():
                nc = c + e.cost()
                if nc < dist.get(v, 1e18):
                    dist[v] = nc
                    prev[v] = u
                    heapq.heappush(pq, (nc, v))
        if dst not in prev:
            return []
        path = []
        cur = dst
        while cur != src and len(path) < max_hops:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path

    def reachable_from(self, src):
        if src < 0:
            return set()
        seen = {src}
        q = [src]
        while q:
            u = q.pop()
            for v in self.adj.get(u, {}):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    def select_target(self, src, rng=None):
        if self.n < 2 or src < 0:
            return -1
        reach = self.reachable_from(src)
        reach.discard(src)
        if not reach:
            return -1
        cands = sorted(reach)
        scores = np.array([
            2.0 * self.teacher_score[v]
            + 0.4 * self.scene_depth[v]
            + 0.6 * (1.0 + self.discoveries[v]) / (1.0 + 0.25 * self.visits[v])
            - self.dead_end[v]
            for v in cands
        ], dtype=np.float32)
        # Softmax sample over top-4 frontier candidates so bodies fan out and don't all hit one dead end
        top = np.argsort(-scores)[:min(4, len(cands))]
        s_top = scores[top]
        p = np.exp((s_top - s_top.max()) * 1.5)
        p /= p.sum()
        pick = rng.choice(top, p=p) if rng is not None else top[0]
        return int(cands[int(pick)])

    @torch.no_grad()
    def step_navigation(self, b, S_b, V_b, cur_node, prox_head, wp_timeout=10, rng=None):
        """Returns (has_goal, g_s, g_v, arrived_frontier) for body b."""
        if not self.plans[b]:
            return False, None, None, False
        wp = self.plans[b][0]
        self.wp_age[b] += 1
        # Check arrival at current waypoint OR shortcut to next waypoint
        check_ids = self.plans[b][:2]
        Sc = self.S[check_ids].float()
        Vc = self.V[check_ids].float()
        ps = torch.sigmoid(prox_head.score_against_bank(S_b.float(), V_b.float(), Sc, Vc))
        cs = cross_mnn_sim(V_b[None].float().expand(len(check_ids), -1, -1), Vc)
        hit_next = (len(check_ids) > 1) and ((float(ps[1]) >= self.arrive_prox and float(cs[1]) >= self.arrive_cmnn) or float(cs[1]) >= self.merge_cmnn)
        hit_cur = (cur_node == wp) or (float(ps[0]) >= self.arrive_prox and float(cs[0]) >= self.arrive_cmnn) or (float(cs[0]) >= self.merge_cmnn)
        if hit_next:
            self.plans[b] = self.plans[b][2:]
            self.wp_age[b] = 0
        elif hit_cur:
            self.plans[b].pop(0)
            self.wp_age[b] = 0
        elif self.wp_age[b] >= wp_timeout:
            # Penalize failed edge so Dijkstra prefers reliable routes
            u = self.last_node[b]
            if u in self.adj and wp in self.adj[u]:
                self.adj[u][wp].tries += 1
            self.plans[b] = []
            self.wp_age[b] = 0
            return False, None, None, False
        if not self.plans[b]:
            # Arrived at frontier target!
            return False, None, None, True
        nxt = self.plans[b][0]
        return True, self.S[nxt].float(), self.V[nxt].float(), False

    def assign_plan(self, b, src, rng=None):
        dst = self.select_target(src, rng=rng)
        if dst < 0:
            self.plans[b] = []
            self.target_node[b] = -1
            return False
        path = self.shortest_path(src, dst)
        if not path:
            self.plans[b] = []
            self.target_node[b] = -1
            return False
        self.plans[b] = path
        self.wp_age[b] = 0
        self.target_node[b] = dst
        self.target_disc_before[b] = int(self.discoveries[dst])
        return True

    def finish_frontier_explore(self, b):
        # If exploring from target_node produced zero new discoveries, gently penalize dead end!
        dst = self.target_node[b]
        if dst >= 0:
            if int(self.discoveries[dst]) <= self.target_disc_before[b]:
                self.dead_end[dst] += 0.25
            else:
                self.dead_end[dst] = max(0.0, self.dead_end[dst] - 0.5)
        self.target_node[b] = -1

    def teacher_candidates(self, k=16):
        if self.n == 0:
            return []
        unrated = [i for i in range(self.n) if not self.rated[i]]
        # Prefer high scene_depth / high discovery unrated nodes + top rated anchors for calibration
        unrated.sort(key=lambda i: -(self.scene_depth[i] * 2.0 + self.discoveries[i] - 0.1 * self.visits[i]))
        rated = [i for i in range(self.n) if self.rated[i]]
        rated.sort(key=lambda i: -self.teacher_score[i])
        anchors = rated[:3]
        picks = anchors + unrated[:max(0, k - len(anchors))]
        return picks[:k]

    def apply_teacher_ranks(self, top_ids, trap_ids=(), all_shown=()):
        for nid in all_shown:
            if 0 <= nid < self.n:
                self.rated[nid] = True
        for rank, nid in enumerate(top_ids):
            if 0 <= nid < self.n:
                self.teacher_score[nid] = max(self.teacher_score[nid], float(len(top_ids) - rank))
                self.dead_end[nid] = 0.0
        for nid in trap_ids:
            if 0 <= nid < self.n:
                self.teacher_score[nid] = -2.0
                self.dead_end[nid] += 2.0
