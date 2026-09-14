import numpy as np

from couch.runtime.publish import replace

NEAR_CUR, NEAR_GOAL, HOPS_CUR, HOPS_GOAL = 24, 8, 3, 2  # Appendix A student.planner nodes_near_*/hops_*


def bfs(nbrs, src, n, max_d=None):
    d = np.full(n, -1, np.int64)
    if not 0 <= src < n:
        return d
    d[src] = 0
    q = [src]
    for a in q:
        if max_d is not None and d[a] >= max_d:
            break
        for b in nbrs(a):
            if d[b] < 0:
                d[b] = d[a] + 1
                q.append(b)
    return d


def save_snapshot(data, path):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **(data | {"views": data["views"].astype(np.float16, copy=False)}))
    replace(tmp, path)


class Snapshot:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, v)
        self.next_id, self.t = int(self.next_id), int(self.t)
        self.tau_loc, self.tau_merge = float(self.tau_loc), float(self.tau_merge)
        self.fwd, self.rev = {}, {}
        for (a, b), tr in zip(self.edge_ab.tolist(), self.edge_trav, strict=True):
            if tr:
                self.fwd.setdefault(a, []).append(b)
                self.rev.setdefault(b, []).append(a)

    @staticmethod
    def load(path):
        with np.load(path) as z:
            return Snapshot(dict(z))

    def known(self, ids):
        ids = np.asarray(ids)
        ok = np.asarray((ids >= 0) & (ids < self.next_id))
        ok[ok] = self.merged_into[ids[ok]] == -1
        return ok

    def desc(self, ids, view_idx):
        ids, vi = np.broadcast_arrays(np.asarray(ids), np.asarray(view_idx))
        ok = np.asarray(self.known(ids) & (vi >= 0))
        ok[ok] = vi[ok] < self.view_count[ids[ok]]
        out = np.zeros((*ids.shape, self.views.shape[-1]), np.float16)
        out[ok] = self.views[ids[ok], vi[ok]]
        return out

    def dist_to(self, dst):
        return bfs(lambda b: self.rev.get(b, ()), dst, self.next_id)

    def hops(self, a, b):
        return int(self.dist_to(b)[a])

    def dijkstra_next(self, src, dst):
        d = self.dist_to(dst)
        if not 0 <= src < self.next_id or d[src] <= 0:
            return -1
        return min(b for b in self.fwd[src] if d[b] == d[src] - 1)


class TopoMap:
    def __init__(self, cfg_map, tick_hz):
        self.cfg, self.hz = cfg_map, tick_hz
        for k, v in self._rows(cfg_map["max_nodes"]).items():
            setattr(self, k, v)
        self.tau_loc = self.tau_merge = None
        self.edges, self.out, self.inn, self.names, self.used = {}, {}, {}, {}, {}
        self.next_id = self.n_alive = self.candidates = self.events = self.births = self.t = 0
        self.cur = self.view_idx = -1
        self.dirty = set()
        self.view_last = np.zeros_like(self.view_count[:, None] + np.arange(cfg_map["max_views"])[None])

    def _rows(self, n):
        m, d = self.cfg["max_views"], self.cfg["desc_dim"]
        return {
            "views": np.zeros((n, m, d), np.float32),
            "view_count": np.zeros(n, np.int64),
            "visits": np.zeros(n, np.int32),
            "ticks_here": np.zeros(n, np.int32),
            "created_t": np.zeros(n, np.int64),
            "last_t": np.zeros(n, np.int64),
            "flags": np.zeros(n, np.uint8),
            "root_events_here": np.zeros(n, np.int32),
            "hud_at_creation": np.zeros((n, 8), np.float32),
            "merged_into": np.full(n, -1, np.int32),
        }

    def calibrate(self, cos_samples, desc0, t):
        p = self.cfg["tau_init_percentiles"]
        self.tau_loc = float(np.clip(np.percentile(cos_samples, p["loc"]), *self.cfg["tau_clip"]))
        self.tau_merge = float(np.percentile(cos_samples, p["merge"]))
        self.t = t
        self.cur, self.view_idx, self.events = self._birth(desc0, t), 0, 0

    def localize(self, desc, loc_pred, t, translation=True, camera_only=False, cos=None, selected=None):
        if self.tau_loc is None:
            return -1, -1, 0
        self.t, n, m = t, self.next_id, self.cfg["max_views"]
        vc = self.view_count[:n]
        if not translation and not camera_only:
            return self.cur, self.view_idx, 0
        if cos is None:
            cos = (self.views[:n].reshape(-1, desc.shape[0]) @ desc).reshape(n, m)
        if selected is None:
            cos[np.arange(m) >= vc[:, None]] = -2
        if camera_only:
            if selected is None:
                ids, scores = [self.cur, *self.out.get(self.cur, ())], cos.max(1)
                i = max(ids, key=lambda k: scores[k])
                if (
                    scores[i] < self.tau_loc
                    or scores[i] < scores[self.cur] + self.cfg["camera_only_ticks"]["neighbour_switch_margin"]
                ):
                    i = self.cur
                vi = int(cos[i].argmax())
            else:
                i, vi = selected
            self.view_last[i, vi] = t
            if cos[i, vi] < self.tau_loc:
                vi = int(vc[i]) if vc[i] < m else 1 + int(self.view_last[i, 1:].argmin())
                self.views[i, vi], self.view_last[i, vi] = desc, t
                self.view_count[i] = min(m, int(vc[i]) + 1)
                self.dirty.add(i)
            if i != self.cur:
                self.visits[i] += 1
            self.cur, self.view_idx, self.candidates = i, vi, 0
            self.last_t[i], self.ticks_here[i] = t, self.ticks_here[i] + 1
            return i, vi, 0
        if selected is None:
            score = cos.max(1)
            score[[self.cur, *self.out.get(self.cur, ())]] += self.cfg["prior_weight"]
            if loc_pred is not None:
                score += self.cfg["lochead_weight"] * (self.views[:n, 0] @ loc_pred)
            score[self.merged_into[:n] != -1] = -np.inf
            i = int(score.argmax())
            vi, found = int(cos[i].argmax()), score[i] >= self.tau_loc
        else:
            i, vi = selected
            found = i >= 0
        if found:
            self.candidates = 0
            if i != self.cur:
                self.visits[i] += 1
                self._edge(i, t, True)
                self.cur, self.events = i, 0
            self.ticks_here[i] += 1
            self.last_t[i] = t
            self.view_idx = int(vi)
            self.view_last[i, self.view_idx] = t
            if vc[i] < m and cos[i, vi] < self.tau_merge:
                self.views[i, vc[i]] = desc
                self.view_idx = int(vc[i])
                self.view_count[i] += 1
                self.view_last[i, self.view_idx] = t
                self.dirty.add(i)
            return i, self.view_idx, 0
        self.candidates += 1
        if self.candidates < self.cfg["candidate_ticks"]:
            return self.cur, self.view_idx, 0
        self.candidates = 0
        j = self._birth(desc, t)
        self._edge(j, t, False)
        self.cur, self.view_idx, self.events = j, 0, 0
        self.births += 1
        return j, 0, 1

    def _birth(self, desc, t):
        if self.n_alive >= self.cfg["max_nodes"]:
            self.cap()
        j = self.next_id
        if j == len(self.views):
            self.view_last = np.concatenate([self.view_last, np.zeros_like(self.view_last)])
            for k, v in self._rows(self.cfg["max_nodes"]).items():
                setattr(self, k, np.concatenate([getattr(self, k), v]))
        self.next_id, self.n_alive = j + 1, self.n_alive + 1
        self.dirty.add(j)
        self.views[j, 0] = desc
        self.view_count[j] = self.visits[j] = self.ticks_here[j] = 1
        self.created_t[j] = self.last_t[j] = t
        return j

    def _edge(self, i, t, existing):
        a, tp = self.cur, self.cfg["teleport"]
        steps = t - self.last_t[a]
        trav = not self.events
        if trav and existing and steps < tp["jump_max_ticks"]:
            und = bfs(
                lambda x: self.out.get(x, set()) | self.inn.get(x, set()), a, self.next_id, tp["jump_min_hops"] - 1
            )
            trav = und[i] >= 0
        e = self.edges.get((a, i))
        if e is None:
            e = self.edges[(a, i)] = [0, 0.0, t, t, True]
            self.out.setdefault(a, set()).add(i)
            self.inn.setdefault(i, set()).add(a)
        e[0] += 1
        e[1] += (steps - e[1]) / e[0]
        e[3], e[4] = t, trav
        if not trav:
            self.flags[i] |= 2

    def event(self, kind):
        self.events |= kind
        if kind & 1 and self.cur >= 0:
            self.flags[self.cur] |= 1

    def verified(self, b):
        a = max(self.inn.get(b, ()), key=lambda x: self.edges[(x, b)][3], default=None)
        if a is not None:
            self.edges[(a, b)][4] = True

    def _tout(self, a):
        return [b for b in self.out.get(a, ()) if self.edges[(a, b)][4]]

    def _tin(self, b):
        return [a for a in self.inn.get(b, ()) if self.edges[(a, b)][4]]

    def dist_from(self, src, max_d=None):
        return bfs(self._tout, src, self.next_id, max_d)

    def dist_to(self, dst, max_d=None):
        return bfs(self._tin, dst, self.next_id, max_d)

    def hops(self, a, b):
        return int(self.dist_from(a)[b])

    def neighborhood(self, cur, goal, t):
        n, K = self.next_id, NEAR_CUR + NEAR_GOAL
        alive = self.merged_into[:n] == -1
        dc = self.dist_from(cur, None if goal >= 0 else HOPS_CUR)
        dg = self.dist_to(goal) if goal >= 0 else np.full(n, -1)
        near = np.flatnonzero(alive & (dc >= 0) & (dc <= HOPS_CUR)).tolist()
        ids = sorted(near, key=lambda i: (dc[i], -self.last_t[i], i))[:NEAR_CUR]
        rest = set(np.flatnonzero(alive & (dg >= 0) & (dg <= HOPS_GOAL)).tolist()) - set(ids)
        ids += sorted(rest, key=lambda i: (dg[i], -self.last_t[i], i))[:NEAR_GOAL]
        k, ids = len(ids), np.array(ids, np.int64)
        o = {
            "ids": np.full(K, -1, np.int32),
            "feats": np.zeros((K, 6), np.float32),
            "adj": np.zeros((K, K), np.uint8),
            "nmask": np.zeros(K, np.uint8),
            "desc": np.zeros((K, self.cfg["desc_dim"]), np.float16),
        }
        o["ids"][:k], o["nmask"][:k], o["desc"][:k] = ids, 1, self.views[ids, 0]
        hc, hg, age = dc[ids], dg[ids], (t - self.created_t[ids]) / self.hz
        cols = [np.log1p(self.visits[ids]), np.where(hc >= 0, hc / 10, -1), np.where(hg >= 0, hg / 10, -1)]
        o["feats"][:k] = np.stack([*cols, self.flags[ids] & 1, (self.flags[ids] & 8) > 0, np.log1p(age) / 10], 1)
        pos = {int(a): x for x, a in enumerate(ids)}
        for a, x in pos.items():
            for b in self._tout(a):
                if b in pos:
                    o["adj"][x, pos[b]] = 1
        return o

    def frontier(self, cur, t, d=None):
        c, n = self.cfg["frontier"], self.next_id
        d = self.dist_from(cur) if d is None else d
        young, cool = c["young_min"] * 60 * self.hz, c["cooldown_min"] * 60 * self.hz
        ids = np.flatnonzero(
            (self.merged_into[:n] == -1) & (d >= c["min_hops_at_start"]) & (self.visits[:n] <= c["max_visits"])
        )
        degree = np.fromiter((len(self.out.get(i, ())) for i in ids), np.int64)
        last = np.fromiter((self.used.get((i, "frontier"), -cool) for i in ids), np.int64)
        ids = ids[
            ((degree < c["dead_end_out_degree_below"]) | (t - self.created_t[ids] < young))
            & ((self.flags[ids] & 4 == 0) | (not c["exclude_hazard"]))
            & (t - last >= cool)
        ]
        rank = np.exp(-d[ids] / c["hop_scale"]) / (1 + self.visits[ids])
        order = np.argsort(-rank, kind="stable")
        return list(zip(ids[order].tolist(), rank[order].tolist(), strict=True))

    def returns(self, cur, t, d=None):
        c, n = self.cfg["return_goals"], self.next_id
        d = self.dist_from(cur) if d is None else d
        recent, cool = c["recent_h"] * 3600 * self.hz, c["cooldown_min"] * 60 * self.hz
        ok = [
            int(i)
            for i in np.flatnonzero((self.merged_into[:n] == -1) & (d >= c["min_hops_at_start"]))
            if (self.root_events_here[i] > 0 or t - self.used.get((int(i), "refresh"), -recent) < recent)
            and t - self.used.get((int(i), "return"), -cool) >= cool
        ]
        return sorted(ok, key=lambda i: -self.used.get((i, "refresh"), -1))[: c["max"]]

    def mark_goal_use(self, node, kind, t):
        self.used[(node, kind)] = t

    def minute(self, births):
        lo, hi = self.cfg["birth_rate_target_per_600_translation_ticks"]
        tau = self.tau_loc + self.cfg["tau_step"] * ((births < lo) - (births > hi))
        self.tau_loc = float(np.clip(tau, *self.cfg["tau_clip"]))

    def cap(self):
        n = self.next_id
        alive = np.flatnonzero(self.merged_into[:n] == -1)
        v = self.views[alive, 0]
        c = v @ v.T
        np.fill_diagonal(c, -2)
        a, b = np.unravel_index(c.argmax(), c.shape)
        self._merge(int(alive[min(a, b)]), int(alive[max(a, b)]))
        old = self.t - self.cfg["drop_unvisited_after_h"] * 3600 * self.hz
        for i in np.flatnonzero((self.merged_into[:n] == -1) & (self.visits[:n] == 1) & (self.created_t[:n] < old)):
            if i != self.cur:
                self._remove(int(i), -2)

    def _merge(self, s, x):
        m = self.cfg["max_views"]
        for v in self.views[x, : self.view_count[x]]:
            if self.view_count[s] < m and (self.views[s, : self.view_count[s]] @ v).max() < self.tau_merge:
                self.views[s, self.view_count[s]] = v
                self.view_count[s] += 1
                self.dirty.add(s)
        for k in ("visits", "ticks_here", "root_events_here"):
            getattr(self, k)[s] += getattr(self, k)[x]
        self.flags[s] |= self.flags[x]
        if x in self.names:
            self.names.setdefault(s, self.names.pop(x))
        for b in self.out.get(x, ()):
            if b != s:
                self._fold((s, b), self.edges[(x, b)])
        for a in self.inn.get(x, ()):
            if a != s:
                self._fold((a, s), self.edges[(a, x)])
        self._remove(x, s)
        if self.cur == x:
            self.cur = s

    def _fold(self, key, e):
        f = self.edges.get(key)
        if f is None:
            self.edges[key] = list(e)
            self.out.setdefault(key[0], set()).add(key[1])
            self.inn.setdefault(key[1], set()).add(key[0])
            return
        f[1] = (f[0] * f[1] + e[0] * e[1]) / (f[0] + e[0])
        f[0], f[2], f[3], f[4] = f[0] + e[0], min(f[2], e[2]), max(f[3], e[3]), f[4] or e[4]

    def _remove(self, i, into):
        for b in self.out.pop(i, ()):
            del self.edges[(i, b)]
            self.inn[b].discard(i)
        for a in self.inn.pop(i, ()):
            del self.edges[(a, i)]
            self.out[a].discard(i)
        self.merged_into[i] = into
        self.n_alive -= 1

    def snapshot(self):
        n, E = self.next_id, sorted(self.edges)
        tau = [float("nan") if x is None else x for x in (self.tau_loc, self.tau_merge)]
        rows = ("view_count", "visits", "created_t", "last_t", "flags", "root_events_here", "merged_into")
        return {
            "views": self.views[:n].copy(),
            **{k: getattr(self, k)[:n].copy() for k in rows},
            "edge_ab": np.array(E, np.int32).reshape(-1, 2),
            "edge_steps": np.array([self.edges[k][1] for k in E], np.float32),
            "edge_first_t": np.array([self.edges[k][2] for k in E], np.int64),
            "edge_trav": np.array([self.edges[k][4] for k in E], np.uint8),
            "next_id": n,
            "tau_loc": tau[0],
            "tau_merge": tau[1],
            "t": self.t,
        }

    def save(self, path):
        save_snapshot(self.snapshot(), path)

    load = staticmethod(Snapshot.load)
