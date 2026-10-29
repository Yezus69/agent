import collections
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

DESC = 768
THUMB = (256, 192)


def describe(tok):
    x = torch.as_tensor(tok).float() / 127.0
    s = x.shape[:-3]
    g = x.reshape(-1, 3, 5, 4, 5, x.shape[-1]).mean((2, 4)).reshape(-1, DESC)
    return F.normalize(g, dim=-1).reshape(*s, DESC)


class Practice:
    def __init__(self, n, device, cap=90000, every=10, tau_loc=0.93, tau_wp=0.88, tau_goal=0.93, cells=2048, spacing=20, near=30, far=300,
                 window=3, lost=150, explore=100, w_wp=0.05, w_goal=0.5, learn=True, seed=0, refresh=1200, cands=64, temp=0.5, gate=0.0, wander=0):
        self.n, self.dev, self.cap, self.every, self.learn = n, torch.device(device), int(cap), int(every), bool(learn)
        self.wander, self.wild = int(wander), np.zeros(n, bool)
        self.tau_loc, self.tau_wp, self.tau_goal, self.K = tau_loc, tau_wp, tau_goal, int(cells)
        self.cent, self.nl, self.seen, self.cell = None, None, set(), np.zeros(self.cap, np.int64)
        self.gate_q, self.gate_v = float(gate), np.inf
        self.thumb, self.favored, self.favor_bonus = [None] * self.cap, None, 4.0
        self.spacing, self.near, self.far, self.window, self.lost_t, self.explore_t = spacing, near, far, window, lost, explore
        self.w_wp, self.w_goal, self.refresh_t, self.cands, self.temp = w_wp, w_goal, refresh, cands, temp
        self.D = torch.zeros(self.cap, DESC, dtype=torch.float16, device=self.dev)
        self.row, self.body, self.life, self.tick = (np.full(self.cap, -1, np.int64), np.zeros(self.cap, np.int64), np.full(self.cap, -1, np.int64), np.zeros(self.cap, np.int64))
        self.dens = np.zeros(self.cap, np.float32)
        self.N, self.ptr, self.lives = 0, 0, 0
        self.index = collections.defaultdict(collections.deque)
        self.cur_life = np.full(n, -1, np.int64)
        self.mode, self.until = np.zeros(n, np.int8), np.zeros(n, np.int64)
        self.route = [None] * n
        self.gdesc, self.gmask = torch.zeros(n, DESC, device=self.dev), np.zeros(n, bool)
        self.rng = np.random.default_rng([seed, 4242])
        self.last_refresh = -10 ** 9
        self.stats = self.fresh()

    @staticmethod
    def fresh():
        return {"set": 0, "none": 0, "success": 0, "lost": 0, "waypoints": 0, "paid": 0.0, "route_len": 0, "pushed": 0, "frontier_dens": 0.0, "ticks_goal": 0, "ticks_explore": 0, "ticks_idle": 0, "gated": 0, "favored": 0,
                "ticks_wander": 0, "wanders": 0}

    def new_life(self, i, t, wait=20):
        self.lives += 1
        self.cur_life[i] = self.lives
        self.route[i], self.mode[i], self.until[i], self.gmask[i], self.wild[i] = None, 0, t + wait, False, False

    def front(self, d):
        return self.cent is not None and np.isfinite(self.gate_v) and self.nl[int((self.cent @ d).argmax())] <= self.gate_v

    def rest(self, i, d, t, ticks):
        self.mode[i], self.route[i], self.gmask[i] = 2, None, False
        self.wild[i] = bool(self.wander and self.learn and self.front(d))
        self.until[i] = t + (self.wander if self.wild[i] else ticks)
        self.stats["wanders"] += int(self.wild[i])

    def push(self, t, d, rows, ok, frames=None):
        for i in np.flatnonzero(ok & (self.cur_life >= 0)):
            if frames is not None:
                self.thumb[self.ptr] = cv2.imencode(".jpg", cv2.resize(np.ascontiguousarray(frames[i]), THUMB, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            else:
                self.thumb[self.ptr] = None
            j = self.ptr
            if self.life[j] >= 0:
                q = self.index[int(self.life[j])]
                if q and q[0] == j:
                    q.popleft()
                if not q:
                    self.index.pop(int(self.life[j]), None)
            self.D[j], self.row[j], self.body[j], self.life[j], self.tick[j] = d[i].half(), -1 if rows is None else rows, i, self.cur_life[i], t
            if self.cent is not None:
                c = int((self.cent @ d[i].float()).argmax())
                if (c, int(self.cur_life[i])) not in self.seen:
                    self.seen.add((c, int(self.cur_life[i])))
                    self.nl[c] += 1
                self.cell[j], self.dens[j] = c, self.nl[c]
            else:
                self.dens[j] = 1.0
            self.index[int(self.cur_life[i])].append(j)
            self.ptr, self.N = (self.ptr + 1) % self.cap, min(self.cap, self.N + 1)
            self.stats["pushed"] += 1

    @torch.no_grad()
    def refresh(self, iters=4, chunk=16384):
        if self.N == 0:
            return
        M = self.D[:self.N].float()
        K = min(self.K, self.N)
        if self.cent is None or len(self.cent) != K:
            self.cent = M[torch.as_tensor(self.rng.choice(self.N, K, replace=False), device=self.dev)].clone()

        def assign():
            return torch.cat([(M[s:s + chunk] @ self.cent.T).argmax(1) for s in range(0, self.N, chunk)])
        for _ in range(iters):
            a = assign()
            sums = torch.zeros_like(self.cent).index_add_(0, a, M)
            n = torch.bincount(a, minlength=K).float()
            self.cent = torch.where(n[:, None] > 0, F.normalize(sums, dim=-1), self.cent)
        self.cell[:self.N] = assign().cpu().numpy()
        pairs = np.unique(np.stack([self.cell[:self.N], self.life[:self.N]]), axis=1)
        self.nl = np.bincount(pairs[0], minlength=K).astype(np.float32)
        self.seen = set(zip(pairs[0].tolist(), pairs[1].tolist()))
        self.dens[:self.N] = self.nl[self.cell[:self.N]]
        if self.gate_q > 0:
            self.gate_v = float(np.quantile(self.dens[:self.N], self.gate_q))

    @torch.no_grad()
    def choose(self, i, d, t, only_fav=False):
        if self.N == 0 or (only_fav and self.favored is None):
            return None
        fav = (self.D[:self.N].float() @ self.favored).cpu().numpy() >= 0.9 if self.favored is not None else np.zeros(self.N, bool)
        sims = (self.D[:self.N] @ d.half()).float()
        m = (sims >= self.tau_loc).cpu().numpy() & (self.life[:self.N] != self.cur_life[i]) & (self.life[:self.N] >= 0)
        E = np.flatnonzero(m)
        if not len(E):
            return None
        E = self.rng.choice(E, min(self.cands, len(E)), replace=False)
        best, score = None, -np.inf
        for e in E:
            q = self.index.get(int(self.life[e]))
            if not q:
                continue
            idx = np.fromiter(q, np.int64)
            dt = self.tick[idx] - self.tick[e]
            c = idx[(dt > self.near) & (dt <= self.far) & (fav[idx] if only_fav else True)]
            if not len(c):
                continue
            s = -np.log1p(self.dens[c]) + self.temp * self.rng.gumbel(size=len(c)) + self.favor_bonus * fav[c]
            k = int(np.argmax(s))
            if s[k] > score:
                score, best = s[k], (e, int(c[k]), idx)
        if best is None:
            return None
        e, c, idx = best
        seg = idx[(self.tick[idx] > self.tick[e]) & (self.tick[idx] <= self.tick[c])]
        step = max(1, self.spacing // self.every)
        way = seg[step - 1::step]
        if not len(way) or way[-1] != c:
            way = np.append(way, c)
        return {"idx": way, "cur": 0, "last": t, "start": t, "from": int(e), "goal": int(c), "dens": float(self.dens[c])}

    @torch.no_grad()
    def step(self, t, tok, first, dark, row, frames=None):
        return self.advance(t, describe(tok.to(self.dev) if torch.is_tensor(tok) else tok).to(self.dev), first, dark, row, frames)

    @torch.no_grad()
    def advance(self, t, d, first, dark, row, frames=None):
        for i in np.flatnonzero(first):
            self.new_life(i, t)
        pays = []
        if self.learn and t % self.every == 0:
            self.push(t, d, row, ~dark, frames)
        if self.learn and t - self.last_refresh >= self.refresh_t:
            self.refresh()
            self.last_refresh = t
        for i in range(self.n):
            if self.cur_life[i] < 0:
                continue
            if self.mode[i] == 1:
                r = self.route[i]
                self.stats["ticks_goal"] += 1
                if not dark[i]:
                    ahead = r["idx"][r["cur"]:r["cur"] + self.window]
                    sims = (self.D[ahead].float() @ d[i]).cpu().numpy()
                    last = len(r["idx"]) - 1
                    thr = np.where(np.arange(r["cur"], r["cur"] + len(ahead)) == last, self.tau_goal, self.tau_wp)
                    hit = np.flatnonzero(sims >= thr)
                    if len(hit):
                        adv = int(hit.max()) + 1
                        r["cur"] += adv
                        r["last"] = t
                        self.stats["waypoints"] += adv
                        v = self.w_wp * adv
                        if r["cur"] > last:
                            v += self.w_goal
                            self.stats["success"] += 1
                            self.rest(i, d[i], t, self.explore_t)
                        pays.append((i, v))
                if self.mode[i] == 1 and t - r["last"] > self.lost_t:
                    self.stats["lost"] += 1
                    self.rest(i, d[i], t, self.explore_t // 2)
                if self.mode[i] == 1:
                    self.gdesc[i] = self.D[r["idx"][r["cur"]]].float()
                    self.gmask[i] = True
            elif self.mode[i] == 2:
                self.stats["ticks_explore"] += 1
                self.stats["ticks_wander"] += int(self.wild[i])
                if t >= self.until[i]:
                    self.mode[i], self.wild[i] = 0, False
            else:
                self.stats["ticks_idle"] += 1
                if t >= self.until[i] and not dark[i]:
                    gated = self.gate_q > 0 and self.cent is not None and self.nl[int((self.cent @ d[i]).argmax())] > self.gate_v
                    r = self.choose(i, d[i], t, only_fav=gated)
                    if r is None:
                        self.stats["gated" if gated else "none"] += 1
                        self.rest(i, d[i], t, 50)
                    else:
                        self.stats["favored"] += int(gated)
                        self.stats["set"] += 1
                        self.stats["route_len"] += len(r["idx"])
                        self.stats["frontier_dens"] += r["dens"]
                        self.route[i], self.mode[i] = r, 1
                        self.gdesc[i], self.gmask[i] = self.D[r["idx"][0]].float(), True
        for i, v in pays:
            self.stats["paid"] += v
        return pays

    @torch.no_grad()
    def prime(self, rp):
        k = rp.order()
        R, life = len(k), np.full(self.n, -1, np.int64)
        for t in range(R):
            f, dead = rp.f[k[t]], rp.dead[k[t]]
            for i in np.flatnonzero(f | (t == 0)):
                self.lives += 1
                life[i] = self.lives
            if t % self.every == 0:
                d = describe(torch.as_tensor(rp.x[k[t]], device=self.dev))
                keep = self.cur_life.copy()
                self.cur_life[:] = life
                self.push(t - R, d, rp.t - R + t, np.ones(self.n, bool))
                self.cur_life[:] = keep
            for i in np.flatnonzero(dead):
                self.lives += 1
                life[i] = self.lives
        self.refresh()
        return {"prime_entries": int(self.N), "prime_lives": int(self.lives)}

    def death(self, i, t):
        if self.cur_life[i] >= 0:
            self.new_life(i, t, wait=30)

    def report(self):
        s, self.stats = self.stats, self.fresh()
        k = max(s["set"], 1)
        return {"set": s["set"], "none": s["none"], "success": s["success"], "lost": s["lost"], "waypoints": s["waypoints"], "paid": round(s["paid"], 3),
                "success_per_set": round(s["success"] / k, 3), "route_len_mean": round(s["route_len"] / k, 2), "goal_dens_mean": round(s["frontier_dens"] / k, 1),
                "memory": int(self.N), "pushed": s["pushed"], "gated": s["gated"], "favored_set": s["favored"], "favored": self.favored is not None, "gate_v": None if not np.isfinite(self.gate_v) else round(self.gate_v, 1),
                "dens_median": float(np.median(self.dens[:self.N])) if self.N else None,
                "share_goal": round(s["ticks_goal"] / max(1, s["ticks_goal"] + s["ticks_explore"] + s["ticks_idle"]), 3),
                "share_wander": round(s["ticks_wander"] / max(1, s["ticks_goal"] + s["ticks_explore"] + s["ticks_idle"]), 3), "wanders": s["wanders"]}

    def save(self, path):
        N = self.N
        torch.save({"D": self.D[:N].cpu(), "row": self.row[:N], "body": self.body[:N], "life": self.life[:N], "tick": self.tick[:N], "dens": self.dens[:N],
                    "ptr": self.ptr, "lives": self.lives, "cent": None if self.cent is None else self.cent.cpu(), "nl": self.nl, "gate_q": self.gate_q, "gate_v": self.gate_v,
                    "favored": None if self.favored is None else self.favored.cpu()}, Path(path))

    def load(self, path):
        s = torch.load(path, map_location="cpu", weights_only=False)
        N = min(len(s["row"]), self.cap)
        self.D[:N] = s["D"][:N].to(self.dev)
        self.row[:N], self.body[:N], self.life[:N], self.tick[:N], self.dens[:N] = s["row"][:N], s["body"][:N], s["life"][:N], s["tick"][:N], s["dens"][:N]
        self.N, self.ptr, self.lives = N, int(s["ptr"]) % self.cap, int(s["lives"])
        if s.get("cent") is not None:
            self.cent, self.nl = s["cent"].to(self.dev), s["nl"]
            self.gate_q, self.gate_v = float(s.get("gate_q", 0.0)), float(s.get("gate_v", np.inf))
        if s.get("favored") is not None:
            self.favored = s["favored"].to(self.dev)
        self.index.clear()
        order = np.argsort(self.tick[:N], kind="stable")
        for j in order:
            self.index[int(self.life[j])].append(int(j))


PICK = {"type": "object", "properties": {"pick": {"type": "integer"}, "why": {"type": "string"}}, "required": ["pick", "why"], "additionalProperties": False}


class Chooser:
    def __init__(self, practice, ask, brief, log=None, every=180.0, k=12, ctx=4):
        self.p, self.ask, self.brief, self.log, self.every, self.k, self.ctx = practice, ask, brief, log, float(every), int(k), min(int(ctx), 8)
        self.pending, self.last, self.calls, self.picks = None, -1e18, 0, 0

    @staticmethod
    def distinct(js, keys, cells, k):
        out, seen = [], set()
        for j in js[np.lexsort(keys)]:
            if int(cells[j]) not in seen:
                seen.add(int(cells[j]))
                out.append(int(j))
            if len(out) == k:
                break
        return out

    def tile(self, j, label):
        img = cv2.resize(cv2.imdecode(np.frombuffer(self.p.thumb[j], np.uint8), cv2.IMREAD_COLOR), THUMB)
        cv2.rectangle(img, (0, 0), (40, 28), (0, 0, 0), -1)
        cv2.putText(img, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return img

    def sheet(self):
        p = self.p
        js = np.array([j for j in range(p.N) if p.thumb[j] is not None])
        if len(js) < self.k + self.ctx:
            return None, None
        out = self.distinct(js, (-p.tick[js], p.dens[js]), p.cell, self.k)
        usual = self.distinct(js, (-p.tick[js], -p.dens[js]), p.cell, self.ctx)
        tiles = [self.tile(j, str(n + 1)) for n, j in enumerate(out)]
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[r:r + 4], 1) for r in range(0, len(tiles), 4)], 0)
        if usual:
            top = [self.tile(j, "ABCDEFGH"[n]) for n, j in enumerate(usual)] + [np.zeros_like(tiles[0])] * (-len(usual) % 4)
            top = np.concatenate([np.concatenate(top[r:r + 4], 1) for r in range(0, len(top), 4)], 0)
            grid = np.concatenate([top, np.full((12, grid.shape[1], 3), 255, np.uint8), grid], 0)
        return grid[..., ::-1].copy(), out

    def prompt(self):
        return ("You are the slow planning mind of an agent that is learning to play a video game from its own experience; its fast hands "
                "learn to reach moments it has already reached. What the game's manual and its own screens tell a player:\n" + self.brief +
                (f"\nThe top row of the image (lettered A-{'ABCDEFGH'[self.ctx - 1]}) shows places the agent already reaches in most of its lives. "
                 "Below a white line, " if self.ctx else "\nThe image shows ") +
                f"{self.k} numbered moments that the agent itself has reached, among the rarest in its own memory. The agent will "
                "practise getting back to one of them and exploring from there. Which ONE numbered moment should it practise now to make the most "
                'progress toward the game\'s objective, beyond what it already does? Answer with JSON {"pick": <number>, "why": "<one sentence>"}.')

    def step(self, now):
        if self.pending is not None and self.pending[0].done():
            fut, ids, t0, sheet = self.pending
            self.pending = None
            try:
                ans = fut.result()
            except Exception as e:
                ans = {"error": f"{type(e).__name__} {e}"[:200]}
            pick = ans.get("pick") if isinstance(ans, dict) else None
            ok = isinstance(pick, int) and 1 <= pick <= len(ids)
            if ok:
                self.p.favored = self.p.D[ids[pick - 1]].float()
                self.picks += 1
            if self.log:
                with open(self.log, "a") as fh:
                    fh.write(__import__("json").dumps({"time": round(now, 1), "secs": round(now - t0, 1), "answer": ans, "ok": ok, "entry": ids[pick - 1] if ok else None,
                                                       "dens": float(self.p.dens[ids[pick - 1]]) if ok else None, "shown": ids, "sheet": sheet}) + "\n")
        if self.pending is None and now - self.last >= self.every:
            img, ids = self.sheet()
            if img is not None:
                if self.log:
                    d = Path(self.log).parent / "sheets"
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{self.calls:04d}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.pending, self.last = (self.ask(self.prompt(), [img]), ids, now, self.calls), now
                self.calls += 1

    def report(self):
        return {"calls": self.calls, "picks": self.picks, "favored": self.p.favored is not None}
