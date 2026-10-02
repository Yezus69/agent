import copy
import re
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def logp(stick, btn, act, floor=None, prev=None, stay=None):
    b = act[..., 1:].float()
    none = lambda x: x is None or (not torch.is_tensor(x) and not x)
    if none(floor) and (prev is None or none(stay)):
        s = F.log_softmax(stick.float(), -1).gather(-1, act[..., :1]).squeeze(-1)
        return s + (b * F.logsigmoid(btn.float()) + (1 - b) * F.logsigmoid(-btn.float())).sum(-1)
    f = torch.as_tensor(0.0 if floor is None else floor, device=stick.device, dtype=torch.float32)[..., None]
    ps = F.softmax(stick.float(), -1) * (1 - f) + f / stick.shape[-1]
    q = f + (1 - 2 * f) * torch.sigmoid(btn.float())
    if prev is not None and not none(stay):
        k = torch.as_tensor(stay, device=stick.device, dtype=torch.float32)[..., None]
        ps = (1 - k) * ps + k * F.one_hot(prev[..., 0].long(), stick.shape[-1]).float()
        q = (1 - k) * q + k * prev[..., 1:].float()
    s = ps.gather(-1, act[..., :1]).squeeze(-1).clamp_min(1e-12).log()
    return s + (b * q.clamp_min(1e-12).log() + (1 - b) * (1 - q).clamp_min(1e-12).log()).sum(-1)


def kl(stick, btn, s0, b0):
    ks = (F.softmax(stick.float(), -1) * (F.log_softmax(stick.float(), -1) - F.log_softmax(s0.float(), -1))).sum(-1)
    p, q = torch.sigmoid(btn.float()), torch.sigmoid(b0.float())
    kb = (p * (torch.log(p + 1e-6) - torch.log(q + 1e-6)) + (1 - p) * (torch.log(1 - p + 1e-6) - torch.log(1 - q + 1e-6))).sum(-1)
    return ks + kb


def entropy(stick, btn):
    p = torch.sigmoid(btn.float())
    return -(F.softmax(stick.float(), -1) * F.log_softmax(stick.float(), -1)).sum(-1) - (p * torch.log(p + 1e-6) + (1 - p) * torch.log(1 - p + 1e-6)).sum(-1)


def unroll(net, tok, prev, h, first, goal=None, aux=False, states=False):
    y, _ = net.features(tok, prev, goal, h, first)
    out = [net.stick(y), net.btn(y), net.value(y)[..., 0]]
    if aux:
        out.append(net.ahead(y))
    if states:
        out.append(y)
    return out


def future(event, done):
    target = torch.zeros(*event.shape, 3, device=event.device)
    mask = torch.zeros_like(target, dtype=torch.bool)
    horizons = torch.tensor([15, 50, 150], device=event.device)
    dist, seen = torch.full_like(done[0], 150, dtype=torch.long), torch.zeros_like(done[0], dtype=torch.long)
    ended = torch.zeros_like(done[0], dtype=torch.bool)
    for t in reversed(range(len(event))):
        dist = torch.where(event[t], 0, torch.where(done[t], 150, dist + 1))
        seen = torch.where(done[t], 1, seen + 1)
        ended = done[t] | ended
        hit = dist[:, None] < horizons
        target[t], mask[t] = hit.float(), hit | (seen[:, None] >= horizons) | ended[:, None]
    return target, mask


class PPO:
    def __init__(self, net, T=128, lr=1e-4, gamma=0.998, lam=0.97, clip=0.2, epochs=3, ent=0.003, beta_on=0.02, beta_off=1.0, warm=3, aux_w=0.1, sil_w=0.2, H=600, lag=0, teach_w=0.5, memory=None, gold=8.0, gold_cap=256, gold_len=256, shuffle=False, prior_every=50):
        if lag not in (0, 1):
            raise ValueError(lag)
        for m in net.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        self.net, self.prior = net, copy.deepcopy(net).eval()
        for p in self.prior.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.T, self.gamma, self.lam, self.clip, self.epochs, self.ent, self.beta_on, self.beta_off, self.warm = T, gamma, lam, clip, epochs, ent, beta_on, beta_off, warm
        self.buf, self.updates = [], 0
        self.lag, self.previous, self.sealed = lag, None, False
        self.aux_w, self.sil_w, self.H = aux_w, sil_w, H
        self.teach_w = teach_w
        self.history, self.rows, self.sil, self.gold = deque(), [], deque(), []
        self.history_bytes, self.sil_bytes, self.sil_cap, self.sil_limit = 0, 0, 400, 1_500_000_000
        self.gold_min, self.gold_cap, self.gold_len, self.serial, self.shuffle, self.prior_every = gold, gold_cap, gold_len, 0, shuffle, prior_every
        self.memory, self.saver = Path(memory) if memory else None, ThreadPoolExecutor(1) if memory else None
        self.worker, self.results = None, deque()
        if self.memory is not None:
            self.memory.mkdir(parents=True, exist_ok=True)
            self._load()

    def start(self, h, hp):
        self._states()
        self.h0, self.hp0, self.buf = h.detach().clone(), hp.detach().clone(), []
        self.rows = []
        self.sealed = False

    def add(self, tok, prev, act, lp, v, r, done, first, on, goal=None, event=None, h=None, floor=None, stay=None, imitate=None, teach=None, teach_mask=None, far=None):
        n, dev = tok.shape[0], tok.device
        goal = torch.zeros(n, self.net.cfg["goal"], device=dev) if goal is None else torch.as_tensor(goal, device=dev, dtype=torch.float32)
        event = torch.zeros(n, device=dev, dtype=torch.bool) if event is None else torch.as_tensor(event, device=dev, dtype=torch.bool)
        floor = torch.zeros(n, device=dev) if floor is None else torch.as_tensor(floor, device=dev, dtype=torch.float32).expand(n)
        stay = torch.zeros(n, device=dev) if stay is None else torch.as_tensor(stay, device=dev, dtype=torch.float32).expand(n)
        teach = torch.zeros_like(act) if teach is None else torch.as_tensor(teach, device=dev, dtype=torch.long)
        teach_mask = torch.zeros(n, device=dev, dtype=torch.bool) if teach_mask is None else torch.as_tensor(teach_mask, device=dev, dtype=torch.bool)
        on = torch.as_tensor(on, device=dev, dtype=torch.bool)
        far = ~on if far is None else torch.as_tensor(far, device=dev, dtype=torch.bool)
        row = (tok.half(), prev.long(), act.long(), lp, v, torch.as_tensor(r, device=dev, dtype=torch.float32), torch.as_tensor(done, device=dev, dtype=torch.bool), torch.as_tensor(first, device=dev, dtype=torch.bool), on, goal, event, floor, stay, far)
        row = tuple(x.detach().clone() for x in row)
        self.buf.append(row)
        saved = {k: row[j].to("cpu", copy=True) for k, j in (("tok", 0), ("prev", 1), ("act", 2), ("r", 5), ("done", 6), ("first", 7), ("on", 8), ("goal", 9))}
        if imitate is not None:
            saved["imitate"] = torch.as_tensor(imitate, device=dev, dtype=torch.bool).detach().to("cpu", copy=True)
        saved["teach"], saved["teach_mask"] = teach.detach().to("cpu", copy=True), teach_mask.detach().to("cpu", copy=True)
        saved["h"] = torch.zeros(n, self.net.cfg["hid"]) if h is None else h.detach().reshape(n, -1).to("cpu", copy=True)
        self.history.append(saved)
        self.rows.append((saved, h is None))
        self.history_bytes += self._bytes(saved)
        while len(self.history) > self.H:
            self.history_bytes -= self._bytes(self.history.popleft())
        self._trim()
        return len(self.buf) >= self.T

    def late(self, i, back, r, archive=True):
        if back < 0:
            return False
        orig, rows = back, [] if self.sealed else self.buf
        saved = [] if self.sealed else self.rows
        if back >= len(rows):
            back -= len(rows)
            if self.previous is None:
                return False
            rows, _, _, saved = self.previous
        if back >= len(rows) or not 0 <= i < len(rows[0][5]):
            h = len(self.history) - 1 - orig
            if 0 <= h < len(self.history) and 0 <= i < len(self.history[h]["r"]):
                self.history[h]["r"][i] += r
                return "history"
            return False
        rows[-1 - back][5][i] += r
        if archive:
            saved[-1 - back][0]["r"][i] += r
        return True

    @staticmethod
    def _bytes(row):
        return sum(x.numel() * x.element_size() for x in row.values())

    def _trim(self):
        while self.sil and (len(self.sil) > self.sil_cap or self.sil_bytes + self.history_bytes > self.sil_limit):
            self.sil_bytes -= self._bytes(self.sil.popleft())

    @torch.no_grad()
    def _states(self, y=None, buf=None, h0=None, rows=None):
        buf, h0, rows = (self.buf, getattr(self, "h0", None), self.rows) if rows is None else (buf, h0, rows)
        if not any(missing for _, missing in rows):
            return
        if y is None:
            tok, prev, _, _, _, _, _, first, _, goal, *_ = [torch.stack(x) for x in zip(*buf)]
            y, _ = self.net.features(tok, prev, goal, h0, first)
        hs = torch.cat([h0, y[:-1]]).detach().cpu()
        for t, (row, missing) in enumerate(rows):
            if missing:
                row["h"].copy_(hs[t])
        rows[:] = [(row, False) for row, _ in rows]

    def keep(self, i, n, back=0, tier=1.0):
        if not 0 < n <= self.H or back < 0:
            raise ValueError((n, back))
        self._states()
        rows = list(self.history)
        if back >= len(rows):
            return
        gold = tier >= self.gold_min
        if gold:
            n = min(n, self.gold_len)
        if self.shuffle and gold:
            ends = [e for e in range(len(rows) - n + 1) if e >= back + n or e + n <= back]
            if not ends:
                return
            back = ends[int(torch.randint(len(ends), ()))]
        rows = rows[max(0, len(rows) - back - n):len(rows) - back]
        seg = {k: torch.stack([row[k][i] for row in rows]) for k in rows[0]}
        ret, g = torch.zeros_like(seg["r"]), torch.zeros_like(seg["r"][0])
        for t in reversed(range(len(ret))):
            g = seg["r"][t] + self.gamma * g * (~seg["done"][t]).float()
            ret[t] = g
        seg["ret"], seg["tier"] = ret, torch.tensor(max(float(tier), 1e-3))
        if gold:
            self._gold(seg)
            if self.saver is not None:
                self.saver.submit(self._save, seg, self.memory / f"{float(tier):07.1f}_{self.serial:06d}.npz")
            self.serial += 1
            return
        self.sil.append(seg)
        self.sil_bytes += self._bytes(seg)
        self._trim()

    def _gold(self, seg):
        self.gold.append(seg)
        self.gold.sort(key=lambda s: float(s["tier"]))
        del self.gold[:max(0, len(self.gold) - self.gold_cap)]

    def _save(self, seg, path):
        np.savez(path.with_suffix(".tmp.npz"), **{k: v.numpy() for k, v in seg.items()})
        path.with_suffix(".tmp.npz").replace(path)
        files = sorted((f for f in self.memory.glob("*.npz") if re.fullmatch(r"\d+\.\d_\d+", f.stem)), key=lambda f: (-float(f.stem.split("_")[0]), f.stem))
        for f in files[self.gold_cap:]:
            f.unlink(missing_ok=True)

    def _load(self):
        files = [f for f in self.memory.glob("*.npz") if re.fullmatch(r"\d+\.\d_\d+", f.stem)]
        files = sorted(files, key=lambda f: (-float(f.stem.split("_")[0]), f.stem))
        self.serial = 1 + max([int(f.stem.split("_")[1]) for f in files], default=-1)
        want = {"tok": self.net.W.shape[1], "h": self.net.cfg["hid"], "goal": self.net.cfg["goal"], "act": 1 + len(self.net.buttons), "prev": 1 + len(self.net.buttons)}
        for f in files[:self.gold_cap]:
            try:
                with np.load(f) as z:
                    if any(z[k].shape[-1] != v for k, v in want.items()):
                        continue
                    self._gold({k: torch.from_numpy(z[k]) for k in z.files})
            except Exception:
                continue

    def _imitate(self):
        dev = next(self.net.parameters()).device
        batch, hs = [], []
        pool = list(self.sil) + self.gold
        picks = torch.multinomial(torch.tensor([float(s["tier"]) for s in pool]).clamp(min=1e-6), 8, replacement=True)
        for j in range(8):
            seg = pool[int(picks[j])]
            t = max(0, len(seg["r"]) - 128) if j < 4 else int(torch.randint(max(1, len(seg["r"]) - 128 + 1), ()))
            part = {}
            for k in ("tok", "prev", "act", "first", "goal", "ret"):
                x = seg[k][t:t + 128]
                part[k] = torch.cat([x, x.new_zeros(128 - len(x), *x.shape[1:])])
            x = seg.get("imitate", seg["on"])[t:t + 128]
            part["imitate"] = torch.cat([x, x.new_zeros(128 - len(x), *x.shape[1:])])
            batch.append(part)
            hs.append(seg["h"][t])
        tok, prev, act, first, goal, ret, imitate = [torch.stack([part[k] for part in batch], 1).to(dev) for k in ("tok", "prev", "act", "first", "goal", "ret", "imitate")]
        h = torch.stack(hs)[None].to(dev)
        s, b, v = unroll(self.net, tok, prev, h, first, goal)
        m, n = imitate.float(), imitate.sum().clamp(min=1)
        adv = (ret - v).clamp(min=0)
        loss = self.sil_w * ((-logp(s, b, act) * adv.detach().clamp(max=5) + 0.5 * adv.square()) * m).sum() / n
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        return {"sil_loss": float(loss.detach()), "sil_adv": float((adv.detach() * m).sum() / n)}

    def update(self, v_last, wait=True):
        if not self.lag:
            stats = self._update(v_last, self.buf, self.h0, self.hp0, self.rows)
            self.sealed = True
            return stats
        self._states()
        current = self.buf, self.h0, self.hp0, self.rows
        job, self.previous, self.sealed = self.previous, current, True
        if job is None:
            return None
        if wait:
            return self._update(current[0][0][4], *job)
        if self.worker is not None:
            self.worker.join()
        self.worker = threading.Thread(target=lambda: self.results.append(self._update(current[0][0][4], *job)), daemon=True)
        self.worker.start()
        return None

    def _update(self, v_last, buf, h0, hp0, rows):
        tok, prev, act, lp, v, r, done, first, on, goal, event, floor, stay, far = [torch.stack(x) for x in zip(*buf)]
        teach, teach_mask = [torch.stack([row[k] for row, _ in rows]).to(tok.device) for k in ("teach", "teach_mask")]
        target, valid = future(event, done)
        am = valid.float() * on[..., None]
        an = am.sum().clamp(min=1)
        adv, g = torch.zeros_like(r), torch.zeros_like(r[0])
        nv = v_last
        for t in reversed(range(len(r))):
            nd = 1 - done[t].float()
            delta = r[t] + self.gamma * nv * nd - v[t]
            g = delta + self.gamma * self.lam * nd * g
            adv[t], nv = g, v[t]
        ret, m = adv + v, on.float()
        n = m.sum().clamp(min=1)
        if m.sum() > 1:
            mu = (adv * m).sum() / n
            sd = (((adv - mu) ** 2 * m).sum() / n).sqrt()
            adv = (adv - mu) / (sd + 1e-6)
        with torch.no_grad():
            s0, b0, _ = unroll(self.prior, tok, prev, hp0, first, goal)
        stats = {}
        self.net.train()
        for _ in range(self.epochs):
            s, b, val, ahead, y = unroll(self.net, tok, prev, h0, first, goal, aux=True, states=True)
            self._states(y, buf, h0, rows)
            now = logp(s, b, act, floor, prev, stay)
            ratio = torch.ones_like(now)
            ratio[on] = (now[on] - lp[on]).exp()
            pg = -torch.min(ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv)
            vl = (val - ret) ** 2
            k = kl(s, b, s0, b0)
            beta = torch.where(far, self.beta_off, self.beta_on)
            policy = 0.0 if self.updates < self.warm else ((pg - self.ent * entropy(s, b)) * m).sum() / n
            aux = (F.binary_cross_entropy_with_logits(ahead, target, reduction="none") * am).sum() / an
            loss = policy + 0.5 * (vl * m).sum() / n + (beta * k).mean() + self.aux_w * aux
            teaching = (-F.log_softmax(s.float(), -1).gather(-1, teach[..., :1]).squeeze(-1) + F.binary_cross_entropy_with_logits(b.float(), teach[..., 1:].float(), reduction="none").sum(-1))
            teaching = (teaching * teach_mask).sum() / teach_mask.sum().clamp(min=1)
            loss = loss + self.teach_w * teaching
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            with torch.no_grad():
                stats = {"loss": float(loss), "pg": float((pg * m).sum() / n), "v": float((vl * m).sum() / n), "kl_on": float((k * m).sum() / n), "kl_off": float((k * (1 - m)).sum() / (1 - m).sum().clamp(min=1)), "on": int(m.sum()), "ret": float((r * m).sum()), "aux": float(aux), "aux_n": int(am.sum())}
        stats.update({"sil_n": len(self.sil), "gold_n": len(self.gold), "sil_adv": 0.0, "sil_loss": 0.0})
        stats.update({"teach_loss": float(teaching.detach()), "teach_n": int(teach_mask.sum())})
        if self.sil or self.gold:
            stats.update(self._imitate())
        self.net.eval()
        self.updates += 1
        if self.prior_every and self.updates % self.prior_every == 0:
            self.prior.load_state_dict(self.net.state_dict())
        return stats
