import json
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from couch.agent.s2 import S2, parse
from couch.configs import load as load_cfg


def build_progress_sheet(ids, rgbs, metas, out_path):
    k = len(ids)
    cols = min(4, max(1, k))
    rows = (k + cols - 1) // cols
    W, H, top = 160, 120, 18
    img = Image.new("RGB", (cols * W, rows * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for idx, (nid, rgb, m) in enumerate(zip(ids, rgbs, metas)):
        r, c = divmod(idx, cols)
        x0, y0 = c * W, r * (H + top)
        tile = Image.fromarray(rgb).resize((W, H), Image.Resampling.BILINEAR)
        img.paste(tile, (x0, y0 + top))
        tag = f"#{nid} d={m['depth']} v={m['visits']}"
        if m.get("tier") is not None:
            tag += f" prev={m['tier']}"
        dr.text((x0 + 3, y0 + 2), tag, fill=(240, 240, 120))
    img.save(out_path, quality=90)
    return out_path


class FrontierBank:
    """Training-only deduplicated bank of agent-discovered keyframes for decaying VLM progress grading (H7-strict)."""

    def __init__(self, cap=512, sim_thresh=0.84):
        self.cap = int(cap)
        self.sim_thresh = float(sim_thresh)
        self.items = []  # list of dicts: {id, vp, vp_mean, geo, aff, vis, rgb, depth, visits, tier, shown}
        self.next_id = 0

    def __len__(self):
        return len(self.items)

    def n_labeled(self):
        return sum(1 for x in self.items if x["tier"] is not None)

    @staticmethod
    def _pair_sim(vp_a, vm_a, vps_b, vms_b):
        tok = (vps_b.float() * vp_a[None].float()).sum(dim=-1).mean(dim=-1)
        pool = vms_b @ vm_a
        return 0.65 * tok + 0.35 * pool

    @torch.no_grad()
    def maybe_add(self, vp, geo, aff, vis, rgb_u8, depth):
        vp_u = F.normalize(vp.detach().float(), dim=-1)
        vp_c = vp_u.cpu().to(torch.float16)
        v_mean = F.normalize(vp_u.mean(dim=0), dim=0).cpu()
        if self.items:
            vps = torch.stack([x["vp"] for x in self.items], dim=0)
            vms = torch.stack([x["vp_mean"] for x in self.items], dim=0)
            sims = self._pair_sim(vp_c, v_mean, vps, vms)
            best_s, best_i = sims.max(dim=0)
            if float(best_s) >= self.sim_thresh:
                it = self.items[int(best_i)]
                it["visits"] += 1
                it["depth"] = max(it["depth"], int(depth))
                return it["id"]
        nid = self.next_id
        self.next_id += 1
        rec = {
            "id": nid,
            "vp": vp_c,
            "vp_mean": v_mean,
            "geo": geo.detach().cpu().to(torch.float16),
            "aff": aff.detach().cpu().to(torch.float16),
            "vis": vis.detach().cpu().to(torch.float16),
            "rgb": np.asarray(rgb_u8, np.uint8).copy(),
            "depth": int(depth),
            "visits": 1,
            "tier": None,
            "shown": 0,
        }
        if len(self.items) < self.cap:
            self.items.append(rec)
        else:
            unlab = [(i, x) for i, x in enumerate(self.items) if x["tier"] is None]
            if unlab:
                drop_i = max(unlab, key=lambda p: (-(p[1]["depth"]), p[1]["visits"]))[0]
                self.items[drop_i] = rec
        return nid

    def select_for_teacher(self, k=16):
        """Pick 16 maximally informative keyframes: ~12 diverse unlabeled frontier states + up to 4 labeled scale anchors."""
        if len(self.items) < 4:
            return []
        labeled = [x for x in self.items if x["tier"] is not None]
        unlabeled = [x for x in self.items if x["tier"] is None]
        picked = []
        if labeled:
            by_t = sorted(labeled, key=lambda x: (x["tier"], x["depth"]))
            idxs = np.unique(np.linspace(0, len(by_t) - 1, min(4, len(by_t))).round().astype(int))
            picked.extend(by_t[int(i)] for i in idxs)
        pool = sorted(unlabeled, key=lambda x: (-x["depth"], x["shown"], x["visits"]))
        for cand in pool:
            if len(picked) >= k:
                break
            if not picked:
                picked.append(cand)
            else:
                vps = torch.stack([p["vp"] for p in picked], dim=0)
                vms = torch.stack([p["vp_mean"] for p in picked], dim=0)
                if float(self._pair_sim(cand["vp"], cand["vp_mean"], vps, vms).max()) < 0.82:
                    picked.append(cand)
        if len(picked) < k:
            used = {x["id"] for x in picked}
            for cand in pool:
                if len(picked) >= k:
                    break
                if cand["id"] not in used:
                    picked.append(cand); used.add(cand["id"])
        return picked[:k]

    def apply_tiers(self, tier_map):
        by_id = {x["id"]: x for x in self.items}
        n_upd = 0
        for nid, t in tier_map.items():
            if nid in by_id:
                by_id[nid]["tier"] = int(max(0, min(5, t)))
                by_id[nid]["shown"] += 1
                n_upd += 1
        return n_upd

    def fit_potential(self, u_net, opt_u, dev, steps=40, batch_pairs=128, smooth_batch=None):
        """Train U_task via pairwise Bradley-Terry ranking + calibrated tier regression + temporal smoothness."""
        lab = [x for x in self.items if x["tier"] is not None]
        if len(lab) < 10:
            return 0.0, 0.0
        # Deterministic 80/20 split by keyframe ID so held-out ranking accuracy is honest (R978)!
        tr = [x for x in lab if (x["id"] % 5) != 0]
        va = [x for x in lab if (x["id"] % 5) == 0]
        if len(va) < 3 or len(tr) < 6:
            tr, va = lab[:-2], lab[-2:]

        def _pack(xs):
            g = torch.stack([x["geo"] for x in xs], 0).to(dev, torch.float32)
            a = torch.stack([x["aff"] for x in xs], 0).to(dev, torch.float32)
            v = torch.stack([x["vis"] for x in xs], 0).to(dev, torch.float32)
            y = torch.tensor([x["tier"] for x in xs], device=dev, dtype=torch.float32)
            return g, a, v, y

        g_tr, a_tr, v_tr, y_tr = _pack(tr)
        g_va, a_va, v_va, y_va = _pack(va)

        # Build all strictly ordered pairs (tier_i > tier_j)
        diff_tr = y_tr[:, None] - y_tr[None, :]
        pi, pj = (diff_tr >= 1.0).nonzero(as_tuple=True)
        if len(pi) < 4:
            return 0.0, 0.0

        u_net.train()
        loss_val = 0.0
        for _ in range(steps):
            opt_u.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                u_pred, _ = u_net(g_tr, a_tr, v_tr)
            l_reg = 4.0 * F.mse_loss(u_pred, y_tr / 5.0)
            sel = torch.randint(0, len(pi), (min(batch_pairs, len(pi)),), device=dev)
            ii, jj = pi[sel], pj[sel]
            gap = (y_tr[ii] - y_tr[jj]).clamp(1.0, 5.0)
            l_rank = F.softplus(-4.0 * (u_pred[ii] - u_pred[jj]) + 0.15 * gap).mean()
            loss = l_reg + 1.0 * l_rank
            if smooth_batch is not None:
                gs, as_, vs, sm = smooth_batch
                with torch.autocast("cuda", torch.bfloat16):
                    u_s, _ = u_net(gs, as_, vs)
                du = (u_s[:, 1:] - u_s[:, :-1]).pow(2)
                loss = loss + 0.25 * (du * sm.float()).sum() / sm.float().sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(u_net.parameters(), 2.0)
            opt_u.step()
            loss_val = float(loss.detach())

        # Evaluate honest held-out pairwise ranking accuracy on unseen keyframes (va vs va, or va vs tr if va tiny)
        u_net.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            u_va, _ = u_net(g_va, a_va, v_va)
            u_tr2, _ = u_net(g_tr, a_tr, v_tr)
        u_all = torch.cat([u_va, u_tr2], 0)
        y_all = torch.cat([y_va, y_tr], 0)
        # Strictly pairs involving at least one held-out validation keyframe!
        n_va = len(va)
        d_val = y_va[:, None] - y_all[None, :]
        ok_pos = d_val >= 1.0
        ok_neg = d_val <= -1.0
        cor = ((u_va[:, None] > u_all[None, :]) & ok_pos).sum() + ((u_va[:, None] < u_all[None, :]) & ok_neg).sum()
        tot = ok_pos.sum() + ok_neg.sum()
        val_acc = float(cor.float() / tot.clamp(min=1).float())
        return val_acc, loss_val


class ProgressTeacher:
    """Strictly decaying async VLM ordinal progress grader (H6/H7-strict, 0 LLM at test time)."""

    def __init__(self, game, out_dir, max_calls=8, schedule_min=(1.5, 4.0, 7.5, 12.0, 18.0, 26.0, 36.0, 48.0),
                 model="gpt-6.2-astra", effort="low"):
        self.game = game
        self.out = Path(out_dir) / "teacher"
        self.out.mkdir(parents=True, exist_ok=True)
        self.max_calls = int(max_calls)
        self.schedule = [float(t) for t in list(schedule_min)[:self.max_calls]]
        self.calls_made = 0
        self.total_tokens = 0
        self.pending: tuple | None = None
        cfg = load_cfg(game)
        self.brief = cfg["brief"].strip()
        self.context = cfg.get("teach", {}).get("context", "").strip()
        self.s2 = S2(model=model, effort=effort, timeout=90.0) if self.max_calls > 0 else None

    def should_call(self, elapsed_min, bank_n):
        if self.s2 is None or self.pending is not None:
            return False
        if self.calls_made >= len(self.schedule):
            return False
        return (elapsed_min >= self.schedule[self.calls_made]) and (bank_n >= 10)

    def submit(self, bank, elapsed_min, bh):
        picked = bank.select_for_teacher(k=16)
        if len(picked) < 6:
            return False
        call_id = self.calls_made + 1
        ids = [x["id"] for x in picked]
        rgbs = [x["rgb"] for x in picked]
        metas = [{"id": x["id"], "depth": x["depth"], "visits": x["visits"], "tier": x["tier"]} for x in picked]
        sheet = build_progress_sheet(ids, rgbs, metas, self.out / f"call_{call_id:02d}.jpg")
        prompt = (
            f"GAME BRIEF:\n{self.brief[:2400]}\n\n"
            f"CONTEXT: {self.context}\n\n"
            f"The attached image shows {len(ids)} numbered frames (#ID) reached by the agent during play.\n"
            f"Header shows #ID, d=scene transitions since power-on, v=visits, and prev=prior tier if previously graded.\n"
            f"Frame metadata: {json.dumps(metas)}\n\n"
            f"TASK: Based strictly on the game's manual objective, assign EVERY frame ID an integer progress tier 0..5:\n"
            f"  0 = trap, drowning/water/lava hazard, facing a wall, stuck menu/pause, or dead end\n"
            f"  1 = starting/spawn area or aimless wandering near start\n"
            f"  2 = moving along a meaningful path/bridge/corridor or engaging early enemies\n"
            f"  3 = strong forward landmark (e.g. castle doorstep, doorway, higher platform, good combat position)\n"
            f"  4 = entered a new interior/area/course (d>=1) or climbed significantly toward the objective\n"
            f"  5 = deepest frontier closest to the objective (e.g. painting/course interior, upper mountain, boss/star, winning combat)\n"
            f"Keep tiers consistent with any `prev=` anchors unless a much deeper new area shifts the top.\n"
            f"Do NOT give controller instructions. Respond ONLY with valid JSON:\n"
            f'{{"tiers": {{"<id>": <0..5>, ...}}, "note": "<one short sentence>"}}'
        )
        fut = self.s2.ask(prompt, frames=[sheet], scale=1)
        self.pending = (fut, ids, call_id, round(elapsed_min, 2), round(bh, 3), time.time())
        self.calls_made += 1
        return True

    def poll(self, bank):
        if self.pending is None:
            return None
        fut, ids, call_id, t_min, bh, t0 = self.pending
        if not fut.done():
            return None
        self.pending = None
        valid = set(ids)
        try:
            raw = fut.result()
            parsed = raw if isinstance(raw, dict) else (parse(raw) if isinstance(raw, str) else None)
        except Exception as e:
            raw, parsed = f"ERROR: {e}", None
        tier_map, note = {}, ""
        if isinstance(parsed, dict):
            note = str(parsed.get("note") or "")
            raw_t = parsed.get("tiers") or {}
            if isinstance(raw_t, dict):
                for k_s, v in raw_t.items():
                    try:
                        nid = int(str(k_s).lstrip("#"))
                        if nid in valid:
                            tier_map[nid] = int(round(float(v)))
                    except Exception:
                        pass
        n_upd = bank.apply_tiers(tier_map)
        self.total_tokens = int(self.s2.tokens) if self.s2 else 0
        rec = {
            "call": call_id, "min": t_min, "bh": bh, "sec": round(time.time() - t0, 2),
            "n_upd": n_upd, "tiers": tier_map, "note": note,
            "tokens": self.total_tokens, "calls_per_bh": round(self.calls_made / max(bh, 0.05), 3),
        }
        with open(self.out / "calls.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    def close(self):
        if self.s2 is not None:
            try:
                self.s2.close()
            except Exception:
                pass
            self.s2 = None


class BreakthroughReplay:
    """CPU prioritized own-experience breakthrough buffer for bounded discrete self-imitation (H3-strict)."""

    def __init__(self, cap=96):
        self.cap = int(cap)
        self.buf = []  # list of (priority, dict of CPU tensors of shape (T, ...))

    def __len__(self):
        return len(self.buf)

    def add(self, priority, sample):
        p = float(priority)
        if len(self.buf) < self.cap:
            self.buf.append((p, sample))
        else:
            min_i = min(range(len(self.buf)), key=lambda i: self.buf[i][0])
            if p > self.buf[min_i][0]:
                self.buf[min_i] = (p, sample)

    def sample_batch(self, batch_size, device):
        if len(self.buf) < batch_size:
            return None
        pris = np.array([max(x[0], 1e-3) for x in self.buf], np.float64)
        probs = pris / pris.sum()
        idxs = np.random.choice(len(self.buf), size=batch_size, replace=False, p=probs)
        keys = self.buf[0][1].keys()
        out = {}
        for k in keys:
            out[k] = torch.stack([self.buf[int(i)][1][k] for i in idxs], dim=0).to(device, non_blocking=True)
        return out
