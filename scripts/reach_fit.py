import argparse
import copy
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import EFF, NA, NMEM, TB, first_hit, load_net, logp, policy, publish, replay_row, time_quantile, trunk_hash, view


BANDS = ((1, 10), (11, 30), (31, 100), (101, 300))


def npz_memmap(path, key):
    with zipfile.ZipFile(path) as archive, path.open("rb") as f:
        info = archive.getinfo(key + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"compressed array {path}:{key}")
        f.seek(info.header_offset)
        header = f.read(30)
        f.seek(int.from_bytes(header[26:28], "little") + int.from_bytes(header[28:30], "little"), 1)
        major, minor = np.lib.format.read_magic(f)
        shape, fortran, dtype = getattr(np.lib.format, f"read_array_header_{major}_{minor}")(f)
        return np.memmap(path, mode="r", dtype=dtype, shape=shape, offset=f.tell(), order="F" if fortran else "C")


@torch.no_grad()
def reconstruct(net, dev, x, incoming, sc, first, probe=None):
    states, views = [], []
    with torch.autocast("cuda", torch.bfloat16):
        for s in range(0, len(x), 192):
            sl = slice(s, s + 192)
            frame = torch.as_tensor(x[sl].copy(), device=dev)
            views.append(view(frame).float().cpu().numpy())
            inputs = [frame] + [torch.as_tensor(a[sl], device=dev) for a in (incoming, sc, first)]
            states.append(net.embed(*(a[None] for a in inputs)))
        z = torch.cat(states, 1)
        for block in net.blocks:
            parts = []
            for s in range(0, len(x), 512):
                left, end = max(0, s - net.ctx + 1), min(len(x), s + 512)
                part = block(z[:, left:end], net.bias(end - left, dev, z.dtype))
                parts.append(part[:, s - left:])
            z = torch.cat(parts, 1)
        base = net.norm(z)
    m0 = torch.zeros(1, 1, NMEM, device=dev)
    memory, _ = net.mem(base.float().contiguous(), m0)
    prev = torch.cat((m0, memory[:, :-1]), 1)
    with torch.autocast("cuda", torch.bfloat16):
        h = base + net.mem_out(prev.to(base.dtype)).to(base.dtype)
    if probe is not None and len(x) >= 1024:
        begin, width = 512, 512
        blank, _ = net.mem(base[:, begin:begin + width].float().contiguous(), m0)
        cold = torch.cat((m0, blank[:, :-1]), 1)
        with torch.autocast("cuda", torch.bfloat16):
            delta = (net.mem_out(prev[:, begin:begin + width]) - net.mem_out(cold)).float()
        sq = delta.square().mean(-1).squeeze(0).cpu().numpy()
        for lo, hi in ((0, 8), (8, 32), (32, 128), (128, 512)):
            key = f"gru_only_{lo}"
            count, total = probe.get(key, (0, 0.0))
            probe[key] = count + hi - lo, total + float(sq[lo:hi].sum(dtype=np.float64)) * net.d
    return h[0].half().cpu().numpy(), np.concatenate(views)


@torch.no_grad()
def prepare(net, dev, root=Path("runs/lab/One-explore/20261118"), tape_root=Path("runs/lab/One-grip/20261118/tapes")):
    lives, costs, tapes = [], {}, {}
    fingerprint = trunk_hash(net)
    for d in sorted(Path(tape_root).glob("A*-*")):
        meta = json.loads((d / "meta.json").read_text())
        if meta["meta"]["trunk"] != fingerprint:
            raise ValueError(f"{d} trunk differs from parent")
        tapes[d.name.split("-")[0]] = {p.stem: np.load(p, mmap_mode="r") for p in d.glob("*.npy")}
    for cfgfile in sorted(Path(root).glob("*/A*/config.json")):
        actor = cfgfile.parent
        cfg = json.loads(cfgfile.read_text())
        for path in sorted(actor.glob("kept/*.npz")):
            body, lid, end = map(int, re.fullmatch(r"b(\d+)_l(\d+)_t(\d+)(?:_award\d+)?", path.stem).groups())
            x = npz_memmap(path, "tok")
            with np.load(path) as f:
                incoming, sc, first, lit = [f[k] for k in ("pad", "sc", "first", "lit")]
                if end != int(f["end"]) or end - len(x) < int(f["start"]):
                    raise ValueError(f"bad recording span {path}")
            n, zero = len(x), end - len(x)
            probe = costs if actor.parent.name == "live5" and zero == 0 else None
            h, vw = reconstruct(net, dev, x, incoming, sc, first, probe)
            pad = np.concatenate((incoming[1:], incoming[-1:]))
            ef = np.lib.stride_tricks.sliding_window_view(np.pad(incoming[:, 1:], ((EFF - 1, 0), (0, 0))), EFF, axis=0)
            ef = replay_row("ef", np.ascontiguousarray(ef.transpose(0, 2, 1).reshape(n, -1)))
            incoming, pad = replay_row("pad", incoming), replay_row("pad", pad)
            ok = lit & np.r_[lit[1:] & ~first[1:], False]
            if zero:
                ok[:EFF - 1] = False
            fresh = np.any(incoming != pad, axis=1)
            known, joined = fresh.copy(), np.zeros(n, bool)
            mu = np.full((n, NA + 1), np.nan, np.float16)
            rs = np.zeros((n, 2), np.float16)
            if actor.parent.name == "live5":
                tp = tapes[actor.name]
                t = np.arange(zero, end)
                head, cap = int(tp["head"][0]), len(tp["h"])
                i = np.flatnonzero((t >= max(0, head - cap + 1)) & (t < head))
                ii = t[i] % cap
                if len(i):
                    if not np.array_equal(tp["lit"][ii, body], lit[i]) or not np.all(tp["lid"][ii, body] == lid):
                        raise ValueError(f"tape observation misalignment {path}")
                    a = i < n - 1
                    if not np.array_equal(replay_row("pad", tp["pad"][ii[a], body]), pad[i[a]]):
                        raise ValueError(f"tape action misalignment {path}")
                    diff = (h[i].astype(np.float32) - tp["h"][ii, body].astype(np.float32)) ** 2
                    for lo, hi in ((0, 8), (8, 32), (32, 128), (128, 512), (512, n)):
                        m = (i >= lo) & (i < hi)
                        key = ("crop" if zero else "boot") + f"_{lo}"
                        count, sq = costs.get(key, (0, 0.0))
                        costs[key] = (count + int(m.sum()), sq + float(diff[m].sum(dtype=np.float64)))
                    h[i], pad[i], mu[i], rs[i] = [replay_row(k, tp[k][ii, body]) for k in ("h", "pad", "mu", "rs")]
                    fresh[i], known[i], joined[i] = tp["fresh"][ii, body], True, True
                    ok[i] &= tp["ok"][ii, body] & ~tp["cut"][ii, body]
            unit = f"{cfg['seed']}:{body}"
            held = (cfg["seed"] + 17 * body) % 5 == 0
            lives.append(dict(tok=x, h=h, vw=vw, ef=ef, pad=pad, incoming=incoming, rs=rs, fresh=fresh, known=known,
                              joined=joined, mu=mu, first=first, lit=lit, ok=ok, source=str(actor), path=str(path),
                              body=body, zero=zero, held=held, unit=unit))
        if list(actor.glob("kept/*.npz")):
            print(f"prepared {actor} ({len(lives)} kept lives)", flush=True)
    if not lives:
        raise ValueError(f"no kept recordings under {root}")
    stats = dict(lives=len(lives), rows=sum(len(d["h"]) for d in lives), joined=sum(int(d["joined"].sum()) for d in lives),
                 held_lives=sum(d["held"] for d in lives), units=len({d["unit"] for d in lives}),
                 held_units=len({d["unit"] for d in lives if d["held"]}),
                 memory_rmse={key: dict(n=n, rms=(ss / (n * net.d)) ** .5) for key, (n, ss) in costs.items() if n})
    return lives, stats


def threshold(lives):
    scores = []
    for d in lives:
        mask = d["lit"][:-1] & d["lit"][1:] & ~d["first"][1:]
        scores.append(np.einsum("ij,ij->i", d["vw"][:-1], d["vw"][1:])[mask])
    return float(np.quantile(np.concatenate(scores), .25))


def examples(lives, theta, n, seed):
    rng = np.random.default_rng(seed)
    spans = []
    for d in lives:
        ticks = np.arange(len(d["ok"]))
        stop = np.minimum.accumulate(np.where(d["ok"], len(ticks)-1, ticks)[::-1])[::-1]
        spans.append(stop - ticks)
    lit = [np.flatnonzero(d["lit"]) for d in lives]
    result = []
    for lo, hi in ((0, 0), *BANDS, (-1, -1)):
        cross = lo < 0
        need = 300 if cross else max(1, lo)
        locs = [np.flatnonzero(s >= need) for s in spans]
        sizes = np.array([len(a) for a in locs])
        if not sizes.sum():
            raise ValueError(f"no continuous starts for band {lo} {hi}")
        for i in rng.choice(len(lives), n // 6, p=sizes/sizes.sum()):
            t = int(rng.choice(locs[i]))
            if cross:
                k = int(rng.integers(len(lives)-1))
                k += k >= i
                g = int(rng.choice(lit[k]))
                window = 300
            else:
                k = i
                window = int(rng.integers(lo, min(hi, spans[i][t]) + 1))
                g = t + window
            j = first_hit(lives[i]["vw"][t:t+window+1], lives[k]["vw"][g], theta)
            if j < 0 and not cross:
                raise ValueError("future goal failed to match its own frame")
            result.append((i, t, k, g, 301 if j < 0 else j, int(cross)))
    return np.asarray(result, dtype=np.int32)


def foils(lives, rows, seed):
    groups = defaultdict(list)
    for i, (life_id, _, _, _, j, _) in enumerate(rows):
        groups[(lives[life_id]["unit"], int(np.searchsorted(TB, j)))].append(i)
    shuffled = rows.copy()
    rng = np.random.default_rng(seed)
    for ids in groups.values():
        order = rng.permutation(ids)
        shuffled[order, 2:4] = rows[np.roll(order, 1), 2:4]
    return shuffled


def tensors(lives, rows, dev):
    def gather(field, target=False):
        cols = rows[:, 2:4] if target else rows[:, :2]
        return torch.as_tensor(np.stack([lives[life_id][field][t] for life_id, t in cols]), device=dev)
    return dict(x=gather("tok"), g=gather("tok", True), h=gather("h").float(), ef=gather("ef").float(),
                rs=gather("rs").float(), pad=gather("pad"), prev=gather("incoming"), fresh=gather("fresh"),
                known=gather("known"), j=torch.as_tensor(rows[:, 4], device=dev),
                w=torch.as_tensor(np.where(rows[:, 4] > 300, .3, 1.).astype("f"), device=dev))


def delivered(logits, bt):
    joint = logp(logits, bt["pad"], bt["fresh"])
    draw = logp(logits, bt["pad"], torch.ones_like(bt["fresh"]))
    hold = logp(logits, bt["pad"], torch.zeros_like(bt["fresh"]))
    repeat = (bt["pad"] == bt["prev"]).all(-1)
    return torch.where(bt["known"], joint, torch.where(repeat, torch.logaddexp(draw, hold), draw))


def fit_arm(net, lives, rows, draws, dev, rate, label):
    opt = torch.optim.AdamW(net.goal.parameters(), lr=rate)
    for step_id, idx in enumerate(draws, 1):
        bt = tensors(lives, rows[idx], dev)
        with torch.autocast("cuda", torch.bfloat16):
            tl, res = net.goal(bt["x"], bt["g"], bt["h"])
            base = net.act(bt["h"], bt["ef"], bt["rs"])
        j = bt["j"].float()
        target = torch.bucketize(j, torch.as_tensor(TB, device=dev).float())
        time = (F.cross_entropy(tl.float(), target, reduction="none") * bt["w"]).sum() / bt["w"].sum()
        adv = ((time_quantile(tl.detach()) - j) / j.clamp_min(4)).clamp(-2, 2).exp()
        adv *= (j >= 1) & (j <= 300)
        action = -(adv * delivered(base + res.float(), bt)).sum() / adv.sum().clamp_min(1e-6)
        opt.zero_grad(set_to_none=True)
        (time + action).backward()
        torch.nn.utils.clip_grad_norm_(net.goal.parameters(), 1.)
        opt.step()
        if step_id % 128 == 0:
            print(label, step_id, float(time.detach()), float(action.detach()), flush=True)


def held_read(net, lives, rows, foil, dev, modal):
    records = []
    for s in range(0, len(rows), 32):
        r, f = rows[s:s+32], foil[s:s+32]
        bt = tensors(lives, r, dev)
        gf = torch.as_tensor(np.stack([lives[life_id]["tok"][t] for life_id, t in f[:, 2:4]]), device=dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            tl, res = net.goal(bt["x"], bt["g"], bt["h"])
            _, other = net.goal(bt["x"], gf, bt["h"])
            base = net.act(bt["h"], bt["ef"], bt["rs"])
        lp = delivered(base, bt)
        records.append(torch.stack((delivered(base+res.float(), bt)-lp, delivered(base+other.float(), bt)-lp, tl.argmax(-1)), 1).cpu().numpy())
    a = np.concatenate(records)
    target = np.searchsorted(TB, rows[:, 4])
    err = np.abs(a[:, 2] - target)
    band = {}
    for lo, hi in BANDS:
        v = a[(rows[:, 4] >= lo) & (rows[:, 4] <= hi)]
        band[f"{lo}-{hi}"] = dict(n=len(v), real=float(v[:, 0].mean()), swapped=float(v[:, 1].mean())) if len(v) else dict(n=0)
    return dict(n=len(a), exact=float((err==0).mean()), within_one=float((err<=1).mean()), modal=float((target==modal).mean()),
                true_bin_counts=np.bincount(target, minlength=len(TB)+1).tolist(), predicted_bin_counts=np.bincount(a[:, 2].astype(int), minlength=len(TB)+1).tolist(), gain=band)


def match(lives, rows, theta):
    groups = defaultdict(list)
    for i, (life_id, t, k, g, j, cross) in enumerate(rows):
        if not cross and 0 < j <= 300 and lives[life_id]["fresh"][t] and lives[life_id]["known"][t]:
            band = int(np.searchsorted([10,30,100,300], j))
            groups[lives[life_id]["unit"], band, bytes(lives[life_id]["incoming"][t])].append(i)
    pairs, used = [], set()
    for group, ids in sorted(groups.items()):
        for a in ids:
            life_id, t, _, g = rows[a, :4]
            if (life_id,t) in used:
                continue
            choices = []
            for b in ids:
                m, u, _, v = rows[b, :4]
                if (m,u) in used or (m == life_id and not (v < t or g < u)):
                    continue
                if lives[life_id]["pad"][t,0] == lives[m]["pad"][u,0]:
                    continue
                sim = float(lives[life_id]["vw"][t] @ lives[m]["vw"][u])
                if sim >= .85 and lives[life_id]["vw"][g] @ lives[m]["vw"][v] < theta:
                    choices.append((sim, b))
            if choices:
                best, b = max(choices)
                used.update([(life_id,t),tuple(rows[b,:2])])
                pairs.append((a,b))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


@torch.no_grad()
def preferences(net, lives, rows, pairs, dev, old=None):
    full, stick = [], []
    for s in range(0, len(pairs), 32):
        a, b = (rows[i] for i in pairs[s:s+32].T)
        score = []
        for here in (a,b):
            bt = tensors(lives, here, dev)
            with torch.autocast("cuda", torch.bfloat16):
                base = net.act(bt["h"], bt["ef"], bt["rs"])
            here_scores = []
            for goal in (a,b):
                g = torch.as_tensor(np.stack([lives[life_id]["tok"][t] for life_id,t in goal[:,2:4]]), device=dev)
                if old is None:
                    with torch.autocast("cuda", torch.bfloat16):
                        _, res = net.goal(bt["x"], g, bt["h"])
                    logits = base + res.float()
                    choice = policy(logits)[0].log()
                else:
                    choice = old(bt["x"], g)
                pads = [torch.as_tensor(np.stack([lives[life_id]["pad"][t] for life_id,t in z[:,:2]]), device=dev) for z in (a,b)]
                logodds = choice.gather(1,pads[0][:,:1].long())[:,0] - choice.gather(1,pads[1][:,:1].long())[:,0]
                joint = logodds if old else logp(logits,pads[0],bt["fresh"]) - logp(logits,pads[1],bt["fresh"])
                here_scores.append(torch.stack((joint, logodds),1).cpu().numpy())
            score.append(np.stack(here_scores,1))
        arr = np.stack(score,1)
        full.extend(arr[:,:,:,0])
        stick.extend(arr[:,:,:,1])
    return tuple(np.asarray(v).reshape(-1,2,2) for v in (full,stick))


def rank_stats(pref, units, baseline=None):
    diff = pref[:,:,0] - pref[:,:,1]
    scores = (diff > 0).astype(float) + .5 * (diff == 0)
    if baseline is not None:
        other = baseline[:,:,0] - baseline[:,:,1]
        scores -= (other > 0).astype(float) + .5 * (other == 0)
    means = np.array([scores[units == k].mean() for k in np.unique(units)])
    boot = np.random.default_rng(4005).choice(means, (4000,len(means))).mean(1)
    out = dict(equal_body=float(means.mean()), interval=np.quantile(boot,[.025,.975]).tolist(), n=len(scores), units=len(means))
    if baseline is None:
        out["both_actions_preferred_when_requested"] = float(((pref[:,:,0]>0) & (pref[:,:,1]<0)).mean())
    return out


def coverage_rows(lives, theta):
    groups, spans, options = defaultdict(list), [], {}
    for life_id, d in enumerate(lives):
        ticks = np.arange(len(d["ok"]))
        stop = np.minimum.accumulate(np.where(d["ok"], len(ticks) - 1, ticks)[::-1])[::-1]
        spans.append(stop - ticks)
        for t in np.flatnonzero(d["known"] & d["fresh"] & (stop > ticks)):
            groups[d["unit"], d["incoming"][t].tobytes()].append((life_id, int(t)))
    lags = np.array([1, 3, 6, 10, 15, 22, 30, 45, 68, 100, 150, 220, 300])

    def achieved(life_id, t):
        key = (life_id, t)
        if key not in options:
            vw = lives[life_id]["vw"]
            ans = [[], [], [], []]
            for lag in lags[lags <= spans[life_id][t]]:
                g = t + int(lag)
                j = first_hit(vw[t:g+1], vw[g], theta)
                if j > 0:
                    band = int(np.searchsorted([10, 30, 100, 300], j))
                    ans[band].append((life_id, t, life_id, g, j, 0))
            options[key] = ans
        return options[key]
    rows, used = [], set()
    counts = np.zeros(4, int)
    for group, ids in sorted(groups.items()):
        if len(ids) < 2:
            continue
        starts = np.stack([lives[life_id]["vw"][t] for life_id, t in ids])
        stick = np.array([lives[life_id]["pad"][t, 0] for life_id, t in ids])
        sim = starts @ starts.T
        ai, bi = np.nonzero(np.triu((sim >= .85) & (stick[:, None] != stick[None, :]), 1))
        for k in np.argsort(-sim[ai, bi], kind="stable"):
            life_id, t = ids[ai[k]]
            m, u = ids[bi[k]]
            if (life_id,t) in used or (m,u) in used:
                continue
            a, b = achieved(life_id,t), achieved(m,u)
            pair = None
            for band in np.argsort(counts, kind="stable"):
                for row in a[band]:
                    for alt in b[band]:
                        if life_id == m and not (row[3] < u or alt[3] < t):
                            continue
                        if lives[life_id]["vw"][row[3]] @ lives[m]["vw"][alt[3]] < theta:
                            pair = (row, alt)
                            break
                    if pair:
                        break
                if pair:
                    counts[band] += 1
                    rows.extend(pair)
                    used.update(((life_id,t), (m,u)))
                    break
    return np.asarray(rows, np.int32).reshape(-1, 6), np.arange(len(rows), dtype=int).reshape(-1, 2)


def witness_report(lives, theta):
    rng = np.random.default_rng(11182026)
    groups, examples = {}, {}
    coverage = dict(sampled=0, interrupted=0, missing_position=0, at_request=0, at_request_far=0)
    for life in lives:
        path = Path(life["path"])
        body, zero = int(life["body"]), int(life["zero"])
        vw = np.asarray(life["vw"])
        lit, first = np.asarray(life["lit"], bool), np.asarray(life["first"], bool)
        n = len(vw)
        with np.load(path) as kept:
            camera = kept["pad"][:, 4:8].any(1)
        pos, level = np.full((n, 3), np.nan, np.float32), np.zeros(n, np.int32)
        for chunk in sorted((path.parents[1] / "telem").glob("t*.npz")):
            k = int(chunk.stem[1:])
            if k + 600 <= zero - 1 or k >= zero - 1 + n:
                continue
            with np.load(chunk) as z:
                loc, lev = z["pos"][:, body], z["level"][:, body]
            lo, hi = max(k, zero - 1), min(k + len(loc), zero - 1 + n)
            if hi > lo:
                out = slice(lo - zero + 1, hi - zero + 1)
                pos[out], level[out] = loc[lo-k:hi-k], lev[lo-k:hi-k]
        ok = (level > 0) & np.isfinite(pos).all(1) & (pos != 0).any(1)
        for t in range(100, n - 100, 10):
            g, stop = t - int(rng.integers(30, 101)), t + 101
            coverage["sampled"] += 1
            if not lit[g:stop].all() or first[g+1:stop].any():
                coverage["interrupted"] += 1
                continue
            if not ok[g] or not ok[t:stop].all():
                coverage["missing_position"] += 1
                continue
            similarity = np.einsum("ij,j->i", vw[t:stop], vw[g], dtype=np.float32)
            near = (level[t:stop] == level[g]) & (np.linalg.norm(pos[t:stop] - pos[g], axis=1) <= 100)
            if similarity[0] >= theta:
                coverage["at_request"] += 1
                coverage["at_request_far"] += int(not near[0])
                continue
            hits = np.flatnonzero(similarity[1:] >= theta) + 1
            hit = int(hits[0]) if len(hits) else 100
            stable = (level[t:t+hit+1] == level[t]).all() and np.linalg.norm(pos[t:t+hit+1] - pos[t], axis=1).max() <= 50
            pressed = bool(camera[t+1:t+hit+1].any())
            labels = ["all", "start_inside" if near[0] else "start_outside"]
            if stable:
                labels.append("stationary_camera_pressed" if pressed else "stationary_without_camera")
            if near.any() and not near[0]:
                labels.append("physical_reentry")
            if similarity[0] < theta - 0.1:
                labels += ["actor_eligible/" + name for name in labels]
                entries = np.flatnonzero(~near[:-1] & near[1:]) + 1
                case = None
                if len(hits) and not near[hit]:
                    case = "stationary_camera_far" if stable and pressed else "far_at_alarm"
                elif len(hits) and near[hit] and len(entries) and entries[0] <= hit:
                    case = "near_after_reentry"
                elif not len(hits) and len(entries):
                    case = "physical_reentry_missed"
                if case:
                    kept = examples.setdefault(case, [])
                    if len(kept) < 3 and life["unit"] not in [row["unit"] for row in kept]:
                        dt = int(hit if len(hits) else entries[0])
                        kept.append(dict(path=str(path), unit=life["unit"], body=body, start=t+zero, goal_offset=g-t, event_offset=dt,
                                         same_level=bool(level[t+dt] == level[g]), distance=float(np.linalg.norm(pos[t+dt] - pos[g])),
                                         start_cos=float(similarity[0]), event_cos=float(similarity[dt])))
            for name in labels:
                row = groups.setdefault(name, dict(attempts=0, witnessed=0, near_at_witness=0, far_at_witness=0, inside_without_reentry_at_witness=0, physical_reentries=0, physical_reentries_without_witness=0))
                row["attempts"] += 1
                row["witnessed"] += int(len(hits) > 0)
                row["near_at_witness"] += int(len(hits) > 0 and near[hit])
                row["far_at_witness"] += int(len(hits) > 0 and not near[hit])
                row["inside_without_reentry_at_witness"] += int(len(hits) > 0 and near[:hit+1].all())
                returned = bool(np.any(~near[:-1] & near[1:]))
                row["physical_reentries"] += int(returned)
                row["physical_reentries_without_witness"] += int(returned and not len(hits))
    return dict(threshold=float(theta), coverage=coverage, groups=groups, examples=examples, held_lives=len(lives),
                stationary="Within 50 units of start through first witness or timeout, camera classified by delivered C buttons.",
                scoring="Past goal age 30-100 ticks. Start unmatched, 100-tick follow-up, same-level 3D distance <=100 at first pixel hit. Positions score only.")


def old_grid_scorer(net, device):
    path = Path("runs/lab/Astra/20261117/plan/action_effect/token_goal/native/command.pt")
    weights = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["net"]
    for key, value in net.enc.state_dict().items():
        if not torch.equal(value.cpu(), weights["enc." + key]):
            raise ValueError("historical grid scorer needs its original frame encoder")
    norm, context, read, actions = [weights["steer_grid_" + k].to(device).float() for k in ("norm", "context", "read", "actions")]
    rows, cols = [(torch.arange(n, device=device) + 0.5) / n for n in (15, 20)]
    xy = torch.stack(torch.meshgrid(rows, cols, indexing="ij"), -1).reshape(-1, 2).flip(-1)

    def pool(x):
        return F.adaptive_avg_pool2d(x.reshape(len(x), 15, 20, -1).permute(0, 3, 1, 2), (3, 3)).flatten(1)

    def flow(m):
        mass = m.sum(2, keepdim=True)
        delta = m @ xy / mass.clamp_min(1e-8) - xy
        delta = delta - (delta * mass).sum(1, keepdim=True) / mass.sum(1, keepdim=True).clamp_min(1e-8)
        return pool(torch.cat((delta, delta.abs(), mass), -1))

    @torch.no_grad()
    def score(x, g):
        scores = []
        with torch.autocast(torch.device(device).type, enabled=False):
            for current, goal in zip(x.split(32), g.split(32)):
                a, b = current.flatten(1, 2).float(), goal.flatten(1, 2).float()
                sim = 14 * (F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(1, 2))
                m = sim.softmax(2) * sim.softmax(1)
                feature = torch.cat((flow(m), flow(m.transpose(1, 2)), pool((b - a) / 32)), 1)
                z = ((feature - norm[0]) / norm[1]).clamp(-5, 5)
                z = torch.cat((z[:, :90] / 90**0.5, z[:, 90:] / 576**0.5), 1)
                e = net.enc(current.float().div(32).clamp(-4, 4).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last))
                coords = (F.normalize(e, dim=1) @ context[:-1] + context[-1]).clamp(-3, 3)
                mult = torch.cat((torch.ones_like(coords[:, :1]), .35 * coords), 1)
                scores.append((mult[:, :, None] * z[:, None]).flatten(1) @ read.flatten(0, 1) @ actions.T)
        return torch.cat(scores)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", type=Path, default=Path("runs/lab/One-native/20261118/parent.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/lab/One-reach/20261118/fit"))
    ap.add_argument("--reach-init", type=Path, default=Path("runs/lab/One-explore/20261118/psi_gated.pt"))
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--steps", type=int, default=768)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    torch.cuda.set_per_process_memory_fraction(min(1., 27_000_000_000/torch.cuda.get_device_properties(dev).total_memory), dev)
    torch.set_num_threads(2)
    torch.manual_seed(18112026)
    net, parent, missing = load_net(args.parent, dev)
    if any(k.startswith("reach.") for k in missing):
        reach_state = torch.load(args.reach_init, map_location="cpu", weights_only=True)
        net.reach.load_state_dict(reach_state["reach"])
    net.requires_grad_(False)
    net.goal.requires_grad_(True)
    initial = copy.deepcopy(net.goal.state_dict())
    lives, stats = prepare(net, dev)
    train = [d for d in lives if not d["held"]]
    held = [d for d in lives if d["held"]]
    if {d["unit"] for d in train} & {d["unit"] for d in held}:
        raise ValueError("body leakage")
    theta = threshold(train)
    tr = examples(train, theta, args.batch * args.steps + 6, 101)
    ctrl = foils(train, tr, 102)
    draws = np.random.default_rng(103).permutation(len(tr))[:args.steps*args.batch].reshape(args.steps,args.batch)
    report = dict(data=stats, theta=theta, steps=args.steps, batch=args.batch, training_pairs=int(draws.size),
                  fixed_training_foils=float((tr[:,2:4] == ctrl[:,2:4]).all(1).mean()), arms={})
    print("prepared", json.dumps(report), flush=True)

    def save_checkpoint(name):
        state = {k: v.cpu() for k, v in net.state_dict().items()}
        publish(dict(kind=parent["kind"], cfg=parent["cfg"], net=state, rl_updates=parent["rl_updates"], theta=theta), args.out / name)

    save_checkpoint("start.pt")
    saved = {}
    for arm, labels, name in (("aligned", tr, "net.pt"), ("shuffled", ctrl, "shuffled.pt")):
        net.goal.load_state_dict(initial)
        fit_arm(net, train, labels, draws, dev, args.lr, arm)
        saved[arm] = copy.deepcopy(net.goal.state_dict())
        save_checkpoint(name)
    training_bins = np.searchsorted(TB,tr[:,4])
    modal = np.bincount(training_bins).argmax()
    ev = examples(held, theta, 24576, 104)
    alt = foils(held, ev, 105)
    for arm, weights in saved.items():
        net.goal.load_state_dict(weights)
        report["arms"][arm] = held_read(net, held, ev, alt, dev, modal)
    for tag, candidates, pairs in (("preference", ev, match(held, ev, theta)),
                                   ("coverage", *coverage_rows(held, theta))):
        if not len(pairs):
            report[tag] = dict(n=0, passed=None)
            continue
        units = np.array([held[candidates[a,0]]["unit"] for a,b in pairs])
        pref = {}
        for arm, weights in saved.items():
            net.goal.load_state_dict(weights)
            pref[arm] = preferences(net, held, candidates, pairs, dev)
        historical = old_grid_scorer(net, dev)
        _, prior = preferences(net, held, candidates, pairs, dev, historical)
        results = {}
        for k, metric in enumerate(("pad", "stick")):
            aligned, shuffled = pref["aligned"][k], pref["shuffled"][k]
            results[metric] = dict(aligned=rank_stats(aligned,units), shuffled=rank_stats(shuffled,units),
                                   aligned_minus_shuffle=rank_stats(aligned,units,shuffled))
        results["stick"]["old"] = rank_stats(prior,units)
        results["stick"]["aligned_minus_old"] = rank_stats(pref["aligned"][1], units, prior)
        results["pass"] = (results["pad"]["aligned"]["interval"][0] > .5 and
                           results["pad"]["aligned_minus_shuffle"]["interval"][0] > 0)
        target = "pairs.npz" if tag == "preference" else "coverage.npz"
        np.savez(args.out / target, rows=candidates, pairs=pairs, units=units, held_paths=[d["path"] for d in held],
                 aligned=pref["aligned"][0], shuffled=pref["shuffled"][0], sticks=pref["aligned"][1], old=prior)
        report[tag] = results
    report["witness"] = witness_report(held, theta)
    report["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(dev)
    report["goal_parameters"] = sum(p.numel() for p in net.goal.parameters())
    report["llm_calls"] = 0
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
