import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.adapter.base import stick_dir
from couch.agent.one import REACH, WAYS, Tape, TwoHot, kl_probs, load_net, parts, read_window, seams, stack_windows, tok, unroll
from ladder import ZONES, zone
from summit import load

LAGS, P, T = (4, 8, 16, REACH), 448, 192
PRICES = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0)
PLACES = ("no position (menus, fades)", "moat") + tuple(ZONES)


@torch.no_grad()
def agreement(net, tp, dev, rng, batches=6, B=8):
    th, out = TwoHot().to(dev), {k: [] for k in ("fed", "withheld", "fed, read without its intent")}
    for _ in range(batches):
        picks = [(tp, b, int(rng.integers(tp.oldest + P + 64, int(tp.ready()[b]) - T - 2))) for b in rng.integers(0, tp.n, B)]
        bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(*p, T, P) for p in picks]).items()}
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = unroll(net, bt).float()
        mu = bt["mu"][:, P:P + T].float()
        q = parts(net, th, bt, h, P, PRICES, 0.995)
        m = q["valid"] & q["f"] & torch.isfinite(mu).all(-1) & (bt["left"][:, P:P + T] > 0)
        fed = q["way"] < WAYS
        out["fed"].append(kl_probs(mu.nan_to_num(0.5), q["lg"], net.floor)[m & fed].cpu())
        out["withheld"].append(kl_probs(mu.nan_to_num(0.5), q["lg"], net.floor)[m & ~fed].cpu())
        plain = parts(net, th, bt | {"left": torch.zeros_like(bt["left"])}, h, P, PRICES, 0.995)
        out["fed, read without its intent"].append(kl_probs(mu.nan_to_num(0.5), plain["lg"], net.floor)[m & fed].cpu())
    return {k: {"rows": len(x), "kl_mean": round(float(x.mean()), 5), "kl_p99": round(float(x.quantile(0.99)), 5), "kl_max": round(float(x.max()), 5)} for k, x in ((k, torch.cat(v)) for k, v in out.items()) if len(x)}


def boot(value, fed, body, rng, n=2000):
    """withheld mean, fed mean, and the difference with a 95% interval over bodies"""
    ids = np.unique(body)
    sums = np.array([[value[(body == b) & m].sum(), (m & (body == b)).sum()] for b in ids for m in (fed, ~fed)], float).reshape(len(ids), 2, 2)
    mean = lambda s: s[:, 0].sum(0) / np.maximum(s[:, 1].sum(0), 1)
    pick = rng.integers(0, len(ids), (n, len(ids)))
    diffs = np.array([mean(sums[i, 0]) - mean(sums[i, 1]) for i in pick])
    return {"withheld": round(float(mean(sums[:, 1])), 4), "fed": round(float(mean(sums[:, 0])), 4), "fed_less_withheld": round(float(mean(sums[:, 0]) - mean(sums[:, 1])), 4),
            "interval95": [round(float(v), 4) for v in np.percentile(diffs, [2.5, 97.5])], "segments": [int((~fed).sum()), int(fed.sum())]}


def read(run, tape, ckpt, dev, seed=0):
    rng = np.random.default_rng(seed)
    tp, D = Tape(tape), load(run, ("level", "pos", "action", "health", "cam_yaw"))
    net = load_net(ckpt, dev)[0]
    ticks, n = np.arange(tp.oldest, tp.t), tp.n
    N, ring = len(ticks), np.arange(tp.oldest, tp.t) % tp.c
    rows = np.arange(N)
    way, left, lit, pad, ev, cut = (np.asarray(getattr(tp, k)[ring]) for k in ("way", "left", "lit", "pad", "ev", "cut"))
    seam = seams({k: torch.as_tensor(np.asarray(getattr(tp, k)[ring]).T.astype(np.int64) if k == "lid" else np.asarray(getattr(tp, k)[ring]).T) for k in ("lid", "cut", "ok", "first")}).numpy().T
    gist, emb = np.zeros((N, n, 64), np.float32), np.zeros((N, n, net.d), np.float16)
    with torch.no_grad():
        for a in range(0, N, 160):
            x = torch.as_tensor(np.asarray(tp.tok[ring[a:a + 160]])).to(dev)
            gist[a:a + 160] = tok(x).mean((2, 3)).cpu().numpy()
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                emb[a:a + 160] = torch.cat([net.encode(x[:, j:j + 16]) for j in range(0, n, 16)], 1).float().cpu().numpy()
    still = np.r_[np.zeros((1, n), bool), (gist[1:] == gist[:-1]).all(-1)]
    tel = lambda k: D[k][np.clip(ticks - 1, 0, len(D[k]) - 1)]
    level, pos, act = tel("level"), tel("pos"), tel("action").astype(np.int64)
    placed = lit & (act != 0) & (np.abs(pos).sum(-1) > 0)
    place = np.where(~placed, 0, np.where((level == 16) & ((act & 0x1C0) == 0x0C0), 1, 2 + np.clip(zone(level, pos, act), 0, None)))
    t0, b0 = np.nonzero((left == REACH) & (rows[:, None] + REACH < N))
    whole = seam[t0 + REACH, b0] == seam[t0, b0]
    t0, b0 = t0[whole], b0[whole]
    fed, asked = way[t0, b0] < WAYS, way[t0, b0] % WAYS
    span = t0[:, None] + np.arange(1, REACH + 1)
    both = placed[t0, b0] & placed[t0 + REACH, b0] & (level[t0, b0] == level[t0 + REACH, b0])
    moved = np.linalg.norm(pos[t0 + REACH, b0] - pos[t0, b0], axis=1)
    path = np.linalg.norm(pos[span, b0[:, None]] - pos[span - 1, b0[:, None]], axis=-1).sum(1)
    out = {"run": str(run), "ticks": int(N), "bodies": int(n), "segments": int(len(t0)), "share_fed": round(float(fed.mean()), 4), "agreement_of_tape_and_learner": agreement(net, tp, dev, rng)}
    table = {"frozen_picture_share": still[span, b0[:, None]].mean(1), "start_presses": (pad[span - 1, b0[:, None], 8] > 0).sum(1).astype(float), "hurt": ev[span, b0[:, None], 2].sum(1).astype(float),
             "death": cut[span - 1, b0[:, None]].any(1).astype(float)}
    out["all_segments"] = {k: boot(v, fed, b0, rng) for k, v in table.items()}
    out["positioned_segments"] = {"units_moved_in_3_s": boot(moved[both], fed[both], b0[both], rng), "units_of_path": boot(path[both], fed[both], b0[both], rng),
                                  "moved_over_300_units": boot((moved[both] > 300).astype(float), fed[both], b0[both], rng)}
    out["units_moved_by_place"] = {name: boot(moved[both & (place[t0, b0] == q)], fed[both & (place[t0, b0] == q)], b0[both & (place[t0, b0] == q)], rng)
                                   for q, name in enumerate(PLACES) if (both & (place[t0, b0] == q)).sum() >= 200}
    out["frozen_picture_by_place"] = {name: boot(table["frozen_picture_share"][place[t0, b0] == q], fed[place[t0, b0] == q], b0[place[t0, b0] == q], rng)
                                      for q, name in enumerate(PLACES) if (place[t0, b0] == q).sum() >= 200}
    x0, y0, z0 = (pos[t0, b0, k] for k in range(3))
    gate = placed[t0, b0] & (level[t0, b0] == 9) & (y0 < 900) & (x0 > -3900) & (x0 < -600) & (z0 < -2600) & (z0 > -3600)
    ends = np.stack([pos[np.minimum(t0 + k * REACH, N - 1), b0, 2] for k in (1, 2, 3)], 1)
    there = np.stack([placed[np.minimum(t0 + k * REACH, N - 1), b0] & (level[np.minimum(t0 + k * REACH, N - 1), b0] == 9) & (seam[np.minimum(t0 + k * REACH, N - 1), b0] == seam[t0, b0]) for k in (1, 2, 3)], 1)
    out["begun_at_the_barred_gate"] = {"past_it_3_s_later": boot(((ends[:, 0] <= -3600) & there[:, 0])[gate].astype(float), fed[gate], b0[gate], rng),
                                       "past_it_within_10_s": boot(((ends <= -3600) & there).any(1)[gate].astype(float), fed[gate], b0[gate], rng)} if gate.sum() >= 40 else {"segments": int(gate.sum())}
    later = lambda k: place[np.minimum(t0 + k * REACH, N - 1), b0]
    here, soon, room = place[t0, b0], np.stack([later(k) for k in (1, 2, 3)], 1), np.stack([later(k) for k in range(1, 10)], 1)
    dry, wet, inside, course = (here >= 2) & (here <= 3), here == 1, (here == 4) | (here == 5), here >= 6
    moves = {"from dry grounds: in the moat within 10 s": (dry, (soon == 1).any(1)), "from the moat: on dry ground within 10 s": (wet, ((soon >= 2) & (soon <= 3)).any(1)),
             "from the grounds: in the castle within 30 s": (dry | wet, ((room == 4) | (room == 5)).any(1)), "from the castle: in the course within 30 s": (inside, (room >= 6).any(1)),
             "from the castle: back on the grounds within 30 s": (inside, ((room >= 1) & (room <= 3)).any(1)), "from no position: in play within 10 s": (here == 0, (soon > 0).any(1)),
             "from the course: out of it within 30 s": (course, ((room > 0) & (room < 6)).any(1))}
    out["where_the_body_is_afterwards"] = {name: boot(then[begun].astype(float), fed[begun], b0[begun], rng) for name, (begun, then) in moves.items() if begun.sum() >= 200}
    yaw = tel("cam_yaw")[t0, b0].astype(np.float64) * (np.pi / 32768)
    step = pos[t0 + REACH, b0] - pos[t0, b0]
    went = np.arctan2(step[:, 0], step[:, 2])
    push = np.array([np.arctan2(*stick_dir(k)[:2]) for k in range(WAYS)])[asked]
    tilted = np.array([stick_dir(k)[2] for k in range(WAYS)])[asked] > 0
    use = both & tilted & (moved > 100) & (place[t0, b0] > 1)
    off = lambda mirror, turn: np.abs(np.angle(np.exp(1j * (went - (yaw + mirror * push + turn)))))
    mirror, turn = min(((m, r) for m in (1, -1) for r in np.arange(4) * np.pi / 2), key=lambda c: off(*c)[use & fed & (b0 % 2 == 0)].mean())
    err, odd = off(mirror, turn), b0 % 2 == 1
    out["moved_the_way_it_was_asked"] = {"segments_that_moved_100_units_on_land_bodies_not_used_for_the_frame": [int((use & ~fed & odd).sum()), int((use & fed & odd).sum())],
                                         "within_22_deg": boot((err < np.pi / 8)[use & odd].astype(float), fed[use & odd], b0[use & odd], rng),
                                         "within_67_deg": boot((err < 3 * np.pi / 8)[use & odd].astype(float), fed[use & odd], b0[use & odd], rng), "chance": [0.125, 0.375],
                                         "share_of_asked_tilts_that_moved_100_units": boot((moved > 100)[both & tilted & (place[t0, b0] > 1)].astype(float), fed[both & tilted & (place[t0, b0] > 1)],
                                                                                           b0[both & tilted & (place[t0, b0] > 1)], rng)}
    on_cell = (pad[span - 1, b0[:, None], 0] == asked[:, None]).mean(1)
    out["all_segments"]["share_of_ticks_on_the_asked_stick_cell"] = boot(on_cell, fed, b0, rng)
    by = []
    for k in range(WAYS):
        m = fed & (asked == k)
        by.append({"intent": k, "segments": int(m.sum()), "units_moved_median": round(float(np.median(moved[m & both])), 0) if (m & both).sum() > 20 else None,
                   "frozen_picture": round(float(table["frozen_picture_share"][m].mean()), 3), "start_presses": round(float(table["start_presses"][m].mean()), 3),
                   "a_rate": round(float((pad[span - 1, b0[:, None], 1] > 0)[m].mean()), 3), "stick_still": round(float((pad[span - 1, b0[:, None], 0] == 12)[m].mean()), 3)})
    out["by_intent_fed"] = by
    E = torch.as_tensor(emb.astype(np.float32))
    fit = b0 % 2 == 0
    told = {}
    for lag in LAGS:
        x = torch.cat([E[t0 + lag, b0] - E[t0, b0], E[t0, b0]], -1)
        x = ((x - x[fit].mean(0)) / (x[fit].std(0) + 1e-6)).to(dev)
        y = torch.as_tensor(asked).long().to(dev)
        tr, va, te_f, te_b = (torch.as_tensor(np.flatnonzero(m)).to(dev) for m in (fit & fed & (b0 % 8 != 0), fit & fed & (b0 % 8 == 0), ~fit & fed, ~fit & ~fed))
        torch.manual_seed(seed)
        probe = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, WAYS)).to(dev)
        opt = torch.optim.AdamW(probe.parameters(), 3e-4, weight_decay=5e-2)
        best, keep = 1e9, None
        for step in range(1501):
            if step % 25 == 0:
                probe.eval()
                with torch.no_grad():
                    v = float(F.cross_entropy(probe(x[va]), y[va]))
                if v < best:
                    best, keep = v, {k: p.clone() for k, p in probe.state_dict().items()}
                probe.train()
            i = tr[torch.randint(0, len(tr), (1024,), device=dev)]
            loss = F.cross_entropy(probe(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        probe.load_state_dict(keep)
        probe.eval()
        with torch.no_grad():
            said = (F.log_softmax(probe(x), -1).gather(1, y[:, None]).squeeze(1) + float(np.log(WAYS))).cpu().numpy()
            told[f"{lag / 10:g} s"] = {"fed": round(float(np.log(WAYS) - F.cross_entropy(probe(x[te_f]), y[te_f])), 4), "withheld": round(float(np.log(WAYS) - F.cross_entropy(probe(x[te_b]), y[te_b])), 4),
                                     "fed_named_first": round(float((probe(x[te_f]).argmax(1) == y[te_f]).float().mean()), 4), "segments": [int(len(te_f)), int(len(te_b))]}
    out["nats_the_frame_tells_of_the_intent_on_bodies_never_fitted"] = told
    land = both & (place[t0, b0] > 1)
    where = {name: place[t0, b0] == q for q, name in enumerate(PLACES)} | {"frozen picture over half the segment": table["frozen_picture_share"] > 0.5, "on land, moved under 50 units": land & (moved < 50),
                                                                         "on land, moved over 300 units": land & (moved > 300), "at the barred gate, moved under 100 units": gate & (moved < 100),
                                                                         "at the barred gate, moved over 100 units": gate & (moved >= 100)}
    out["nats_at_3_2_s_by_where_the_intent_began"] = {name: boot(said[m & ~fit], fed[m & ~fit], b0[m & ~fit], rng) for name, m in where.items() if (m & ~fit & fed).sum() >= 50 and (m & ~fit & ~fed).sum() >= 50}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="what an intent does, read on an actor's tape beside the game's telemetry (evaluation only; nothing fitted here is kept): whether the learner rebuilds the pad odds the "
                                             "actor drew from; intents that were fed against intents that were chosen and withheld (--bare) in the same bodies, by units moved, frozen picture, START presses, "
                                             "hurts and deaths, with a 95% interval over bodies; each intent's habits; and how much the frame some ticks into an intent tells of which intent it was, on bodies "
                                             "the probe never saw, fed beside withheld")
    ap.add_argument("--run", required=True, help="the actor's run folder (telemetry)")
    ap.add_argument("--tape", required=True)
    ap.add_argument("--ckpt", required=True, help="the network that played the tape")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = read(a.run, a.tape, a.ckpt, torch.device(a.device))
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
