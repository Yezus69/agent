import numpy as np
import torch

from couch.learn import losses, rewards
from couch.student.heads import twohot_decode


def loss(trainer, at, hz_s, hz_e):
    st = trainer.student
    lt_s = st.ledger(at["ledger_in_start"], at["ledger_mask_start"])
    with torch.no_grad():
        lt_e = st.ledger(at["ledger_in_end"], at["ledger_mask_end"])
        q1, q2, _, _ = trainer.mgr_ema(
            hz_e, at["desc_node_end"].float(), lt_e, at["ledger_flags_end"].float(), st.goal(at["cands"].float())
        )
        q = torch.minimum(twohot_decode(q1), twohot_decode(q2)).masked_fill(~at["cand_mask"].bool(), -torch.inf)
        q = q.max(1).values.nan_to_num(neginf=0.0)
        tau = at["tau"].float()
        y = at["R_root"].float() + (-tau / trainer.cfg["manager"]["gamma_H_seconds"]).exp() * at["c"].float() * q
        trainer.pending["S_H"] = torch.nanquantile(y, 0.95) - torch.nanquantile(y, 0.05)
    m = st.mgr_forward(
        hz_s, at["desc_node_start"], lt_s, at["ledger_flags_start"], st.goal(at["goal"].float()).detach()[:, None]
    )
    return dict(
        qh=losses.qh_loss(m["Q_H1"][:, 0], m["Q_H2"][:, 0], y),
        succ=losses.succ_loss(m["P_succ"][:, 0], m["log_dur"][:, 0], at["outcome"].long(), tau),
    )


def calibration(q, event, held, roots, cfg):
    q, event, held = np.asarray(q), np.asarray(event, float), np.asarray(held, bool)
    out = dict(
        qh_calibrated=False,
        qh_root_events=roots,
        qh_holdout_attempts=int(held.sum()),
        qh_logloss=None,
        qh_base_logloss=None,
        qh_logloss_improvement=None,
    )
    if not held.any() or held.all() or not np.isfinite(q).all():
        return out
    train, base = ~held, event[~held].mean()
    edges = np.unique(np.quantile(q[train], np.arange(1, 10) / 10))
    bins = np.searchsorted(edges, q, side="right")
    count = np.bincount(bins[train], minlength=len(edges) + 1)
    total = np.bincount(bins[train], weights=event[train], minlength=len(edges) + 1)
    rates = np.divide(total, count, out=np.full(len(count), base), where=count > 0)
    prediction, baseline = (np.clip(p, 1e-7, 1 - 1e-7) for p in (rates[bins[held]], base))
    y = event[held]
    loss, null = (-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)) for p in (prediction, baseline))
    improvement = 1 - loss / null
    out.update(qh_logloss=float(loss), qh_base_logloss=float(null), qh_logloss_improvement=float(improvement))
    out["qh_calibrated"] = bool(roots >= cfg["min_root_events"] and improvement >= cfg["min_improvement"])
    return out


@torch.no_grad()
def measure(trainer):
    cfg = trainer.cfg["manager"]["lambda_prior"]
    data = trainer.providers.get("qh_calibration", lambda: None)()
    out = calibration([], [], [], 0, cfg["calibration"])
    if data is not None:
        rows, ledger, snap = data
        rt = np.array([e["t"] for e in ledger.events("root_event")], np.int64)
        horizon = 1800 * trainer.cfg["runtime"]["tick_hz"]
        bi, replay = trainer.lc["burnin"], trainer.replay
        rows = rows[(rows["t_end"] >= 0) & (rows["t_start"] + horizon < len(replay))]
        rows = rows[[rewards.clean(replay, int(t), bi) for t in rows["t_start"]]] if len(rows) else rows
        held = rows["instance"] % 5 == 0
        out.update(qh_root_events=len(rt), qh_holdout_attempts=int(held.sum()))
        if len(rt) >= cfg["calibration"]["min_root_events"] and held.any() and not held.all():
            scores, st, device = [], trainer.student, trainer.device
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                for offset in range(0, len(rows), trainer.lc["attempt_batch"]["B"]):
                    r = rows[offset : offset + trainer.lc["attempt_batch"]["B"]]
                    ws = [rewards.window(replay, int(t), bi) for t in r["t_start"]]
                    d = {k: torch.as_tensor(np.stack([w[k] for w in ws]), device=device) for k in ws[0]}
                    hz = trainer.burnin([(d, slice(None))], graph=False)["hz"][:, -1]
                    li, lm = ledger.tokens_batch(r["t_start"])
                    inputs = (snap.desc(r["node_start"], 0), li, lm, r["ledger_flags_start"], r["encoder_inputs"])
                    desc, li, lm, flags, goal = [torch.as_tensor(np.array(x), device=device).float() for x in inputs]
                    q1, q2, _, _ = st.mgr(hz, desc, st.ledger(li, lm), flags, st.goal(goal)[:, None])
                    scores.extend(torch.minimum(twohot_decode(q1), twohot_decode(q2))[:, 0].float().cpu().tolist())
            times = rows["t_start"][:, None]
            event = ((rt[None] >= times) & (rt[None] <= times + horizon)).any(1)
            out = calibration(scores, event, held, len(rt), cfg["calibration"])
    trainer.lambda_prior = cfg["after_calibration"] if out["qh_calibrated"] else cfg["start"]
    return out
