import copy

import numpy as np
import torch

from couch.learn import plasticity
from couch.memory.skills import windows
from couch.student.heads import twohot_decode
from couch.student.rssm import probs


def kl(ref, logits, sizes, unimix, pause):
    terms = []
    for j, (r, x) in enumerate(zip(ref.split(sizes, -1), logits, strict=True)):
        p, q = probs(r, unimix), probs(x, unimix)
        terms.append((p * (p.log() - q.log())).sum(-1).masked_fill(pause[:, j], 0))
    return torch.stack(terms, -1).sum(-1).mean().clamp_min(0)


@torch.no_grad()
def inputs(trainer, win, bi):
    st, device = trainer.student, trainer.device
    lab = trainer.providers["labels"](win, trainer.version, bi)
    d = {k: torch.as_tensor(v, device=device) for k, v in win.items()}
    lab = {k: torch.as_tensor(v, device=device) for k, v in lab.items()}
    with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
        o = trainer.burnin([(d, slice(None))], graph=False)
        u = torch.cat([o["hz"], o["s_prime"]], -1)[:, bi:]
        g = torch.as_tensor(trainer.replay.goal_inputs(win["goal_instance_id"][:, bi:]), device=device).float()
        gc = st.goal(g)
        p = trainer.plan(d, lab, gc, u, bi, st.n_loop)[0]
    return torch.cat([u, p, gc, d["flags"][:, bi:].float()], -1)


@torch.no_grad()
def sample_inputs(trainer, n, rng):
    lc, rows, masks, count = trainer.lc, [], [], 0
    bi = lc["burnin"]
    while count < n:
        win = trainer.replay.sample_windows(
            max(1, (n * 9 + 8 * lc["T"] - 1) // (8 * lc["T"])), lc["T"], bi, rng, **trainer.sw
        )
        valid = (win["t"][:, bi:] % 9 != 0) & (win["nocontrol"][:, bi:] == 0) & (win["lag"][:, bi:] == 0)
        x = inputs(trainer, win, bi)
        selected = rng.choice(np.flatnonzero(valid), min(int(valid.sum()), n - count), replace=False)
        selected = torch.as_tensor(selected, device=trainer.device)
        pause = torch.as_tensor(win["pause_mask"][:, bi:], device=trainer.device).bool()
        rows.append(x.flatten(0, 1)[selected])
        masks.append(pause.flatten(0, 1)[selected])
        count += len(rows[-1])
        if not len(rows[-1]):
            break
    return torch.cat(rows), torch.cat(masks)


@torch.no_grad()
def anchor_inputs(trainer):
    records = trainer.providers.get("anchors", lambda: [])()
    ticks = sorted({t for _, t, _ in records if t % 9 == 0 and t >= 64 and t // 16 * 16 + 16 < len(trainer.replay)})
    ticks = [t for t in ticks if not trainer.replay.m["pre_pca"][t // 16 * 16 - 64 : t // 16 * 16 + 16].any()]
    if not ticks:
        return None
    rng = np.random.default_rng(trainer.step)
    ticks = rng.choice(ticks, min(len(ticks), trainer.cfg["anchors"]["sample"]), replace=False)
    rows = []
    for off in range(0, len(ticks), 16):
        ts = ticks[off : off + 16]
        x = inputs(trainer, windows(trainer.replay, ts // 16 * 16 - 64, 80), 64)
        rows.append(x[torch.arange(len(ts), device=trainer.device), torch.as_tensor(ts % 16, device=trainer.device)])
    return (
        torch.cat(rows),
        torch.as_tensor(trainer.replay.m["pause_mask"][ticks], device=trainer.device).bool(),
        torch.as_tensor(trainer.replay.m["logits"][ticks], device=trainer.device).float(),
    )


@torch.no_grad()
def monitor(trainer):
    cfg, device = trainer.lc["plasticity"], trainer.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(trainer.step)
        x, _ = sample_inputs(trainer, cfg["dormant_sample_steps"], np.random.default_rng(trainer.step))
        if len(x) < cfg["dormant_sample_steps"]:
            trainer.metrics.update(plasticity_samples=len(x), plasticity_status="insufficient_samples")
            return None
        masks, measured = plasticity.observe(trainer.student, x, cfg["dormant_thresh"])
    rank = measured["plasticity_rank"]
    if not np.isfinite(rank):
        trainer.metrics.update(measured, plasticity_rank=None, plasticity_status="nonfinite_activations")
        return None
    if trainer.step >= cfg["baseline_updates"] and trainer.plasticity_baseline is None and np.isfinite(rank):
        trainer.plasticity_baseline = dict(step=trainer.step, rank=rank, dormant=measured["plasticity_dormant"])
    baseline = trainer.plasticity_baseline
    fraction = rank / baseline["rank"] if baseline and baseline["rank"] > 0 else None
    rank_trigger = fraction is not None and fraction < cfg["rank_trigger_frac"]
    triggered = max(measured["plasticity_layers"].values()) > cfg["dormant_trigger"] or rank_trigger
    trainer.metrics.update(measured, plasticity_rank_fraction=fraction, plasticity_triggered=bool(triggered))
    return (masks, rank_trigger) if triggered and cfg["interventions"] == "gated" else None


@torch.no_grad()
def start(trainer, masks, rank_trigger):
    approved, st, device = trainer.approved, trainer.student, trainer.device
    if trainer.recovery is not None:
        return False
    if approved.blocked or approved.sidecar is None or approved.sidecar["step"] != trainer.step:
        trainer.metrics["plasticity_status"] = "awaiting_approval"
        return False
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(trainer.step)
        held = anchor_inputs(trainer)
        if held is None:
            trainer.metrics["plasticity_status"] = "no_anchors"
            return False
        x, pause, ref = held
        old = [copy.deepcopy(m).requires_grad_(False) for m in (st.actor, st.v1, st.v2)]
        baseline = float(kl(ref, old[0](x), st.sizes, st.unimix, pause))
        if not np.isfinite(baseline):
            trainer.metrics["plasticity_status"] = "nonfinite_anchors"
            return False
        trainer.recovery = dict(old=old, held=held, baseline=baseline, step=0)
        reset_head = rank_trigger or any(bool(mask.all()) for mask in masks.values())
        if reset_head:
            init = trainer.cfg["student"]["action_init"]
            bias = []
            for size, neutral in zip(st.sizes, st.neutral, strict=True):
                b = torch.zeros(size, device=device) if neutral else torch.tensor(init["button_bias"], device=device)
                if neutral:
                    b[neutral] = init["stick_center_bias"]
                bias.append(b)
            changed = plasticity.reset_heads(
                st, trainer.opt, trainer.lc["plasticity"]["reset_last_layers"], torch.cat(bias)
            )
        else:
            changed = plasticity.recycle(st, trainer.opt, masks)
    trainer.metrics.update(
        plasticity_status="recovering",
        plasticity_recovery_step=0,
        plasticity_reset="head" if reset_head else "recycle",
        plasticity_reset_count=changed,
        plasticity_anchor_baseline=baseline,
        plasticity_anchor_n=len(x),
    )
    return True


def finish(trainer, finite=True):
    st, state, cfg = trainer.student, trainer.recovery, trainer.lc["plasticity"]
    x, pause, ref = state["held"]
    with torch.no_grad():
        tensors = [p for k in ("ACTOR", "CRITIC") for p in trainer.groups[k]]
        tensors += [
            v
            for k in ("ACTOR", "CRITIC")
            for values in trainer.opt[k].state.values()
            for v in values.values()
            if torch.is_tensor(v)
        ]
        finite &= all(bool(torch.isfinite(v).all()) for v in tensors)
        current = float(kl(ref, st.actor(x), st.sizes, st.unimix, pause)) if finite else float("nan")
    accepted = bool(np.isfinite(current) and current <= (1 + cfg["anchor_gate"]) * state["baseline"] + 1e-7)
    measured = {k: v for k, v in trainer.metrics.items() if k.startswith("plasticity_")}
    measured.update(
        plasticity_status="accepted" if accepted else "restored",
        plasticity_anchor_kl=current if np.isfinite(current) else None,
        plasticity_accepted=accepted,
    )
    trainer.recovery, trainer.batch = None, None
    if not accepted:
        trainer.load_state_dict(trainer.approved.state)
    trainer.metrics.update(measured)
    if accepted:
        trainer.approved.accept(trainer, current)


def update(trainer):
    from couch.learn.trainer import ema_

    state, st, cfg = trainer.recovery, trainer.student, trainer.lc["plasticity"]
    x, pause = sample_inputs(trainer, cfg["dormant_sample_steps"], trainer.rng)
    if not len(x):
        finish(trainer, False)
        return dict(plasticity_loss=0.0)
    old_actor, old_v1, old_v2 = state["old"]
    with torch.no_grad():
        ref = torch.cat(old_actor(x), -1)
        targets = torch.stack([twohot_decode(m(x)) for m in (old_v1, old_v2)])
    loss = kl(ref, st.actor(x), st.sizes, st.unimix, pause)
    loss = loss + (torch.stack([twohot_decode(m(x)) for m in (st.v1, st.v2)]) - targets).square().mean()
    finite = bool(torch.isfinite(loss))
    if finite:
        loss.backward()
        for k in ("ACTOR", "CRITIC"):
            norm = torch.nn.utils.clip_grad_norm_(trainer.groups[k], trainer.clip[k])
            finite &= bool(torch.isfinite(norm))
        if finite:
            for k in ("ACTOR", "CRITIC"):
                trainer.opt[k].step()
            for dst, src in ((trainer.v1_ema, st.v1), (trainer.v2_ema, st.v2)):
                ema_(dst, src, trainer.lc["opt"]["critic_ema"])
    for k in ("ACTOR", "CRITIC"):
        trainer.opt[k].zero_grad(set_to_none=True)
    state["step"] += 1
    trainer.metrics["plasticity_recovery_step"] = state["step"]
    if not finite or state["step"] >= cfg["recovery_updates"]:
        finish(trainer, finite)
    return dict(plasticity_loss=float(loss.detach()) if finite else None)
