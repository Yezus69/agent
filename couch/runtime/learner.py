import json
import shutil
import sys
import time
from pathlib import Path
from threading import local
from types import SimpleNamespace

import numpy as np
import torch

from couch.adapter.sm64 import SPEC
from couch.assessor.psi_kappa import Assessor
from couch.configs import load
from couch.learn import motor
from couch.learn.grounding import box_target, explicit_labels, explicit_sources, source_ids, sources
from couch.learn.her import resolve
from couch.learn.life_evidence import SourceEvidence
from couch.learn.life_evidence import flags as life_flags
from couch.learn.rewards import attempt_batch, bootstrap_inputs, hud_batch, labels
from couch.learn.streams import labeled
from couch.learn.trainer import Trainer
from couch.memory.ledger import Ledger
from couch.memory.replay import Replay, Table
from couch.memory.skills import anchor_steps, sample, segments, windows
from couch.memory.topomap import Snapshot
from couch.runtime import initial
from couch.runtime.checkpoint import Checkpoints, failure
from couch.runtime.publish import replace, write_blob
from couch.student.model import Student
from couch.teacher.guards import SOURCE


def ready(replay, cfg):
    lc, hz, n = cfg["learn"], cfg["runtime"]["tick_hz"], len(replay)
    W = lc["burnin"] + lc["T"] + lc["T_extra"]
    hi = int(n - lc["holdout_recent_min"] * 60 * hz - W)
    starts = np.arange(0, max(0, hi + 1), 16)
    cs = np.pad(np.cumsum(replay.m["pre_pca"][:n], dtype=np.int64), (1, 0))
    return bool(len(starts) and (cs[starts + W] == cs[starts]).any())


def run(
    trainer,
    publish_dir,
    first_update_s=0,
    rate_caps=(1, 3),
    publish_every_s=5,
    stop_file=None,
    t0=None,
    checkpoints=None,
):
    stop_file = Path(stop_file or Path(publish_dir) / "STOP")
    t0 = t0 or time.time() - len(trainer.replay) / trainer.cfg["runtime"]["tick_hz"]
    full_due = idm_due = pub_due = log_due = 0.0
    stats, ic = {}, trainer.cfg["perception"]["idm"]
    while not stop_file.exists():
        now, elapsed = time.time(), time.time() - t0
        minimum = int(trainer.cfg["runtime"].get("minimum_free_bytes", 0))
        if minimum > 0:
            root = Path(publish_dir).parent
            free = shutil.disk_usage(root).free
            if free < minimum:
                resource = dict(
                    time=now,
                    reason="minimum_free_bytes",
                    free_bytes=free,
                    minimum_free_bytes=minimum,
                    training_step=trainer.step,
                )
                (root / "resource_stop.json").write_text(json.dumps(resource))
                stop_file.touch()
                (root / "STOP").touch()
                print(json.dumps(dict(resource_stop=resource)), flush=True)
                break
        if elapsed >= 75 and elapsed < ic["cold_start_until_s"] and now >= idm_due:
            loss = trainer.idm_only_step()
            if loss is not None:
                stats["idm_only_loss"] = loss
            idm_due = now + 1 / ic["cold_start_rate_per_s"]
        if elapsed >= first_update_s and now >= full_due and ready(trainer.replay, trainer.cfg):
            started = time.time()
            stats.update(trainer.update())
            if trainer.lc.get("release_cuda_cache", False) and trainer.device.type == "cuda":
                torch.cuda.empty_cache()
            cap = (rate_caps[0] if elapsed < 600 else rate_caps[1]) * trainer.metrics.get("overfit_rate_factor", 1.0)
            stats["rate_cap"] = max(trainer.lc["rate_cap_per_s"]["min"], cap)
            full_due = started + 1 / stats["rate_cap"]
            if checkpoints is not None:
                rolled = checkpoints.update(trainer, time.time(), len(trainer.replay))
                if rolled is not None:
                    write_blob(*rolled, publish_dir)
        if now >= pub_due and (checkpoints is None or checkpoints.publish_allowed(now)):
            approved = trainer.publish_blob()
            if approved is not None:
                blob, sidecar = approved
                v = write_blob(blob, sidecar, publish_dir)
                print(f"update {trainer.step} publish v{v} approved_step={sidecar['step']}", flush=True)
            pub_due = now + publish_every_s
        if now >= log_due:
            out = dict(
                stats | trainer.counters | trainer.metrics | getattr(trainer, "cache_stats", lambda: {})(),
                updates=trainer.counters["full_updates"],
                idm_updates=trainer.counters["idm_only_updates"],
                training_step=trainer.step,
                idm_schedule_step=trainer.idm_steps,
                approved_step=None if trainer.approved.sidecar is None else trainer.approved.sidecar["step"],
                idm_armed=trainer.idm_armed,
                idm_holdout_counts=trainer.idm_count.tolist(),
                f_star=trainer.f_star,
                publish_blocked=trainer.approved.blocked,
                anchor_restores=trainer.approved.restores,
                rehearsal_batches=getattr(trainer, "rehearsal_counts", []),
            )
            tmp = Path(publish_dir).parent / "learner_stats.tmp"
            tmp.write_text(json.dumps(out))
            replace(tmp, tmp.with_suffix(".json"))
            print(json.dumps(out), flush=True)
            log_due = now + 5
        time.sleep(0.005)
    return trainer.step


def poll(path, load):
    cur = [None, 0]

    def latest():
        try:
            m = path.stat().st_mtime_ns
        except OSError:
            return None
        if m != cur[1]:
            cur[:] = load(path), m
        return cur[0]

    return latest


def tables(root):
    open_ = {}

    def rows(name):
        if name not in open_:
            if not (root / f"{name}_layout.json").exists():
                return None
            open_[name] = Table.open(root, name, "r")
        return open_[name].rows

    return rows


def providers(rd, cfg, replay, rng, clip_rows=None, evidence=None):
    hz, lc = cfg["runtime"]["tick_hz"], cfg["learn"]
    snap = poll(rd / "map" / "snapshot.npz", Snapshot.load)
    schema = poll(rd / "hud_schema.json", lambda p: json.loads(p.read_text()))
    original_rows = tables(rd / "replay")
    evidence = evidence or SourceEvidence(rd, cfg, replay=replay)

    def life_view():
        return batch.life if hasattr(batch, "life") else evidence.refresh()

    def begin():
        batch.life = evidence.refresh()

    def end():
        if hasattr(batch, "life"):
            del batch.life

    def rows(name):
        if name == "ledger":
            return life_view()["ledger"]
        return clip_rows if name == "clip_labels" and clip_rows is not None else original_rows(name)

    batch, captions, embedder = local(), {}, []
    visibility_labels = cfg["student"]["grounder"].get("explicit_visibility_labels", False)

    def direct():
        if not visibility_labels:
            return None
        if not hasattr(batch, "source_hashes"):
            batch.source_hashes = {}
        return explicit_sources(rows("ground_labels"), replay, batch.source_hashes)

    def embed(texts):
        missing = list(dict.fromkeys(t for t in texts if t not in captions))
        if missing:
            if not embedder:
                from couch.teacher.embed import Embedder

                embedder.append(Embedder())
            captions.update(zip(missing, embedder[0](missing), strict=True))
        return np.stack([captions[t] for t in texts])

    def desc(i):
        s = snap()
        return s.desc(i, 0).astype(np.float32) if s is not None and s.known(i) else None

    def ledger_view(view=None):
        view = life_view() if view is None else view
        if getattr(batch, "ledger_source", None) is not view:
            batch.ledger_source = view
            batch.ledger = Ledger(SimpleNamespace(rows=view["ledger"]), hz, desc)
            batch.ledger.sync()
        return batch.ledger

    def lab(win, version, burnin=None, train=True):
        owned = not hasattr(batch, "life")
        if owned:
            begin()
        try:
            return label_window(win, version, burnin, train)
        finally:
            if owned:
                end()

    def label_window(win, version, burnin, train):
        view, ledger = life_view(), ledger_view()
        tracker = cfg["perception"]["tracker"]
        if tracker.get("unwhitened_matching") and "matching_scale" not in tracker:
            basis = torch.load(rd / "pca.pt", map_location="cpu", weights_only=True)["W_p"]
            tracker["matching_scale"] = basis.float().norm(dim=0).clamp_min(1e-12).reciprocal().tolist()
        bi = lc["burnin"] if burnin is None else burnin
        batch.snapshot = snap()
        if not hasattr(batch, "ground_cache"):
            batch.ground_cache = {}
        boxes = sources(rows("contracts"), rows("macros"), replay.goals)
        if visibility_labels:
            boxes = boxes.copy()
            boxes["proposal_id"] = source_ids(boxes["sent_frame_t"])
        out = labels(
            win,
            batch.snapshot,
            cfg,
            bi,
            ledger,
            replay.goals,
            rows("attempts"),
            boxes,
            version,
            batch.ground_cache,
            life_unknown=view["unknown"],
        )
        if view["enabled"]:
            out["ledger_flags"] = life_flags(out["ledger_flags"], win["t"][:, bi:], view["deaths"], hz)
        if visibility_labels:
            explicit_labels(out, win, direct(), cfg, bi)
        if lc["bc"].get("motor_feedback"):
            out["motor_positive"] = motor.labels(win, motor_episodes(), bi)
            out["motor_holdout"] = motor.labels(win, motor_episodes(True), bi)
            if lc["bc"].get("motor_negative_weight", 0) > 0:
                out["motor_negative"] = motor.labels(win, motor_episodes(within=-1), bi)
                out["motor_holdout"] |= motor.labels(win, motor_episodes(True, -1), bi)
            if lc["bc"].get("motor_prior_weight", 0) > 0:
                out["motor_prior"] = motor.labels(win, motor_priors(), bi)
                out["motor_holdout"] |= motor.labels(win, motor_priors(True), bi)
        if train:
            out["contract_valid"] &= win["goal_instance_id"][:, bi:] % 5 != 0
            ar, tt = rows("attempts"), win["t"][:, bi:]
            if ar is not None:
                for r in ar[(ar["source"] == SOURCE.index("teacher")) & (ar["instance"] % 5 == 0)]:
                    out["intent_valid"] &= ~((tt >= r["t_start"] - 30) & (tt < r["t_start"]))
            out["ground_valid"] &= out["ground_id"] % 5 != 0
        return out

    def hud():
        e = (schema() or {}).get("elements", [])
        return hud_batch(
            rows("hud_crops"),
            rows("hud_labels"),
            e,
            lc["hud_stream"]["B"],
            rng,
            len(replay),
            60 * hz * lc["mixture_recent_min"],
        )

    def motor_episodes(holdout=False, within=1):
        return motor.episodes(replay, rows("clip_labels"), rows("ledger"), cfg, holdout, within)

    def motor_priors(holdout=False):
        return motor.priors(replay, rows("clip_labels"), rows("ledger"), cfg, holdout)

    def motor_mix(win, draw):
        episodes = motor_episodes()
        if lc["bc"].get("motor_negative_weight", 0) > 0:
            episodes += motor_episodes(within=-1)
        if lc["bc"].get("motor_prior_weight", 0) > 0:
            episodes += motor_priors()
        return motor.mix(win, replay, episodes, cfg, draw)

    def motor_holdout():
        return sorted({t for lo, hi, _ in motor_episodes(True) for t in range(lo, hi)})

    def motor_counts():
        train, held = motor_episodes(), motor_episodes(True)
        negative = motor_episodes(within=-1) if lc["bc"].get("motor_negative_weight", 0) > 0 else []
        negative_held = motor_episodes(True, -1) if lc["bc"].get("motor_negative_weight", 0) > 0 else []
        prior = motor_priors() if lc["bc"].get("motor_prior_weight", 0) > 0 else []
        prior_held = motor_priors(True) if lc["bc"].get("motor_prior_weight", 0) > 0 else []
        counts = dict(
            motor_train_episodes=len(train),
            motor_train_ticks=len({t for lo, hi, _ in train for t in range(lo, hi)}),
            motor_holdout_episodes=len(held),
            motor_negative_train_episodes=len(negative),
            motor_negative_train_ticks=len({t for lo, hi, _ in negative for t in range(lo, hi)}),
            motor_negative_holdout_episodes=len(negative_held),
            motor_negative_holdout_ticks=len({t for lo, hi, _ in negative_held for t in range(lo, hi)}),
            motor_prior_train_episodes=len(prior),
            motor_prior_train_ticks=len({t for lo, hi, _ in prior for t in range(lo, hi)}),
            motor_prior_holdout_episodes=len(prior_held),
            motor_prior_holdout_ticks=len({t for lo, hi, _ in prior_held for t in range(lo, hi)}),
        )
        view = life_view()
        if view["enabled"]:
            counts.update(
                life_events_admitted=len(view["deaths"]),
                life_events_uncorroborated=len(view["unknown"]),
                life_manager_excluded=len(view["meta"]["excluded_manager_instances"]),
            )
        return counts

    def attempts():
        view = life_view()
        return attempt_batch(view["attempts"], replay, ledger_view(view), snap(), cfg, rng, len(replay))

    def qh_calibration():
        view, snapshot = life_view(), snap()
        return (view["attempts"], ledger_view(view), snapshot) if snapshot is not None else None

    def skills():
        return segments(rows("ledger"), replay, cfg)

    def skill():
        d = sample(replay, skills(), cfg, rng)
        return (d, lab(d, None, lc["skill_batch"]["burnin"])) if d is not None else None

    def semantic_holdout():
        ar = rows("attempts")
        if ar is None:
            return None
        ar = ar[(ar["source"] == SOURCE.index("teacher")) & (ar["instance"] % 5 == 0)]
        W = lc["burnin"] + lc["T"] + lc["T_extra"]
        start = (ar["t_start"] - 30 - lc["burnin"]) // 16 * 16
        ok = (start >= 0) & (start + W <= len(replay))
        start, ar = start[ok], ar[ok]
        good = [i for i, t in enumerate(start) if not replay.m["pre_pca"][t : t + W].any()]
        if not good:
            return None
        ix = rng.choice(good, min(len(good), 64), replace=False)
        d = windows(replay, start[ix], W)
        out = lab(d, None, train=False)
        tt, held = d["t"][:, lc["burnin"] :], ar[ix]["t_start"]
        out["intent_valid"] &= (tt >= held[:, None] - 30) & (tt < held[:, None])
        out["contract_valid"] &= d["goal_instance_id"][:, lc["burnin"] :] % 5 == 0
        return d, out, len(np.unique(ar[ix]["instance"]))

    def ground_holdout():
        cr = sources(rows("contracts"), rows("macros"), replay.goals)
        gr = direct()
        if visibility_labels:
            cr = cr.copy()
            cr["proposal_id"] = source_ids(cr["sent_frame_t"])
            cr = cr[~np.isin(cr["sent_frame_t"], gr["sent_frame_t"])]
        cr = cr[(cr["proposal_id"] % 5 == 0) & (cr["tgt_valid"][:, 0] > 0) & (cr["sent_frame_t"] < len(replay))]
        cr = cr[~replay.m["pre_pca"][cr["sent_frame_t"]].astype(bool)]
        cr = cr[rng.choice(len(cr), min(len(cr), 512), replace=False)]
        width, height = cfg["adapter"]["framebuffer"]
        P = width // 16 * (height // 16)
        target = np.array([box_target(r["boxes"][0], height // 16, width // 16) for r in cr]).reshape(-1, P)
        cr, target = cr[target.any(-1)], target[target.any(-1)]
        out = dict(F=replay.m["F"][cr["sent_frame_t"]], e_g=cr["e_g"].copy(), type=cr["type"], target=target)
        if visibility_labels:
            out["visible"] = np.ones(len(cr), np.float32)
            gr = gr[source_ids(gr["sent_frame_t"]) % 5 == 0]
            gr = gr[rng.choice(len(gr), min(len(gr), 512), replace=False)]
            target = np.array(
                [box_target(r["box"], height // 16, width // 16) if r["visible"] else np.zeros(P) for r in gr]
            ).reshape(-1, P)
            extra = dict(
                F=replay.m["F"][gr["sent_frame_t"]],
                e_g=gr["e_g"],
                type=gr["type"],
                target=target,
                visible=gr["visible"].astype(np.float32),
            )
            out = {k: np.concatenate([v, extra[k]]) for k, v in out.items()}
        return out if len(out["F"]) else None

    return dict(
        begin=begin,
        end=end,
        labels=lab,
        motor_mix=motor_mix,
        motor_holdout=motor_holdout,
        motor_counts=motor_counts,
        her=lambda win, lab, version, draw: resolve(
            win, lab, replay, batch.snapshot, cfg, draw, rows("clip_labels"), embed, version
        ),
        bootstrap=lambda win, lab, rr: bootstrap_inputs(win, lab, rr, replay, batch.snapshot, cfg),
        hud=hud,
        attempts=attempts,
        qh_calibration=qh_calibration,
        skill=skill,
        anchors=lambda: anchor_steps(skills(), cfg),
        labeled=lambda: labeled(replay, rows, snap(), cfg, rng),
        labeled_holdout=lambda: labeled(replay, rows, snap(), cfg, rng, holdout=True),
        semantic_holdout=semantic_holdout,
        ground_holdout=ground_holdout,
    )


def main(run_dir, seed=1):
    rd, cfg = Path(run_dir), load("sm64", run_dir)
    experiment = rd / "experiment.json"
    if experiment.exists() and json.loads(experiment.read_text()).get("tracker_matching") == "unwhitened":
        cfg["perception"]["tracker"]["unwhitened_matching"] = True
    rc, lc = cfg["runtime"], cfg["learn"]
    dev = torch.device(rc["learner_device"])
    torch.cuda.set_device(dev)
    replay, stop = Replay.open(rd / "replay"), rd / "pub" / "STOP"
    while not (rd / "replay" / "ledger_layout.json").exists() and not stop.exists():
        time.sleep(0.1)
    if stop.exists():
        return
    w, h = cfg["adapter"]["framebuffer"]
    torch.manual_seed(seed)
    student = Student(
        w * h // 256, h // 16, w // 16, SPEC.factors, cfg["student"], cfg["perception"]["idm"]["hidden"]
    ).to(dev)
    trainer = Trainer(
        student, Assessor().to(dev), replay, cfg, dev, providers(rd, cfg, replay, np.random.default_rng(0))
    )
    checkpoints = Checkpoints(rd, cfg)
    error = None
    try:
        if checkpoints.restore(trainer) is not None or initial.learner(trainer, rd):
            approved = trainer.approved.publish()
            if approved is not None:
                write_blob(*approved, rd / "pub")
        from couch.runtime.rehearsal import install

        install(trainer, rd)
        run(
            trainer,
            rd / "pub",
            rate_caps=(lc["rate_cap_per_s"]["first10min"], lc["rate_cap_per_s"]["after"]),
            publish_every_s=rc["publish"]["interval_s"],
            checkpoints=checkpoints,
        )
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            try:
                final = checkpoints.finalize(trainer, time.time(), len(replay), error=error)
                print(json.dumps(dict(final_checkpoint=final)), flush=True)
            except BaseException as exc:
                print(json.dumps(dict(final_checkpoint_error=failure(exc))), file=sys.stderr, flush=True)
                if error is None:
                    error = exc
                    raise
        finally:
            try:
                checkpoints.close()
            except BaseException as exc:
                print(json.dumps(dict(checkpoint_close_error=failure(exc))), file=sys.stderr, flush=True)
                if error is None:
                    raise


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
