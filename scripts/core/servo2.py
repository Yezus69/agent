"""CONTRACT — servo2: the P1-LEARN 3-arm live probe + pilot2 data
collection (distill-report decision packet, executed under Asav's
"solve and complete phase 1" mandate, 2026-08-07).

Harness lineage: servo1 v3 (docs/servo-report-2026-08-07.md) → servo2.
BARS NEVER MOVED. Changes from v3, each tied to a measured defect in
the servo/distill records:
  1. ACQUISITION for ALL arms = detector D-VIS at the pre-registered
     operating point (point_live.py; precision .952). v3 burned 85
     trial slots castle-blind; D-VIS 0.992 solves acquisition at ~0
     cost, which restores the STATISTICAL POWER the SL1 CI never had
     (v3: diff .137 at n=35/34 needs .175; at n≈90/arm needs .121).
  2. THREE ARMS, rotating per slot: TRUE_DET (detector steering,
     per-tick sensing), DECOY_DET (identical sensing, perpendicular
     steer — v3 decoy semantics), TRUE_VLM (v3's law verbatim: VLM
     no-think repoint every 40 ticks — the measured baseline).
  3. TRUE_DET steering law (the "P-controller" of spec amendment -d,
     on the detector's continuous column): per-tick vis-gated EMA
     (alpha 0.4) of col offset ∈ [−1,1]; at each chunk boundary,
     heading = N if |off| ≤ 0.18, NE/NW if ≤ 0.55, E/W beyond;
     walk/jump alternation as v2/v3. Vis lost ≥ 20 consecutive ticks
     → SCAN (camL), ≤ 3 bursts, else end "lost".
  4. PER-TICK LOGGING (the pilot2 DATA CONTRACT, pilot2.py): pooled
     feat f16[384], det vis/col f16, det cell i8, chunk i16, step-in-
     chunk i16, trial i32, arm i8 — every alive tick, all arms, plus
     the v1 buffers (control/level/mario/stars/death/paused). One
     encoder forward serves stall-guard, detector, and the log.

PRE-REGISTERED BARS (build-plan P1-SERVO, verbatim; wiring decision
variable is the TRUE_DET arm vs DECOY_DET):
  SL1  P(net approach >= 150u | TRUE) − P(| DECOY), one-sided 95%
       bootstrap CI > 0
  SL2  median net approach on TRUE >= 150 units
  SL3  >= 30% of TRUE pursuits achieve >= 400u net approach
TRUE_VLM is scored against the same decoy (cross-sensing disclosed;
its own-decoy differential was measured 3x in servo1). Report-only
diagnostics (never bars): DET-vs-VLM head-to-head distributions,
live VLM↔detector agreement on repoint ticks, strata by start
distance band and by trial min-y quartile (the moat question:
"terrain dominates 200-tick outcomes" — servo report), first→last
|col offset| convergence per arm.

Ring discipline: ring-2 mario positions recorded and scored OFFLINE
only (audit). Live decisions use pixels + detector + VLM only.
Castle anchor = median ring-2 position at phase-1 16→6 portal
transitions (v1's construct, unchanged).

Run:   .venv/Scripts/python.exe scripts/core/servo2.py --smoke
       (2,500 ticks, artifact-shape check; then)
       .venv/Scripts/python.exe scripts/core/servo2.py
Output runs/phase1c/servo2/{servo2.json, trials.jsonl, sv2-*.npz,
       keyframes per boot}. STOP file runs/phase1c/STOP honored
       every 200 ticks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from chunk_actions import CHUNKS, DURATIONS, UNSTICK  # noqa: E402
from harness import ArmBBabble, TelemetryTap, _kill_survivors, log, pick_4090, telemetry_row  # noqa: E402
from p1config import CONFIG as C  # noqa: E402
from sm64rl.env.env_pool import ControllerState  # noqa: E402
from sm64rl.env.eval_process_factory import EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory  # noqa: E402
from sm64rl.env.process_factory import BootLineageLedger  # noqa: E402

SMOKE = "--smoke" in sys.argv
TICKS = 2_500 if SMOKE else 60_000
OUT = REPO / "runs" / "phase1c" / ("servo2-smoke" if SMOKE else "servo2")
NEUTRAL = ControllerState(0, 0, 0)
TARGET = "the castle building"
CELLS = ("TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR")
POINT_PROMPT = (
    "Look at this game scene. The image is divided into a 3x3 grid: "
    "rows T (top), M (middle), B (bottom); columns L (left), C "
    "(center), R (right). Where is {thing} in this image? Consider "
    "only the 3D game world, never interface elements. If it is "
    "clearly visible, answer with exactly one cell code (e.g. TC). "
    "If it is not visible, answer exactly NONE.")
ARMS = ("TRUE_DET", "DECOY_DET", "TRUE_VLM")
ARM_ID = {a: i + 1 for i, a in enumerate(ARMS)}
# heading buckets for the DET proportional law (d: 0=E,1=NE,2=N,3=NW,4=W)
COL_CHUNK = {"L": 3, "C": 2, "R": 1}       # VLM arm, v3 law
COL_JUMP = {"L": 11, "C": 10, "R": 9}
DET_NEAR, DET_FAR = 0.18, 0.55
DECOY_STEER = {"L": (0, 8), "R": (4, 12)}  # v3: left->hard E, right->hard W
SCAN_CHUNK = 25                            # camL
SERVO_TICKS = 200
REPOINT_EVERY = 40                         # VLM arm only
EMA_ALPHA = 0.4
VIS_STALE_MAX = 20
WANDER_TICKS = 150
MAX_SCANS = 8


def det_heading(off: float) -> int:
    if abs(off) <= DET_NEAR:
        return 2                            # N
    if off < 0:                             # target left of center
        return 3 if off >= -DET_FAR else 4  # NW / W
    return 1 if off <= DET_FAR else 0       # NE / E


class Slot:
    def __init__(self, index, gen, seed):
        self.boot_id = f"s{index}g{gen}"
        self.gen = gen
        self.babbler = ArmBBabble(seed)
        self.rng = np.random.Generator(np.random.PCG64(seed + 5))
        self.buf = {k: [] for k in (
            "control", "level", "mario", "stars", "death", "paused",
            "feat", "det_vis", "det_col", "det_cell", "chunk", "stepi",
            "trial", "arm")}
        self.tick = 0
        self.state = "PROLOGUE"
        self.state_left = C.prologue_ticks
        self.chunk_left = 0
        self.cur_chunk = -1
        self.action = NEUTRAL
        self.trial = None
        self.trial_no = 0
        self.scans = 0
        self.skip_streak = 0
        self.jump_tog = 0
        self.ema = 0.0
        self.stale = 0
        self.vel = []
        self.prev_norm = None
        self.unstick_left = 0
        self.last_telem = None
        self.last_fix_tick = 0
        self.reprologues = 0
        self.n_done = 0
        (OUT / self.boot_id).mkdir(parents=True, exist_ok=True)

    def next_arm(self):
        # v4.2: rotate on COMPLETED trials (skips advanced the phase
        # in v4.0 and starved arms 11/7/7)
        return ARMS[self.n_done % 3]


def main() -> int:
    from PIL import Image
    from features import FrozenEncoder
    from point_live import LiveDetector

    OUT.mkdir(parents=True, exist_ok=True)
    anchor = castle_anchor()
    log("servo2", f"castle anchor {anchor.round(0).tolist()} "
        f"ticks={TICKS} smoke={SMOKE}")
    device = pick_4090()
    encoder = FrozenEncoder(device)
    det = LiveDetector(device)
    if det.vis_thr is None:
        log("servo2", "FATAL: no operating point — run point_live.py")
        return 2
    from judge import ensure_server
    from vlm import LlamaVLM
    ensure_server(OUT / "llama-server.log")
    vlm = LlamaVLM(thinking=False)
    tap = TelemetryTap()
    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=30.0)
    root = OUT / f"pool-{time.strftime('%H%M%S')}"
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    pool = EvalSavestateEnvironmentPool.for_ma_smoke(
        root / "instances", process_factory=factory,
        lineage_factory=ledger.mint, receive_timeout_seconds=10.0,
        sealed_telemetry_callback=tap)
    slots: dict[int, Slot] = {}
    trial_rows: list[dict] = []
    stop_path = REPO / "runs" / "phase1c" / "STOP"
    t0 = time.time()
    vlm_calls = [0, 0.0]

    def vlm_point(pixels, salt) -> str | None:
        t1 = time.time()
        reply = vlm.vqa(pixels, POINT_PROMPT.format(thing=TARGET),
                        max_new_tokens=8, salt=salt).upper()
        vlm_calls[0] += 1
        vlm_calls[1] += time.time() - t1
        if "NONE" in reply:
            return None
        for cell in CELLS:
            if cell in reply:
                return cell
        return None

    def set_chunk(s: Slot, ch: int):
        s.cur_chunk = ch
        s.chunk_left = DURATIONS[ch]
        s.action = ControllerState.from_factored_action(
            CHUNKS[ch].action().as_dict())

    def steer(s: Slot, arm: str, dr: dict, pixels):
        """Set the next chunk from the arm's law. dr = detector read."""
        s.jump_tog ^= 1
        if arm == "TRUE_DET":
            d = det_heading(s.ema)
            ch = (8 + d) if s.jump_tog else d
        elif arm == "DECOY_DET":
            # v4.2 (recorded; bars untouched): the v3-lineage
            # perpendicular decoy is CASTLE-COUPLED at per-tick
            # sensing — measured orbiting (tang/rad 3.2 near castle,
            # decoy median +406 with 0 deaths, run 1). Restore the
            # REGISTERED construct ("servo at a scrambled screen
            # position"): a frozen fake offset, castle-decoupled,
            # same law/cadence/machinery.
            d = det_heading(s.trial["x_fake"])
            ch = (8 + d) if s.jump_tog else d
        else:                               # TRUE_VLM, v3 law
            col = s.trial["cols"][-1]
            ch = COL_JUMP[col] if s.jump_tog else COL_CHUNK[col]
        set_chunk(s, ch)

    def start_trial(s: Slot, dr: dict, pixels):
        if dr["vis"] < det.vis_thr:
            if s.scans < MAX_SCANS:
                s.scans += 1
                set_chunk(s, SCAN_CHUNK)
                return
            s.skip_streak += 1
            s.state = "WANDER"
            s.state_left = 600 if s.skip_streak >= 2 else WANDER_TICKS
            s.scans = 0
            trial_rows.append({"boot": s.boot_id, "trial": s.trial_no,
                               "type": "SKIP_NOT_FOUND", "tick": s.tick})
            s.trial_no += 1
            return
        arm = s.next_arm()
        s.ema = dr["col_cont"]
        s.stale = 0
        cols, cells_tr = [], []
        if arm == "TRUE_VLM":
            cell = vlm_point(pixels,
                             f"sv2-{s.boot_id}-{s.trial_no}-a{s.scans}")
            if cell is None:                # VLM disagrees with det-vis
                if s.scans < MAX_SCANS:
                    s.scans += 1
                    set_chunk(s, SCAN_CHUNK)
                    return
                s.skip_streak += 1
                s.state = "WANDER"
                s.state_left = 600 if s.skip_streak >= 2 else WANDER_TICKS
                s.scans = 0
                trial_rows.append(
                    {"boot": s.boot_id, "trial": s.trial_no,
                     "type": "SKIP_VLM_NONE", "tick": s.tick,
                     "det_vis": round(dr["vis"], 3)})
                s.trial_no += 1
                return
            cols, cells_tr = [cell[1]], [cell]
        s.trial = {"boot": s.boot_id, "trial": s.trial_no, "type": arm,
                   "t_start": s.tick,
                   "pos_start": list(map(float, s.buf["mario"][-1])),
                   "cols": cols, "cells": cells_tr,
                   "offs": [round(float(s.ema), 3)],
                   "det_vis0": round(dr["vis"], 3)}
        if arm == "DECOY_DET":
            sgn = 1.0 if s.rng.random() < 0.5 else -1.0
            s.trial["x_fake"] = float(sgn * s.rng.uniform(0.4, 1.0))
        s.state, s.state_left = "SERVO", SERVO_TICKS
        s.scans = 0
        s.skip_streak = 0
        steer(s, arm, dr, pixels)

    def end_trial(s: Slot, reason: str):
        tr = s.trial
        tr["t_end"] = s.tick
        tr["pos_end"] = list(map(float, s.buf["mario"][-1]))
        tr["end_reason"] = reason
        trial_rows.append(tr)
        s.trial = None
        s.trial_no += 1
        s.n_done += 1
        s.state, s.state_left = "WANDER", WANDER_TICKS

    try:
        pool.start()
        actions = [NEUTRAL] * pool.size
        for step_i in range(TICKS):
            results = pool.step(actions)
            telem = tap.drain()
            alive = [r for r in results if r.loss_mask == 1.0]
            feats = det_reads = None
            if alive:
                pix = np.stack([r.pixels for r in alive])
                tokens = encoder._tokens(pix)
                feats = tokens.mean(dim=1).float().cpu().numpy()
                det_reads = det.read(tokens)
            fmap = {r.instance_id: i for i, r in enumerate(alive)}
            next_actions = []
            for r in results:
                s = slots.get(r.instance_id)
                if s is not None and (r.restarted
                                      or r.generation != s.gen):
                    if s.trial is not None:
                        end_trial(s, "restart")
                    _flush(s)
                    slots.pop(r.instance_id)
                    s = None
                if r.loss_mask != 1.0:
                    next_actions.append(NEUTRAL)
                    continue
                if s is None:
                    s = Slot(r.instance_id, r.generation,
                             seed=6262 + r.instance_id * 17
                             + r.generation)
                    slots[r.instance_id] = s
                row = telemetry_row(telem[r.instance_id]) \
                    if r.instance_id in telem else s.last_telem
                s.last_telem = row
                cs = r.controller_state
                dr = det_reads[fmap[r.instance_id]]
                f = feats[fmap[r.instance_id]]
                in_trial = s.trial is not None
                s.buf["control"].append(
                    [cs.stick_x, cs.stick_y, cs.buttons])
                s.buf["level"].append(row["level"] if row else -1)
                s.buf["mario"].append(
                    row["mario"] if row else [0.0, 0.0, 0.0])
                s.buf["stars"].append(row["stars"] if row else 0)
                s.buf["death"].append(1 if row and row["death"] else 0)
                s.buf["paused"].append(1 if row and row["paused"] else 0)
                s.buf["feat"].append(f.astype(np.float16))
                s.buf["det_vis"].append(np.float16(dr["vis"]))
                s.buf["det_col"].append(np.float16(dr["col_cont"]))
                s.buf["det_cell"].append(np.int8(dr["cell"]))
                s.buf["chunk"].append(np.int16(s.cur_chunk))
                # stepi 0 = first EXECUTED tick of the chunk (set_chunk
                # decrements once at decision time, hence the -1; the
                # pilot2 trainer masks labels at stepi == 0)
                s.buf["stepi"].append(np.int16(
                    DURATIONS[s.cur_chunk] - s.chunk_left - 1
                    if 0 <= s.cur_chunk < len(DURATIONS) else -1))
                s.buf["trial"].append(np.int32(
                    s.trial["trial"] if in_trial else -1))
                s.buf["arm"].append(np.int8(
                    ARM_ID[s.trial["type"]] if in_trial else 0))
                fn = f / (np.linalg.norm(f) + 1e-8)
                vel = 1.0 - float(fn @ s.prev_norm) \
                    if s.prev_norm is not None else 1.0
                s.prev_norm = fn
                s.vel.append(vel)
                if len(s.vel) > 64:
                    s.vel.pop(0)
                if s.tick % 20 == 0:
                    try:
                        Image.fromarray(r.pixels).save(
                            OUT / s.boot_id / f"t{s.tick:05d}.jpg",
                            quality=85)
                    except OSError:
                        pass
                s.tick += 1
                # ------- state machine -------
                if s.unstick_left > 0:
                    s.unstick_left -= 1
                    next_actions.append(
                        ControllerState.from_factored_action(
                            UNSTICK.action().as_dict()))
                    continue
                if s.state == "PROLOGUE":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        s.state, s.state_left = "WANDER", 100
                    next_actions.append(
                        ControllerState.from_factored_action(
                            s.babbler.draw().as_dict()))
                    continue
                # harness v4.1 (recorded; bars untouched): game-over
                # recovery. The first full run measured both slots
                # trapped on the ANIMATED title screen after moat-
                # death game-overs (decoy arms drown; 4 lives). No
                # castle fix for 3000 ticks outside a trial => rerun
                # the prologue babble (the measured menu escape).
                if dr["vis"] >= det.vis_thr:
                    s.last_fix_tick = s.tick
                if s.trial is None \
                        and s.tick - s.last_fix_tick > 3000:
                    s.reprologues += 1
                    s.last_fix_tick = s.tick
                    s.state, s.state_left = "PROLOGUE", 600
                    log("servo2", f"{s.boot_id} reprologue "
                        f"#{s.reprologues} at t={s.tick}")
                    next_actions.append(NEUTRAL)
                    continue
                if len(s.vel) >= C.stall_ticks and float(
                        np.mean(s.vel[-C.stall_ticks:])) < C.stall_eps:
                    s.vel.clear()
                    s.unstick_left = 2
                    next_actions.append(
                        ControllerState.from_factored_action(
                            UNSTICK.action().as_dict()))
                    continue
                if s.state == "WANDER":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        s.state = "ACQUIRE"
                    if s.chunk_left <= 0:
                        set_chunk(s, int(s.rng.integers(0, 24)))
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                if s.state == "ACQUIRE":
                    if s.chunk_left > 0:
                        s.chunk_left -= 1
                        next_actions.append(s.action)
                        continue
                    start_trial(s, dr, r.pixels)
                    if s.state == "SERVO":
                        s.chunk_left -= 1
                        next_actions.append(s.action)
                    elif s.chunk_left > 0:      # scanning
                        s.chunk_left -= 1
                        next_actions.append(s.action)
                    else:
                        next_actions.append(NEUTRAL)
                    continue
                if s.state == "SERVO":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        end_trial(s, "budget")
                        next_actions.append(NEUTRAL)
                        continue
                    arm = s.trial["type"]
                    # ---- sensing ----
                    if arm in ("TRUE_DET", "DECOY_DET"):
                        if dr["vis"] >= det.vis_thr:
                            s.ema = ((1 - EMA_ALPHA) * s.ema
                                     + EMA_ALPHA * dr["col_cont"])
                            s.stale = 0
                        else:
                            s.stale += 1
                        if s.stale >= VIS_STALE_MAX:
                            if s.scans < 3:
                                s.scans += 1
                                s.stale = 0
                                set_chunk(s, SCAN_CHUNK)
                            else:
                                end_trial(s, "lost")
                                next_actions.append(NEUTRAL)
                                continue
                    elif s.state_left % REPOINT_EVERY == 0:
                        cell = vlm_point(
                            r.pixels, f"sv2-{s.boot_id}-{s.trial_no}"
                            f"-r{s.state_left}")
                        if cell is None:
                            if s.scans < 3:
                                s.scans += 1
                                set_chunk(s, SCAN_CHUNK)
                            else:
                                end_trial(s, "lost")
                                next_actions.append(NEUTRAL)
                                continue
                        else:
                            s.trial["cols"].append(cell[1])
                            s.trial["cells"].append(cell)
                            s.trial["offs"].append(
                                round(float(dr["col_cont"]), 3))
                            s.scans = 0
                            steer(s, arm, dr, r.pixels)
                    if s.chunk_left <= 0:
                        if arm in ("TRUE_DET", "DECOY_DET"):
                            s.trial["offs"].append(
                                round(float(s.ema), 3))
                        steer(s, arm, dr, r.pixels)
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                next_actions.append(NEUTRAL)
            actions = next_actions
            if step_i % 200 == 0 and stop_path.exists():
                log("servo2", "STOP honored")
                break
            if step_i % 3000 == 0 and step_i:
                done = len([t for t in trial_rows if "pos_end" in t])
                by_arm = {a: len([t for t in trial_rows
                                  if t.get("type") == a
                                  and "pos_end" in t]) for a in ARMS}
                log("servo2", f"t={step_i} trials={done} {by_arm} "
                    f"vlm={vlm_calls[0]} "
                    f"({time.time() - t0:.0f}s wall)")
    finally:
        for s in slots.values():
            if s.trial is not None:
                end_trial(s, "shutdown")
            _flush(s)
        try:
            pool.close()
        except Exception as err:
            log("servo2", f"pool close error: {err}")
        _kill_survivors()

    # ---------------- scoring (ring-2 audit, offline) ----------------
    def net_app(tr):
        p0, p1 = np.array(tr["pos_start"]), np.array(tr["pos_end"])
        if not np.any(p0) or not np.any(p1):
            return None
        return float(np.linalg.norm(p0 - anchor)
                     - np.linalg.norm(p1 - anchor))

    scored = {a: [] for a in ARMS}
    for tr in trial_rows:
        if "pos_end" not in tr or tr["type"] not in ARMS:
            continue
        app = net_app(tr)
        if app is None:
            continue
        tr["net_approach"] = app
        scored[tr["type"]].append(app)
    arrs = {a: np.array(v) for a, v in scored.items()}
    dec = arrs["DECOY_DET"]
    rngb = np.random.default_rng(7)

    def sl1_ci(tru):
        if not len(tru) or not len(dec):
            return None
        diffs = []
        for _ in range(3000):
            a = (rngb.choice(tru, len(tru)) >= 150).mean()
            b = (rngb.choice(dec, len(dec)) >= 150).mean()
            diffs.append(a - b)
        return float(np.quantile(diffs, 0.05))

    report = {
        "module": "servo2", "date": time.strftime("%Y-%m-%d"),
        "smoke": SMOKE, "ticks_run": step_i + 1,
        "castle_anchor": anchor.round(1).tolist(),
        "n_skipped_not_found": len([t for t in trial_rows
                                    if t["type"] == "SKIP_NOT_FOUND"]),
        "n_skipped_vlm_none": len([t for t in trial_rows
                                   if t["type"] == "SKIP_VLM_NONE"]),
        "vlm_calls": vlm_calls[0],
        "vlm_avg_s": round(vlm_calls[1] / max(1, vlm_calls[0]), 2),
        "wall_s": round(time.time() - t0, 1),
        "arms": {},
    }
    for a in ARMS:
        v = arrs[a]
        report["arms"][a] = {
            "n": int(len(v)),
            "p_app150": float((v >= 150).mean()) if len(v) else None,
            "median": float(np.median(v)) if len(v) else None,
            "frac_400": float((v >= 400).mean()) if len(v) else None,
        }
    for a in ("TRUE_DET", "TRUE_VLM"):
        v = arrs[a]
        ci = sl1_ci(v)
        report["arms"][a]["SL1_ci_low_vs_decoy"] = ci
        report["arms"][a]["verdicts"] = {
            "SL1": bool(len(v) >= 10 and len(dec) >= 10
                        and ci is not None and ci > 0),
            "SL2": bool(len(v) and np.median(v) >= 150),
            "SL3": bool(len(v) and (v >= 400).mean() >= 0.30),
        }
    (OUT / "trials.jsonl").write_text(
        "\n".join(json.dumps(t) for t in trial_rows) + "\n",
        encoding="ascii")
    (OUT / "servo2.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0


def _flush(s: Slot) -> None:
    if s.tick < 200:
        return
    try:
        arrays = {k: np.array(v) for k, v in s.buf.items()}
        path = OUT / f"sv2-{s.boot_id}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
    except OSError as err:
        log("servo2", f"npz write skipped ({err})")


if __name__ == "__main__":
    raise SystemExit(main())


def castle_anchor() -> np.ndarray:
    """Median ring-2 position at phase-1 16->6 portal transitions (the
    door; scoring anchor, OFFLINE audit only). Moved here from
    servo1.py at the 2026-08-08 Phase-1 cleanup."""
    P1 = REPO / "runs" / "phase1"
    pts = []
    for f in sorted((P1 / "c1").glob("ep1-*.npz")):
        d = np.load(f)
        lv = d["level"]
        for t in np.flatnonzero((lv[:-1] == 16) & (lv[1:] == 6)):
            if np.any(d["mario"][t]):
                pts.append(d["mario"][t])
    return np.median(np.stack(pts), axis=0)
