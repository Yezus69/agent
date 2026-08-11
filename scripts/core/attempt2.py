"""CONTRACT — attempt2.py: the live campaign harness (wave runner),
REFACTORED to the Chain executor (spec §18.2/§18.3; phase-3 build step
2a, milestone M2). Executes the castle-entry chain on the WIRED
Phase-1/2 stack; every boot is a true power-on lineage (sequential
2-instance pool cycles, fresh pool root per wave — the boot-lineage
ledger rule).

M2 LAYER (new; behavior-preserving by law — entrychain.py contract):
the per-tick state machine below is Phase-2 harness v1.2 VERBATIM.
Chain-flavor boots (ATTEMPT / CONSOLIDATE / E_decoy) additionally
carry an entrychain.ChainDriver: every stage transition passes
through a chains.ChainExecutor over the FIRST compiled Chain
(entrychain.compile_entry_chain from the admitted decision; a
divergent directive raises), and every option execution / chain
execution is journaled DURABLY (§18.1) to options-journal.jsonl /
chains-journal.jsonl. Registries mint under registries/ with
builder-waiver provenance. E_cov boots run the coverage machinery
with NO driver (they never ran the chain in Phase 2 either).

CHAIN (per boot, all live signals pixels-only — I1):
  MENU (director.MenuPolicy; prologue-babble fallback at menu_budget)
  -> S1 IN-WORLD (castle fix, 2 consecutive ticks >= operating point)
     = stage-0 menuescape success
  -> pursuit cycles: WANDER -> ACQUIRE (scan) -> SERVO (servo2
     det_heading law VERBATIM on the Director-picked class; walk/jump
     alternation carries the A-presses that open the door)
     = stage-1 servoapproach executions (one per cycle)
  -> S2 APPROACH (filtered-localizer arrival on pick_node, belief
     >= 0.8 x 2 strides — the g1use machinery; a MARK, not a stage)
  -> DOORPUSH (near-field commit) = stage-2 terminalcommit
  -> S3 ENTRY (Eye E2v2 black-cut, no DEATH in prior 60 ticks)
     = chain SUCCEEDED
  -> POST (interior logging; s3-drill boots seek the exit + repeat
     via driver relaunch — each drill rep is a fresh chain execution).
ACCOUNTS: ATTEMPT runs the chain once (gate boots); CONSOLIDATE runs
it with argmin-stage drill cycling; EXPAND alternates coverage
(wander + castle legs, driverless) and DECOY-CHAIN — identical
machinery incl. the driver, frozen scrambled servo offset (the
registered servo2 decoy construct) = the MOVEMENT-MATCHED NULL.
Phase-2 gate definitions (G1-ENTRY/G1-DIFF/G2/G3-CHAIN) are kept in
score() unchanged as the regression readout; M2 smoke runs make NO
gate claims (rows are pre_gate, n is small, no null arm).
Director calls (chain pick, ledger notes) run BETWEEN pool cycles
only — the live loop holds no VLM handle (I10); when no VLM is up,
the standing ADMITTED decision (runs/phase2/current-decision.json)
is reused — I8 holds, no new unadmitted pick is ever acted on.
Ring-2 arrays are logged for offline audit, never read by live logic.

Run:  .venv/Scripts/python.exe scripts/core/attempt2.py --smoke
      .venv/Scripts/python.exe scripts/core/attempt2.py
      .venv/Scripts/python.exe scripts/core/attempt2.py --score [--smoke]
Out:  runs/phase3/m2/{smoke|campaign}/ {boots.jsonl, waves.jsonl,
      events.jsonl, b-*.npz, chain.json, options-journal.jsonl,
      chains-journal.jsonl, registries/, pools/}; m2[-smoke].json on
      --score. STOP file runs/phase1c/STOP honored every 200 steps.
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
from atlas2 import WIN, STRIDE, Filter, load_atlas2  # noqa: E402
from servo2 import det_heading, castle_anchor  # noqa: E402
from scheduler import (ACCOUNTS, Plan, assign_accounts,  # noqa: E402
                       boot_budget, chain_product, expand_flavor,
                       gate_window_rows, stages_live)
from goals import append_jsonl, read_jsonl  # noqa: E402
import director  # noqa: E402
from director import MenuPolicy, link_outcome, pick_target, shortlist  # noqa: E402
from entrychain import (COMMIT_TICKS, ChainDriver, build_options,  # noqa: E402
                        build_registries, compile_entry_chain)
from options import DurableJournal  # noqa: E402
from eye import EyeLive, StarRead  # noqa: E402
from sm64rl.env.env_pool import ControllerState  # noqa: E402
from sm64rl.env.actions import FactoredAction  # noqa: E402
from sm64rl.env.eval_process_factory import EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory  # noqa: E402
from sm64rl.env.process_factory import BootLineageLedger  # noqa: E402

SMOKE = "--smoke" in sys.argv
# M2 smoke plan (2a): few boots, ALL chain-arm, Phase-2 v1.2 budgets
# (block-A evidence put time-to-entry past 5000; 1500-tick plumbing
# smokes cannot enter). block_a_waves > waves: no block boundary.
M2_SMOKE_PLAN = Plan(waves=3, boots_per_wave=2, block_a_waves=4,
                     gate_window=6, budget_attempt=9000,
                     budget_consolidate=9000, budget_s1_drill=2500,
                     budget_expand_cov=3000, budget_expand_decoy=9000,
                     menu_budget=900, smoke=True)
PLAN = M2_SMOKE_PLAN if SMOKE else Plan()
P2 = REPO / "runs" / "phase2"
P3M2 = REPO / "runs" / "phase3" / "m2"
OUT = P3M2 / ("smoke" if SMOKE else "campaign")
BOOT_PREFIX = "m2s-" if SMOKE else "m2-"
NEUTRAL = ControllerState(0, 0, 0)
SCAN_CHUNK = 25
EMA_ALPHA = 0.4
VIS_STALE_MAX = 20
MAX_SCANS = 16
STATE_ID = {"MENU": 0, "PROLOGUE": 1, "WANDER": 2, "ACQUIRE": 3,
            "SERVO": 4, "POST": 5, "AWAY": 6, "EXITSEEK": 7,
            "DONE": 8, "DOORPUSH": 9}
# harness v1.1 (recorded 2026-08-08; campaign-v1 waves 0-2 measured
# two defects, ring-2 audit b-w01s0g0: (a) NEAR-FIELD BLINDNESS —
# servo carried Mario 8198u -> 415u of the door, then D-VIS went
# negative (wall fills the frame), acquire scans failed and the boot
# wandered to 10,375u; (b) the 600-tick skip-wander is a servo2
# trial-diversity economy, wrong for a chain that must STAY near.
# v1.1: DOORPUSH — when servo loses vis with the steering offset
# CENTERED (|off| <= 0.3) after >= 100 vis-ticks of pursuit, commit
# 120 ticks of camera-forward walk/jump-A (the last referent is the
# door itself; same code path both arms — the decoy's frozen offset
# is never centered, which IS the construct under test); chain skip-
# wander 600 -> 120 (E_cov keeps 600, it is the coverage arm);
# MAX_SCANS 8 -> 16 (~180 deg of camL); DOORPUSH is entry-eligible.
DOOR_OFF = 0.3
DOOR_VIS_TICKS = 100
DOOR_TICKS = COMMIT_TICKS       # single source: entrychain (v1.1 120)


class Boot:
    def __init__(self, wave, slot, gen, account, flavor, drill,
                 budget, decision, driver_factory=None):
        self.boot_id = f"{BOOT_PREFIX}w{wave:02d}s{slot}g{gen}"
        self.wave, self.slot, self.gen = wave, slot, gen
        self.account, self.flavor, self.drill = account, flavor, drill
        self.budget = budget
        self.decision = decision      # admitted chain-pick row | None
        seed = 9292 + wave * 31 + slot * 17
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.babbler = ArmBBabble(seed + 3)
        self.menu = MenuPolicy()
        self.eye = None               # set after construction (device)
        self.star = StarRead()
        self.buf = {k: [] for k in (
            "control", "level", "mario", "stars", "death", "paused",
            "feat", "featg", "det_vis", "det_col", "chunk", "stepi",
            "state", "claim", "stage")}
        self.events: list[dict] = []
        self.tick = 0
        self.state = "MENU"
        self.state_left = PLAN.menu_budget
        self.chunk_left = 0
        self.cur_chunk = -1
        self.action = NEUTRAL
        self.jump_tog = 0
        self.ema = 0.0
        self.stale = 0
        self.scans = 0
        self.skip_streak = 0
        self.fix_run = 0
        self.pursuits = 0
        self.vis_ticks = 0
        self.doorpushes = 0
        self.drill_reps = 0
        self.marks = {"s1_tick": None, "s2_tick": None,
                      "s3_tick": None}
        self.arr_streak = 0
        self.x_fake = 0.0
        self.emb_ring = []
        self.filt = None
        self.node = None
        self.vel = []
        self.prev_norm = None
        self.unstick_left = 0
        self.last_telem = None
        self.last_fix_tick = 0
        self.last_death_tick = -9999
        self.last_trans_tick = -9999
        self.menu_verify_at = None
        self.menu_ref = None
        self.menu_row_written = False
        self.reprologues = 0
        self.done = False
        self.end_reason = None
        # M2: the chain driver (None for E_cov — coverage arm never
        # ran the chain in Phase 2 either). begin() opens executor #1;
        # its MENU directive matches the constructor state above.
        self.driver = driver_factory(self.boot_id, slot) \
            if driver_factory else None
        if self.driver is not None:
            mode = self.driver.begin(0)
            self.state, self.state_left = mode[0], mode[1]
        (OUT / self.boot_id).mkdir(parents=True, exist_ok=True)

    def new_fake(self):
        sgn = 1.0 if self.rng.random() < 0.5 else -1.0
        self.x_fake = float(sgn * self.rng.uniform(0.4, 1.0))


def _counts(rows):
    c = {a: 0 for a in ACCOUNTS}
    n_exp = 0
    for r in rows:
        c[r["account"]] = c.get(r["account"], 0) + 1
        if r["account"] == "EXPAND":
            n_exp += 1
    return c, n_exp


def _ledger_text():
    p = P2 / "ledger.txt"
    return p.read_text(encoding="ascii") if p.exists() else ""


def _ledger_append(text):
    with open(P2 / "ledger.txt", "a", encoding="ascii") as f:
        f.write(text + "\n")


def _get_decision(campaign_tag):
    """Chain pick, made/refreshed BETWEEN pool cycles (I10). With no
    VLM server up, the standing ADMITTED decision is reused (I8: it
    was admitted; no new unadmitted pick is ever acted on)."""
    cur = P2 / "current-decision.json"
    d = None
    try:
        from judge import Judge
        judge = Judge(P2)
        cands = shortlist()
        d = pick_target(judge, cands, ledger=_ledger_text(),
                        campaign=campaign_tag)
    except Exception as err:
        log("attempt2", f"pick unavailable ({err}); falling back to "
            f"the standing admitted decision")
    if d is None and cur.exists():
        d = json.loads(cur.read_text())
        log("attempt2", "reusing prior admitted decision "
            f"{d.get('decision_id')} pick={d.get('pick_node')}")
    if d is None:
        raise RuntimeError("no admitted chain decision (I8)")
    cur.write_text(json.dumps(d, indent=1), encoding="ascii")
    return d


def run_wave(wave, boots, encoder, det, codec_model, mu_t, atlas,
             adj, node_idx, device, stop_path):
    import torch
    from PIL import Image

    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=30.0)
    root = OUT / "pools" / f"w{wave:03d}"
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    tap = TelemetryTap()
    pool = EvalSavestateEnvironmentPool.for_ma_smoke(
        root / "instances", process_factory=factory,
        lineage_factory=ledger.mint, receive_timeout_seconds=10.0,
        sealed_telemetry_callback=tap)
    slots: dict[int, Boot] = {}
    stopped = False
    wave_cap = max(b.budget for b in boots) + 400

    def set_chunk(s, ch):
        s.cur_chunk = ch
        s.chunk_left = DURATIONS[ch]
        s.action = ControllerState.from_factored_action(
            CHUNKS[ch].action().as_dict())

    def steer(s):
        s.jump_tog ^= 1
        off = s.x_fake if s.flavor == "E_decoy" else s.ema
        d = det_heading(float(np.clip(off, -1, 1)))
        set_chunk(s, (8 + d) if s.jump_tog else d)

    def end_pursuit(s, into="WANDER", dwell=30):
        s.state, s.state_left = into, dwell
        s.scans = 0

    try:
        pool.start()
        actions = [NEUTRAL] * pool.size
        for step_i in range(wave_cap):
            results = pool.step(actions)
            telem = tap.drain()
            alive = [r for r in results if r.loss_mask == 1.0]
            feats = featgs = mreads = embs = None
            if alive:
                pix = np.stack([r.pixels for r in alive])
                tokens = encoder._tokens(pix)
                pooled_t = tokens.mean(dim=1).float()
                feats = pooled_t.cpu().numpy()
                grid = tokens.reshape(len(alive), 12, 12, 384).float()
                featg_t = grid.reshape(
                    len(alive), 3, 4, 3, 4, 384).mean(dim=(2, 4))
                featgs = featg_t.cpu().numpy()
                mreads = det.read_multi(tokens)
                x_in = torch.cat(
                    [pooled_t, featg_t.reshape(len(alive), -1)], dim=1)
                with torch.no_grad():
                    embs = codec_model(x_in).cpu().numpy()
            fmap = {r.instance_id: i for i, r in enumerate(alive)}
            next_actions = []
            for r in results:
                s = slots.get(r.instance_id)
                if s is not None and (r.restarted
                                      or r.generation != s.gen):
                    s.done = True
                    s.end_reason = "restart"
                    if s.driver is not None:
                        s.driver.close(s.tick, "restart")
                    slots.pop(r.instance_id)
                    s = None
                if r.loss_mask != 1.0:
                    next_actions.append(NEUTRAL)
                    continue
                if s is None:
                    if r.instance_id >= len(boots):
                        next_actions.append(NEUTRAL)
                        continue
                    s = boots[r.instance_id]
                    s.gen = r.generation
                    s.filt = Filter(atlas, adj, stay=0.6,
                                    conf_post=0.8)
                    s.eye = EyeLive(device)
                    slots[r.instance_id] = s
                if s.done:
                    next_actions.append(NEUTRAL)
                    continue
                row = telemetry_row(telem[r.instance_id]) \
                    if r.instance_id in telem else s.last_telem
                s.last_telem = row
                cs = r.controller_state
                i = fmap[r.instance_id]
                feat = feats[i]
                vis0 = float(mreads["vis"][i][0])
                cls = (s.decision or {}).get("servo_class", 0) or 0
                vis_c = float(mreads["vis"][i][cls])
                col_c = float(mreads["col"][i][cls])
                # ---- complete logging ----
                s.buf["control"].append(
                    [cs.stick_x, cs.stick_y, cs.buttons])
                s.buf["level"].append(row["level"] if row else -1)
                s.buf["mario"].append(
                    row["mario"] if row else [0.0, 0.0, 0.0])
                s.buf["stars"].append(row["stars"] if row else 0)
                s.buf["death"].append(1 if row and row["death"] else 0)
                s.buf["paused"].append(
                    1 if row and row["paused"] else 0)
                s.buf["feat"].append(feat.astype(np.float16))
                s.buf["featg"].append(featgs[i].astype(np.float16))
                s.buf["det_vis"].append(
                    mreads["vis"][i].astype(np.float16))
                s.buf["det_col"].append(
                    mreads["col"][i].astype(np.float16))
                s.buf["chunk"].append(np.int16(s.cur_chunk))
                s.buf["stepi"].append(np.int16(
                    DURATIONS[s.cur_chunk] - s.chunk_left - 1
                    if 0 <= s.cur_chunk < len(DURATIONS) else -1))
                s.buf["state"].append(np.int8(STATE_ID[s.state]))
                s.buf["stage"].append(np.int8(
                    -1 if s.driver is None or s.driver.stage is None
                    else s.driver.stage))
                # ---- Eye ----
                for ev in s.eye.update(s.tick, feat):
                    ev["boot_id"] = s.boot_id
                    s.events.append(ev)
                    if ev["type"] == "DEATH":
                        s.last_death_tick = s.tick
                        if s.state in ("ACQUIRE", "SERVO",
                                       "DOORPUSH"):
                            if s.driver is not None:
                                s.driver.death(s.tick)
                            end_pursuit(s, "WANDER", 150)
                    elif ev["type"] == "TRANSITION":
                        s.last_trans_tick = s.tick
                        s.star.reset()
                        died_recently = s.tick - s.last_death_tick <= 60
                        if s.marks["s1_tick"] is not None \
                                and not died_recently \
                                and s.tick - s.marks["s1_tick"] >= 60 \
                                and s.state in ("WANDER", "ACQUIRE",
                                                "SERVO", "DOORPUSH"):
                            if s.marks["s3_tick"] is None:
                                s.marks["s3_tick"] = s.tick
                            if s.driver is not None:
                                if s.driver.stage in (1, 2):
                                    s.driver.entered(s.tick)
                                else:
                                    # entry while the chain is in a
                                    # recovery/paused state: censor
                                    # the execution, marks unaffected
                                    s.driver.drill_pause(
                                        s.tick, "entry-outside-stage")
                            if s.account == "CONSOLIDATE" \
                                    and s.drill == "s3":
                                s.drill_reps += 1
                                s.state, s.state_left = "EXITSEEK", 900
                            elif s.flavor == "E_cov":
                                pass
                            else:
                                s.state, s.state_left = "POST", 10 ** 9
                        elif s.state == "EXITSEEK":
                            s.state, s.state_left = "WANDER", 100
                            if s.driver is not None:
                                s.driver.relaunch(
                                    s.tick, in_world=s.tick
                                    - s.last_fix_tick <= 3000)
                # star read at keyframe cadence, in-world, fade-clear
                if s.tick % 20 == 0:
                    if s.state in ("WANDER", "ACQUIRE", "SERVO",
                                   "POST", "AWAY", "EXITSEEK",
                                   "DOORPUSH") \
                            and s.tick - s.last_trans_tick > 60 \
                            and s.tick - s.last_death_tick > 240:
                        ev = s.star.update(s.tick, r.pixels)
                        if ev is not None:
                            ev["boot_id"] = s.boot_id
                            s.events.append(ev)
                    try:
                        Image.fromarray(r.pixels).save(
                            OUT / s.boot_id / f"t{s.tick:05d}.jpg",
                            quality=85)
                    except OSError:
                        pass
                # ---- castle fix + S1 ----
                if vis0 >= det.vis_thr:
                    s.fix_run += 1
                    s.last_fix_tick = s.tick
                    if s.fix_run >= 2 and s.marks["s1_tick"] is None:
                        s.marks["s1_tick"] = s.tick
                        if s.driver is not None:
                            s.driver.stage0_success(s.tick)
                        if s.state in ("MENU", "PROLOGUE"):
                            s.state, s.state_left = "WANDER", 30
                else:
                    s.fix_run = 0
                # ---- localizer + S2 ----
                s.emb_ring.append(embs[i])
                if len(s.emb_ring) > WIN:
                    s.emb_ring.pop(0)
                claim_val = -1
                if len(s.emb_ring) == WIN and s.tick % STRIDE == 0:
                    w = np.mean(s.emb_ring, axis=0)
                    nw = np.linalg.norm(w)
                    if nw > 1e-8:
                        node, _cf = s.filt.step(w / nw)
                        if node is not None:
                            s.node = node
                            claim_val = node_idx.get(node, -1)
                        pick = (s.decision or {}).get("pick_node")
                        if pick and s.filt.b.get(pick, 0.0) >= 0.8:
                            s.arr_streak += 1
                        else:
                            s.arr_streak = 0
                        if s.arr_streak >= 2 \
                                and s.state in ("WANDER", "ACQUIRE",
                                                "SERVO"):
                            if s.marks["s2_tick"] is None:
                                s.marks["s2_tick"] = s.tick
                            if s.account == "CONSOLIDATE" \
                                    and s.drill == "s2":
                                s.drill_reps += 1
                                s.arr_streak = 0
                                if s.driver is not None:
                                    s.driver.drill_pause(
                                        s.tick, "drill-away")
                                s.state, s.state_left = "AWAY", 300
                s.buf["claim"].append(np.int16(claim_val))
                # ---- stall guard bookkeeping ----
                fn = feat / (np.linalg.norm(feat) + 1e-8)
                vel = 1.0 - float(fn @ s.prev_norm) \
                    if s.prev_norm is not None else 1.0
                s.prev_norm = fn
                s.vel.append(vel)
                if len(s.vel) > 64:
                    s.vel.pop(0)
                # menu press verification (feature gap after press)
                if s.menu_verify_at is not None:
                    if s.tick - s.menu_verify_at <= 4:
                        if s.menu_ref is not None and \
                                1.0 - float(fn @ s.menu_ref) > 0.15:
                            s.menu.verified += 1
                            s.menu_verify_at = None
                    else:
                        s.menu_verify_at = None
                s.tick += 1
                # ---- boot budget ----
                if s.tick >= s.budget:
                    s.done = True
                    s.end_reason = s.end_reason or "budget"
                    if s.driver is not None:
                        s.driver.close(s.tick, "boot-end")
                    if not s.menu_row_written:
                        _menu_row(s)
                    next_actions.append(NEUTRAL)
                    continue
                # ---- state machine ----
                if s.unstick_left > 0:
                    s.unstick_left -= 1
                    next_actions.append(
                        ControllerState.from_factored_action(
                            UNSTICK.action().as_dict()))
                    continue
                if s.state == "MENU":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        _menu_row(s, fallback=True)
                        s.state, s.state_left = "PROLOGUE", 600
                        next_actions.append(NEUTRAL)
                        continue
                    stick, a, start = s.menu.action()
                    if s.menu.press_boundary():
                        s.menu.presses += 1
                        s.menu_verify_at = s.tick
                        s.menu_ref = fn
                    next_actions.append(
                        ControllerState.from_factored_action(
                            FactoredAction(
                                stick_index=stick, a=a, b=False,
                                z=False, start=start,
                                c_index=0).as_dict()))
                    continue
                if s.state == "PROLOGUE":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        s.state, s.state_left = "WANDER", 100
                        # recovery relaunch: the chain re-enters the
                        # world here (first boots use the fix instead)
                        if s.driver is not None \
                                and s.marks["s1_tick"] is not None:
                            s.driver.stage0_success(s.tick)
                    next_actions.append(
                        ControllerState.from_factored_action(
                            s.babbler.draw().as_dict()))
                    continue
                # game-over guard (measured escape; POST exempt)
                if s.state not in ("POST", "EXITSEEK") \
                        and s.tick - s.last_fix_tick > 3000:
                    if s.driver is not None:
                        s.driver.world_lost(s.tick)
                    s.reprologues += 1
                    s.last_fix_tick = s.tick
                    s.menu = MenuPolicy()
                    s.menu_row_written = False
                    s.state, s.state_left = "MENU", PLAN.menu_budget
                    log("attempt2", f"{s.boot_id} re-menu "
                        f"#{s.reprologues} t={s.tick}")
                    next_actions.append(NEUTRAL)
                    continue
                if s.state != "MENU" and len(s.vel) >= C.stall_ticks \
                        and float(np.mean(s.vel[-C.stall_ticks:])) \
                        < C.stall_eps:
                    s.vel.clear()
                    s.unstick_left = 2
                    next_actions.append(
                        ControllerState.from_factored_action(
                            UNSTICK.action().as_dict()))
                    continue
                if s.state in ("WANDER", "AWAY", "POST", "EXITSEEK"):
                    s.state_left -= 1
                    if s.state_left <= 0:
                        if s.state == "EXITSEEK":
                            s.state, s.state_left = "EXITSEEK", 900
                        elif s.state == "POST":
                            s.state_left = 10 ** 9
                        elif s.flavor == "E_cov":
                            # coverage: wander <-> castle-leg cycles
                            s.state, s.state_left = "SERVO", 300
                            s.pursuits += 1
                            s.vis_ticks = 0
                            steer(s)
                        else:
                            if s.state == "AWAY" and s.driver is not None \
                                    and s.driver.paused:
                                s.driver.relaunch(
                                    s.tick, in_world=s.tick
                                    - s.last_fix_tick <= 3000)
                            s.state = "ACQUIRE"
                    if s.chunk_left <= 0:
                        hi = 25 if s.state == "EXITSEEK" else 24
                        set_chunk(s, int(s.rng.integers(0, hi)))
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                if s.state == "ACQUIRE":
                    if s.chunk_left > 0:
                        s.chunk_left -= 1
                        next_actions.append(s.action)
                        continue
                    if vis_c >= det.vis_thr:
                        s.ema = col_c
                        s.stale = 0
                        s.pursuits += 1
                        s.vis_ticks = 0
                        if s.flavor == "E_decoy":
                            s.new_fake()
                        s.state, s.state_left = \
                            "SERVO", PLAN.pursuit_ticks
                        s.scans = 0
                        s.skip_streak = 0
                        steer(s)
                        s.chunk_left -= 1
                        next_actions.append(s.action)
                        continue
                    if s.scans < MAX_SCANS:
                        s.scans += 1
                        set_chunk(s, SCAN_CHUNK)
                        s.chunk_left -= 1
                        next_actions.append(s.action)
                        continue
                    s.skip_streak += 1
                    s.scans = 0
                    long_w = 600 if s.flavor == "E_cov" else 120
                    dwell = long_w if s.skip_streak >= 2 else 120
                    if s.driver is not None:
                        s.driver.cycle_fail(s.tick, "no-referent",
                                            dwell)
                    end_pursuit(s, "WANDER", dwell)
                    next_actions.append(NEUTRAL)
                    continue
                if s.state == "DOORPUSH":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        if s.driver is not None:
                            s.driver.commit_fail(s.tick)
                        end_pursuit(s, "WANDER", 30)
                        next_actions.append(NEUTRAL)
                        continue
                    if s.chunk_left <= 0:
                        s.jump_tog ^= 1
                        set_chunk(s, 10 if s.jump_tog else 2)
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                if s.state == "SERVO":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        if s.driver is not None:
                            s.driver.cycle_fail(s.tick,
                                                "referent-timeout", 30)
                        end_pursuit(s, "WANDER", 30)
                        next_actions.append(NEUTRAL)
                        continue
                    if vis_c >= det.vis_thr:
                        s.ema = ((1 - EMA_ALPHA) * s.ema
                                 + EMA_ALPHA * col_c)
                        s.stale = 0
                        s.vis_ticks += 1
                    else:
                        s.stale += 1
                    if s.stale >= VIS_STALE_MAX:
                        off_used = s.x_fake if s.flavor == "E_decoy" \
                            else s.ema
                        if abs(off_used) <= DOOR_OFF \
                                and s.vis_ticks >= DOOR_VIS_TICKS:
                            s.doorpushes += 1
                            if s.driver is not None:
                                s.driver.commit_ready(s.tick)
                            s.state, s.state_left = \
                                "DOORPUSH", DOOR_TICKS
                            s.stale = 0
                            next_actions.append(s.action)
                            continue
                        if s.scans < 3:
                            s.scans += 1
                            s.stale = 0
                            set_chunk(s, SCAN_CHUNK)
                        else:
                            if s.driver is not None:
                                s.driver.cycle_fail(s.tick,
                                                    "referent-lost", 30)
                            end_pursuit(s, "WANDER", 30)
                            next_actions.append(NEUTRAL)
                            continue
                    if s.chunk_left <= 0:
                        steer(s)
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                next_actions.append(NEUTRAL)
            actions = next_actions
            if step_i % 200 == 0:
                if stop_path.exists():
                    log("attempt2", "STOP honored")
                    stopped = True
                    break
                if all(b.done for b in boots):
                    break
            if step_i % 2000 == 0 and step_i:
                marks = {b.boot_id: (b.marks, b.state, b.tick)
                         for b in boots}
                log("attempt2", f"w{wave} t={step_i} {marks}")
    finally:
        for s in list(slots.values()):
            if not s.done:
                s.done = True
                s.end_reason = s.end_reason or "wave_end"
                if s.driver is not None:
                    s.driver.close(s.tick, "wave-end")
                if not s.menu_row_written:
                    _menu_row(s)
        try:
            pool.close()
        except Exception as err:
            log("attempt2", f"pool close error: {err}")
        _kill_survivors()

    rows = []
    for s in boots:
        _flush(s)
        if s.driver is not None:        # idempotent catch-all (never-
            s.driver.close(s.tick, "wave-end")   # slotted boots)
        if s.events:
            append_jsonl(OUT / "events.jsonl", s.events)
        row = {"boot_id": s.boot_id, "wave": s.wave, "slot": s.slot,
               "account": s.account, "flavor": s.flavor,
               "drill": s.drill, "budget": s.budget,
               "ticks": s.tick, "end_reason": s.end_reason,
               "decision_id": (s.decision or {}).get("decision_id"),
               "pick_node": (s.decision or {}).get("pick_node"),
               "servo_class": (s.decision or {}).get("servo_class"),
               "pursuits": s.pursuits, "drill_reps": s.drill_reps,
               "doorpushes": s.doorpushes,
               "reprologues": s.reprologues,
               "menu_presses": s.menu.presses,
               "menu_verified": s.menu.verified,
               "n_events": len(s.events),
               **(s.driver.boot_fields() if s.driver else {}),
               **s.marks}
        rows.append(row)
        if s.flavor != "E_cov" and s.decision:
            link_outcome(s.decision["decision_id"], s.boot_id, {
                "account": s.account, "flavor": s.flavor,
                "s1": s.marks["s1_tick"], "s2": s.marks["s2_tick"],
                "s3": s.marks["s3_tick"], "ticks": s.tick})
    append_jsonl(OUT / "boots.jsonl", rows)
    append_jsonl(OUT / "waves.jsonl", [{
        "wave": wave, "boots": [b.boot_id for b in boots],
        "accounts": [b.account for b in boots],
        "stopped": stopped,
        "ts": time.strftime("%H:%M:%S")}])
    return not stopped


def _menu_row(s, fallback=False):
    s.menu_row_written = True
    row = s.menu.row(s.boot_id, "m2-smoke" if SMOKE else "m2-c1",
                     s.marks["s1_tick"], fallback)
    append_jsonl(director.DECISIONS, [row])


def _flush(s):
    if s.tick < 100:
        return
    try:
        arrays = {k: np.array(v) for k, v in s.buf.items()}
        path = OUT / f"b-{s.boot_id}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
    except OSError as err:
        log("attempt2", f"npz write skipped ({err})")


def main() -> int:
    import torch
    from features import FrozenEncoder
    from point_live import LiveDetector
    from place_head import PlaceHead

    OUT.mkdir(parents=True, exist_ok=True)
    stop_path = REPO / "runs" / "phase1c" / "STOP"
    if stop_path.exists():
        log("attempt2", "standing STOP present — refusing to start "
            "(remove it after an authorized go)")
        return 2
    device = pick_4090()
    encoder = FrozenEncoder(device)
    det = LiveDetector(device)
    if det.vis_thr is None:
        log("attempt2", "FATAL: no operating point")
        return 2
    if not (P2 / "eye-v1.pt").exists() \
            or not (P2 / "black-feat.npy").exists():
        log("attempt2", "FATAL: run eye.py --validate first")
        return 2
    gates = json.loads(
        (REPO / "runs" / "phase1b" / "rebuild-gates.json").read_text())
    th = gates["thresholds"]
    atlas, _edges, adj_sets = load_atlas2(
        (th["theta_loc"], th["theta_new"], th["tau"]))
    adj = {k: tuple(v) for k, v in adj_sets.items()}
    node_idx = {n: i for i, n in enumerate(sorted(atlas.nodes))}
    ck = torch.load(REPO / "runs" / "phase1b" / "place-head-v2.pt",
                    map_location=device, weights_only=False)
    codec_model = PlaceHead(in_dim=ck["in_dim"]).to(device)
    codec_model.load_state_dict(ck["state"])
    codec_model.eval()
    mu_t = None

    prior = read_jsonl(OUT / "boots.jsonl")
    start_wave = max((r["wave"] for r in prior), default=-1) + 1
    tag = "m2s" if SMOKE else "m2"
    decision = _get_decision(f"{tag}-w{start_wave:03d}")
    log("attempt2", f"chain decision: {decision['pick_node']} "
        f"'{decision['target'][:50]}' cls={decision['servo_class']}")
    drill_path = P3M2 / ("drill-smoke.json" if SMOKE else "drill.json")
    drill = json.loads(drill_path.read_text())["stage"] \
        if drill_path.exists() else "s3"

    # ---- M2 plumbing: durable journals, registries, the CHAIN ----
    opts_journal = DurableJournal(OUT / "options-journal.jsonl")
    chains_journal = DurableJournal(OUT / "chains-journal.jsonl")
    ent_reg, pred_reg = build_registries(OUT / "registries")
    options = build_options(PLAN.budget_attempt)

    def _compile(block_tag, dec):
        c = compile_entry_chain(block_tag, dec, PLAN.budget_attempt,
                                ent_reg, pred_reg)
        chains_journal.append({"kind": "chain_compiled",
                               "chain": c.to_row(), "gaps": []})
        (OUT / "chain.json").write_text(
            json.dumps(c.to_row(), indent=1), encoding="ascii")
        log("attempt2", f"CHAIN OBJECT {c.chain_id} "
            f"provenance={c.provenance} on_death={c.on_death} "
            f"stages={[st.option_hint for st in c.stages]} "
            f"objective={c.objective_ref} bind={c.stages[1].bind}")
        return c

    chain = _compile(f"{tag}.w{start_wave:03d}", decision)
    t0 = time.time()

    try:
        for wave in range(start_wave, PLAN.waves):
            rows = read_jsonl(OUT / "boots.jsonl")
            counts, n_exp = _counts(rows)
            # M2 smoke: every boot runs the chain arm (no gate claim,
            # no null arm; the smoke tests the PLUMBING)
            accounts = ["ATTEMPT"] * PLAN.boots_per_wave if SMOKE \
                else assign_accounts(counts, PLAN.boots_per_wave)
            boots = []
            for slot, account in enumerate(accounts):
                flavor = None
                if account == "EXPAND":
                    flavor = expand_flavor(n_exp)
                    n_exp += 1
                budget = boot_budget(PLAN, account, flavor, drill)

                def make_driver(boot_id, slot_i, _chain=chain):
                    return ChainDriver(
                        _chain, options, boot_id, slot_i,
                        PLAN.menu_budget,
                        append_option_row=opts_journal.append,
                        append_chain_row=chains_journal.append,
                        pre_gate=True)

                boots.append(Boot(
                    wave, slot, 0, account, flavor,
                    drill if account == "CONSOLIDATE" else None,
                    budget, decision,
                    driver_factory=None if flavor == "E_cov"
                    else make_driver))
            log("attempt2", f"wave {wave}/{PLAN.waves} "
                f"{[(b.account, b.flavor, b.budget) for b in boots]} "
                f"drill={drill} chain={chain.chain_id} "
                f"({time.time() - t0:.0f}s)")
            ok = run_wave(wave, boots, encoder, det, codec_model, mu_t,
                          atlas, adj, node_idx, device, stop_path)
            if not ok:
                log("attempt2", "campaign stopped by STOP file")
                return 1
            # ---- block boundary: argmin (LIVE marks), re-pick ----
            if wave + 1 == PLAN.block_a_waves:
                rows = read_jsonl(OUT / "boots.jsonl")
                cp = chain_product(rows)
                drill = cp["argmin"] or "s3"
                drill_path.write_text(json.dumps(
                    {"stage": drill, "from_block_a": cp}, indent=1),
                    encoding="ascii")
                _ledger_append(
                    f"[block A done] chain boots {cp['n']}: in-world "
                    f"{cp.get('n_s1', 0)}, arrived {cp.get('n_s2', 0)}, "
                    f"entered {cp.get('n_s3', 0)} (live marks). "
                    f"Weakest stage: {drill}. Executing pick: "
                    f"'{decision['target']}'.")
                decision = _get_decision(f"{tag}-blockB")
                chain = _compile(f"{tag}.blockB", decision)
                log("attempt2", f"block B: drill={drill} pick="
                    f"{decision['pick_node']}")
    finally:
        opts_journal.close()
        chains_journal.close()
        ent_reg.close()
        pred_reg.close()
    log("attempt2", f"campaign complete ({time.time() - t0:.0f}s)")
    return 0


# ---------------------------------------------------------------- #
#  scoring (offline; ring-2 audit sanctioned here)                  #
# ---------------------------------------------------------------- #

def score() -> int:
    anchor = castle_anchor()
    rows = read_jsonl(OUT / "boots.jsonl")
    # STOP/restart-truncated boots never count in chain stats or the
    # gate window (declared: only budget-complete boots score)
    n_trunc = sum(1 for r in rows if r.get("end_reason") != "budget")
    rows = [r for r in rows if r.get("end_reason") == "budget"]
    if not rows:
        log("attempt2", "no boots to score")
        return 2
    for r in rows:
        p = OUT / f"b-{r['boot_id']}.npz"
        r["entered_truth"] = False
        r["entry_tick_truth"] = None
        r["min_door_dist"] = None
        if p.exists():
            d = np.load(p)
            lv = d["level"]
            ent = np.flatnonzero((lv[:-1] == 16) & (lv[1:] == 6))
            if len(ent):
                r["entered_truth"] = True
                r["entry_tick_truth"] = int(ent[0] + 1)
            m = d["mario"]
            ok = np.any(m != 0, axis=1) & (lv == 16)
            if ok.any():
                dd = np.linalg.norm(m[ok] - anchor, axis=1)
                r["min_door_dist"] = float(dd.min())
            w16 = np.flatnonzero(lv == 16)
            r["s1_truth"] = int(w16[0]) if len(w16) else None
    win = gate_window_rows(rows, PLAN.gate_window)
    win_ent = [r["entered_truth"] for r in win]
    dec = [r for r in rows if r.get("flavor") == "E_decoy"]
    dec_ent = [r["entered_truth"] for r in dec]
    cov = [r for r in rows if r.get("flavor") == "E_cov"]
    rngb = np.random.default_rng(11)
    ci = None
    if len(win_ent) >= 5 and len(dec_ent) >= 5:
        a = np.array(win_ent, float)
        b = np.array(dec_ent, float)
        diffs = [rngb.choice(a, len(a)).mean()
                 - rngb.choice(b, len(b)).mean()
                 for _ in range(3000)]
        ci = float(np.quantile(diffs, 0.05))
    # chain products: live marks and truth
    cp_live = chain_product(rows)
    truth_rows = []
    for r in rows:
        rr = dict(r)
        if r["entered_truth"]:
            rr["s3_tick"] = r["entry_tick_truth"]
            if rr.get("s1_tick") is None:
                rr["s1_tick"] = 0
        truth_rows.append(rr)
    cp_truth = chain_product(truth_rows)
    # eye live-vs-truth agreement on entry
    s3_live = [r for r in rows if stages_live(r)[2]]
    agree = sum(1 for r in s3_live if r["entered_truth"])
    g2 = director.g2_stats()
    drill_stage = None
    dp = P3M2 / ("drill-smoke.json" if SMOKE else "drill.json")
    block_a = None
    if dp.exists():
        dj = json.loads(dp.read_text())
        drill_stage = dj["stage"]
        block_a = dj.get("from_block_a")
    drill_reps = sum(r.get("drill_reps", 0) for r in rows
                     if r.get("account") == "CONSOLIDATE")
    report = {
        "module": "attempt2-m2", "date": time.strftime("%Y-%m-%d"),
        "smoke": SMOKE, "n_boots": len(rows),
        "n_truncated_excluded": n_trunc,
        "accounts": {a: sum(1 for r in rows if r["account"] == a)
                     for a in ACCOUNTS},
        "gate_window_n": len(win),
        "G1_entry_rate": (round(float(np.mean(win_ent)), 3)
                          if win else None),
        "G1_entries": int(np.sum(win_ent)) if win else 0,
        "decoy_n": len(dec),
        "decoy_entry_rate": (round(float(np.mean(dec_ent)), 3)
                             if dec else None),
        "G1_DIFF_ci_low": ci,
        "e_cov_n": len(cov),
        "e_cov_entry_rate": (round(float(np.mean(
            [r["entered_truth"] for r in cov])), 3) if cov else None),
        "attempt_entry_rate_all": (round(float(np.mean(
            [r["entered_truth"] for r in rows
             if r["account"] == "ATTEMPT"])), 3)
            if any(r["account"] == "ATTEMPT" for r in rows)
            else None),
        "chain_product_live": cp_live,
        "chain_product_truth": cp_truth,
        "block_a_ruling": block_a,
        "drill_stage": drill_stage, "drill_reps": drill_reps,
        "eye_entry_precision": (round(agree / len(s3_live), 3)
                                if s3_live else None),
        "eye_entry_recall": (round(agree / max(1, sum(
            1 for r in rows if r["entered_truth"]
            and (r["account"] != "EXPAND"
                 or r.get("flavor") == "E_decoy"))), 3)),
        "g2": g2,
        "menu": {
            "n_boots_fallback": sum(
                1 for r in read_jsonl(director.DECISIONS)
                if r.get("kind") == "menu_policy"
                and r.get("fell_back_to_babble")),
            "n_menu_rows": g2["n_menu_rows"],
        },
    }
    report["verdicts"] = {
        "G1_ENTRY": bool(len(win) >= PLAN.gate_window
                         and win and np.mean(win_ent) >= 0.5),
        "G1_DIFF": bool(ci is not None and ci > 0),
        "G2_DECISIONS": bool(
            g2["acted_bind_admitted_frac"] is not None
            and g2["acted_bind_admitted_frac"] >= 0.9),
        "G3_CHAIN": bool(cp_live["argmin"] is not None
                         and drill_stage is not None
                         and drill_reps > 0),
    }
    report["pass"] = all(report["verdicts"].values())
    (OUT / ("m2-smoke.json" if SMOKE else "m2.json")
     ).write_text(json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    if "--score" in sys.argv:
        raise SystemExit(score())
    rc = main()
    if rc == 0:
        rc = score()
    raise SystemExit(rc)
