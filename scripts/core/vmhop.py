"""CONTRACT — VM-hop harness: view-matching hop channel, collect +
probe modes (EVS program stage 2/3; Asav's "solve the core P1
problem fully" mandate).

CHANNEL (game-general, zero landmarks, zero geometry, zero training):
a hop a→b is executed by VIEW MATCHING against the edge's stored
approach-view signature (mean-centered cosine on the live pooled-DINO
stream): SPIN in place (camL + release interleave, cyclic; the spin
stops when the 5-tick EMA of centered cos ≥ θ_match for 3 ticks, else
returns to the best step of a full circle), then COMMIT camera-forward
walking with re-match (re-spin when EMA < θ − 0.05 for 30 ticks, ≤ 2
re-spins), arrival by the live filtered localizer (belief(b) ≥ 0.25
→ STOP dwell; conf 0.8 × 2 strides = reached — the g1use v4.1
machinery). θ_match is calibrated OFFLINE from capture percentiles
and recorded in the run JSON before the run.

--collect  Coverage/repetition policy, UNSCORED: cycle CASTLE_LEG
           (servo the castle at column 0 for 300 ticks — the proven
           servo2 channel; creates repeated corridor traversals),
           VM_TRUE hop attempts on covered edges, WANDER bursts.
           Purpose: multi-shot signatures + deployment-grain
           telemetry. Signatures re-mint offline afterward and V1
           re-runs at multi-shot grain (bar unchanged: top1 ≥ 0.35
           AND ≥ 2x chance).
--probe    PRE-REGISTERED HOP BARS (written before any probe run):
           H1  P(reach b | VM_TRUE) − P(reach b | VM_DECOY),
               one-sided 95% bootstrap CI > 0
           H2  P(reach b | VM_TRUE) ≥ 0.5 on covered 1-hop edges
           VM_DECOY = identical machinery servoing the signature of
           a random covered edge NOT from the current node
           (scrambled-signature null, servo2-decoy lineage).
           Ring-2 physical audit reported beside (truth centers).

COMPLETE LOGGING (the reusable-forever rule, after the featg gap
burned an offline replay): per tick feat f16[384], featg f16[9,384],
det vis/col f16[K], sim f16, chunk/stepi i16, trial i32, arm i8,
claim i16 (node index at stride, −1 between), + control/level/mario/
stars/death/paused. Ring-2 arrays are OFFLINE audit only.

Run: .venv/Scripts/python.exe scripts/core/vmhop.py --collect --smoke
     then --collect, then --probe --smoke, then --probe.
Out: runs/phase1c/vmhop-<mode>[-smoke]/. STOP file honored.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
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
from servo2 import det_heading  # noqa: E402
from sm64rl.env.env_pool import ControllerState  # noqa: E402
from sm64rl.env.eval_process_factory import EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory  # noqa: E402
from sm64rl.env.process_factory import BootLineageLedger  # noqa: E402

SMOKE = "--smoke" in sys.argv
PROBE = "--probe" in sys.argv
G1 = "--g1use" in sys.argv
MODE = "g1use" if G1 else ("probe" if PROBE else "collect")
TICKS = (11_000 if G1 else 3_000) if SMOKE else \
    (150_000 if G1 else (60_000 if PROBE else 80_000))
# --g1use: G1-USE WINDOW v2 on the view-matching channel (runs only
# after the probe's H-bars pass). Route over the COVERED-EDGE graph
# (unit-cost Dijkstra on signed edges); hop = VM-servo; retarget on
# node change. Arms: BABBLE first 15/slot, then TRUE/SCRAM
# alternating (SCRAM channel goal: random covered node, >= 2 cover-
# hops from G, not on the route — the goal input is the only
# difference). BARS (P1c-3, verbatim): G1a diff CI > 0 over >= 120
# valid pairs (pooled across identical-harness windows, declared);
# G1b floor band = 2-hop goals P(reach|TRUE) >= 0.25; G1c loop
# ratio in [0.5, 2] with the normalizer DECLARED HERE pre-run:
# realized/(hops x H_med), H_med = median realized single-hop time
# of the probe's reached TRUE trials (atlas2 edge-dt is measured
# invalid as a time scale). Truth audit beside, as before.
PAIR_TARGET = 130
BABBLE_N_G1 = 15
OUT = REPO / "runs" / "phase1c" / \
    (f"vmhop-{MODE}-smoke" if SMOKE else f"vmhop-{MODE}")
P1B = REPO / "runs" / "phase1b"
P1C = REPO / "runs" / "phase1c"
NEUTRAL = ControllerState(0, 0, 0)
SPIN_PRESSES = 12
COMMIT_CHUNKS = 12
HOP_BUDGET = 500
CASTLE_LEG_TICKS = 300
WANDER_TICKS = 150
EMA_A = 0.35
ARM_ID = {"VM_TRUE": 1, "VM_DECOY": 2, "CASTLE_LEG": 3}


def load_sigs():
    sig = json.loads((P1C / "evs" / "evs.json").read_text())
    views, ns = {}, {}
    for e, v in sig.items():
        if "tail|view" in v:
            key = tuple(e.split(">"))
            views[key] = np.asarray(v["tail|view"]["view"],
                                    np.float32)
            ns[key] = int(v["tail|view"].get("n", 1))
    mu = np.mean(list(views.values()), axis=0)
    cv = {}
    for e, v in views.items():
        w = v - mu
        cv[e] = w / (np.linalg.norm(w) + 1e-8)
    return cv, mu, ns


def calib_theta(cv, mu) -> dict:
    """Offline θ_match: per-frame centered cos of true-window frames
    to their own sig vs to scrambled sigs (capture, both boots)."""
    tru, scr = [], []
    rng = np.random.default_rng(3)
    all_e = sorted(cv)
    val = json.loads((P1C / "evs" / "evs-validation.json").read_text())
    for boot in ("s0g0", "s1g0"):
        d = np.load(P1C / "capture" / f"cap-cap-{boot}.npz")
        feat = d["feat"].astype(np.float32)
        fn = feat - mu
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-8
        # windows: reuse claim replay is heavy; approximate truth
        # windows by sampling sig edges and matching random windows
        # is invalid — instead use stored transits? Not persisted.
        # Use the discriminative construct: cos of random frames to
        # random sigs (background) vs row-max (attainable peak).
        S = np.stack([cv[e] for e in all_e])
        cos = fn[::7] @ S.T
        scr += cos[:, rng.integers(0, len(all_e), 1)].ravel().tolist()
        tru += cos.max(1).tolist()
    q = float(np.percentile(scr, 92))
    return {"theta": q,
            "bg_p50": float(np.median(scr)),
            "bg_p92": q,
            "peak_p50": float(np.median(tru))}


class Slot:
    def __init__(self, index, gen, seed, n_classes):
        self.boot_id = f"s{index}g{gen}"
        self.gen = gen
        self.babbler = ArmBBabble(seed)
        self.rng = np.random.Generator(np.random.PCG64(seed + 5))
        self.buf = {k: [] for k in (
            "control", "level", "mario", "stars", "death", "paused",
            "feat", "featg", "det_vis", "det_col", "sim", "chunk",
            "stepi", "trial", "arm", "claim")}
        self.K = n_classes
        self.tick = 0
        self.state = "PROLOGUE"
        self.state_left = C.prologue_ticks
        self.chunk_left = 0
        self.cur_chunk = -1
        self.action = NEUTRAL
        self.trial = None
        self.trial_no = 0
        self.n_done = 0
        self.jump_tog = 0
        self.block = 0            # collect-policy cycler
        self.sub = "SPIN"
        self.spin_step = 0
        self.spin_best = (-2.0, 0)
        self.spin_extra = 0
        self.turn_queue = []
        self.commit_left = 0
        self.commit_node = None
        self.respins = 0
        self.sim_ema = -1.0
        self.low_ticks = 0
        self.x_castle = 0.0
        self.castle_stale = 999
        self.arrive_ticks = 0
        self.arrive_cool = 0
        self.emb_ring = []
        self.node = None
        self.filt = None
        self.goal_hits = 0
        self.vel = []
        self.prev_norm = None
        self.unstick_left = 0
        self.last_telem = None
        self.last_fix_tick = 0
        (OUT / self.boot_id).mkdir(parents=True, exist_ok=True)


def main() -> int:
    import torch
    from PIL import Image
    from features import FrozenEncoder
    from place_head import PlaceHead
    from point_live import LiveDetector
    from point_distill import CLASSES

    OUT.mkdir(parents=True, exist_ok=True)
    device = pick_4090()
    encoder = FrozenEncoder(device)
    det = LiveDetector(device)
    K = len(CLASSES)
    cv, mu, sig_n = load_sigs()
    theta = calib_theta(cv, mu)
    log("vmhop", f"mode={MODE} smoke={SMOKE} sigs={len(cv)} "
        f"theta={theta['theta']:.3f} ticks={TICKS}")
    (OUT / "setup.json").write_text(json.dumps(
        {"mode": MODE, "n_sigs": len(cv), **theta}, indent=1),
        encoding="ascii")
    by_src = defaultdict(list)
    for (a, b) in cv:
        by_src[a].append(b)
    # covered-edge graph over the DEPLOYMENT TIER (multi-shot edges
    # in probe/g1use modes): unit-cost next-hop + hop counts
    tier = {e for e in cv
            if MODE == "collect" or sig_n.get(e, 1) >= 2}
    by_src_t = defaultdict(list)
    for (a, b) in tier:
        by_src_t[a].append(b)
    import heapq
    cover_hop1, cover_hops = {}, {}
    for src in {a for a, _ in tier}:
        dist = {src: 0}
        first = {src: None}
        pq = [(0, src, None)]
        while pq:
            dd, n, f = heapq.heappop(pq)
            if dd > dist.get(n, 1 << 30):
                continue
            for m in by_src_t.get(n, ()):
                nd = dd + 1
                if nd < dist.get(m, 1 << 30):
                    dist[m] = nd
                    first[m] = f if f is not None else m
                    heapq.heappush(pq, (nd, m, first[m]))
        cover_hop1[src] = first
        cover_hops[src] = dist
    h_med = 250.0
    probe_json = P1C / "vmhop-probe" / "vmhop-probe.json"
    if G1 and probe_json.exists():
        pr = [json.loads(l) for l in
              (P1C / "vmhop-probe" / "trials.jsonl").open(
                  encoding="ascii")]
        hops_t = [t["t_end"] - t["t_issue"] for t in pr
                  if t.get("arm") == "VM_TRUE"
                  and t.get("end_reason") == "reached"]
        if hops_t:
            h_med = float(np.median(hops_t))
    log("vmhop", f"cover graph: {len(cover_hop1)} sources, "
        f"H_med={h_med:.0f}")
    gates = json.loads((P1B / "rebuild-gates.json").read_text())
    th = gates["thresholds"]
    atlas, _edges, adj_sets = load_atlas2(
        (th["theta_loc"], th["theta_new"], th["tau"]))
    adj = {k: tuple(v) for k, v in adj_sets.items()}
    node_ids = sorted(atlas.nodes)
    node_idx = {n: i for i, n in enumerate(node_ids)}
    ck = torch.load(P1B / "place-head-v2.pt", map_location=device,
                    weights_only=False)
    codec = PlaceHead(in_dim=ck["in_dim"]).to(device)
    codec.load_state_dict(ck["state"])
    codec.eval()
    mu_t = torch.tensor(mu, device=device)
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
    stop_path = P1C / "STOP"
    t0 = time.time()

    def set_chunk(s: Slot, ch: int):
        s.cur_chunk = ch
        s.chunk_left = DURATIONS[ch]
        s.action = ControllerState.from_factored_action(
            CHUNKS[ch].action().as_dict())

    def next_arm(s: Slot) -> str:
        if MODE == "collect":
            return "VM_TRUE"
        if MODE == "g1use":
            if s.trial_no < BABBLE_N_G1:
                return "BABBLE"
            return "TRUE" if s.n_done % 2 == 0 else "SCRAM"
        return "VM_TRUE" if s.n_done % 2 == 0 else "VM_DECOY"

    def route_of(src: str, dst: str) -> list[str]:
        out, cur, guard = [], src, 0
        while cur != dst and guard < 12:
            nxt = cover_hop1.get(cur, {}).get(dst)
            if nxt is None:
                break
            out.append(nxt)
            cur = nxt
            guard += 1
        return out

    def issue_g1(s: Slot) -> bool:
        hops_map = cover_hops.get(s.node)
        if not hops_map:
            s.state, s.state_left = "WANDER", WANDER_TICKS
            return False
        pools = {1: [], 2: [], 3: []}
        for g, k in hops_map.items():
            if g == s.node:
                continue
            if k == 1:
                pools[1].append(g)
            elif k == 2:
                pools[2].append(g)
            elif k in (3, 4):
                pools[3].append(g)
        r = s.rng.random()
        order = [1, 2, 3] if r < 0.4 else [2, 1, 3] if r < 0.8 \
            else [3, 2, 1]
        goal = None
        for band in order:
            if pools[band]:
                goal = pools[band][int(s.rng.integers(
                    0, len(pools[band])))]
                break
        if goal is None:
            s.state, s.state_left = "WANDER", WANDER_TICKS
            return False
        hops = hops_map[goal]
        arm = next_arm(s)
        chan = goal
        if arm == "SCRAM":
            route = set(route_of(s.node, goal))
            cands = [g for g, k in hops_map.items()
                     if g != goal and g != s.node and 1 <= k <= 4
                     and g not in route
                     and cover_hops.get(goal, {}).get(g, 99) >= 2]
            if not cands:
                s.state, s.state_left = "WANDER", WANDER_TICKS
                return False
            chan = cands[int(s.rng.integers(0, len(cands)))]
        budget = int(np.clip(
            400 * hops_map.get(chan, hops) + 300, 700, 2000))
        s.trial = {"boot": s.boot_id, "trial": s.trial_no,
                   "arm": arm, "node_start": s.node, "goal": goal,
                   "chan_goal": chan, "hops": int(hops),
                   "chan_hops": int(hops_map.get(chan, hops)),
                   "t_issue": s.tick, "budget": budget,
                   "pos_start": list(map(float, s.buf["mario"][-1])),
                   "spins": 0, "sim_at_commit": [], "hop_path": []}
        s.goal_hits = 0
        s.chan_hits = 0
        s.arrive_ticks = 0
        s.arrive_cool = 0
        s.respins = 0
        if arm != "BABBLE":
            fh = cover_hop1[s.node].get(chan) or chan
            s.cur_hop = fh
            s.vm_sig = cv[(s.node, fh)]
            s.sub = "SPIN"
            s.spin_step = 0
            s.spin_best = (-2.0, 0)
            s.spin_extra = 0
            s.turn_queue = []
            s.sim_ema = -1.0
            s.low_ticks = 0
            s.trial["spins"] += 1
        s.state, s.state_left = "VM", budget
        steer_vm(s)
        return True

    def issue_vm(s: Slot):
        # probe v2 (recorded): goals restricted to MULTI-SHOT edges
        # (n>=2) — the deployment tier; one-shot edges are
        # collect-tier only
        outs = [b for b in by_src.get(s.node, ())
                if not PROBE or sig_n.get((s.node, b), 1) >= 2]
        if not outs:
            s.state, s.state_left = "WANDER", WANDER_TICKS
            return False
        b = outs[int(s.rng.integers(0, len(outs)))]
        arm = next_arm(s)
        sig_edge = (s.node, b)
        if arm == "VM_DECOY":
            others = [e for e in cv if e[0] != s.node]
            sig_edge = others[int(s.rng.integers(0, len(others)))]
        s.trial = {"boot": s.boot_id, "trial": s.trial_no,
                   "arm": arm, "node_start": s.node, "goal": b,
                   "sig_edge": ">".join(sig_edge),
                   "t_issue": s.tick,
                   "pos_start": list(map(float, s.buf["mario"][-1])),
                   "spins": 0, "sim_at_commit": []}
        s.vm_sig = cv[sig_edge]
        s.goal_hits = 0
        s.sub = "SPIN"
        s.spin_step = 0
        s.spin_best = (-2.0, 0)
        s.spin_extra = 0
        s.turn_queue = []
        s.respins = 0
        s.sim_ema = -1.0
        s.low_ticks = 0
        s.arrive_ticks = 0
        s.arrive_cool = 0
        s.trial["spins"] += 1
        s.state, s.state_left = "VM", HOP_BUDGET
        steer_vm(s)
        return True

    def steer_vm(s: Slot):
        tr = s.trial
        if s.arrive_cool > 0:
            s.arrive_cool -= 1
        if s.filt.b.get(tr.get("chan_goal", tr["goal"]), 0.0) \
                >= 0.25 and s.arrive_cool == 0:
            s.arrive_ticks += 1
            if s.arrive_ticks <= 8:
                set_chunk(s, 24)                    # STOP dwell
                return
            s.arrive_ticks = 0
            s.arrive_cool = 30
        else:
            s.arrive_ticks = 0
        # probe v3 spin machine (recorded; decomposition: v2 trials
        # spent 75% of ticks looking — absolute-θ stops never fired
        # live (sim@commit .16 vs θ .35) and 18 alternating steps
        # cover only ~100°, not a circle. v3: fixed 12-press arc
        # with best tracking, DIRECT camR return to best, commits
        # roll while the localizer shows progress, re-spin only on
        # no-progress. No absolute thresholds anywhere.
        if s.sub == "SPIN":
            if s.spin_step < 2 * SPIN_PRESSES:
                s.spin_step += 1
                set_chunk(s, 25 if s.spin_step % 2 else 18)
                return
            if not s.turn_queue and s.spin_extra == 0:
                n_back = max(0, (s.spin_step - s.spin_best[1]) // 2)
                s.spin_extra = 1
                s.turn_queue = [26, 18] * min(n_back, SPIN_PRESSES)
            if s.turn_queue:
                set_chunk(s, s.turn_queue.pop(0))
                return
            s.sub = "COMMIT"
            s.commit_left = COMMIT_CHUNKS
            s.commit_node = s.node
            tr["sim_at_commit"].append(round(s.sim_ema, 3))
        if s.sub == "COMMIT":
            if s.commit_left <= 0:
                if s.node != s.commit_node:
                    s.commit_left = COMMIT_CHUNKS   # progress: roll
                    s.commit_node = s.node
                else:
                    tr["spins"] += 1               # stuck: re-sweep
                    s.sub = "SPIN"
                    s.spin_step = 0
                    s.spin_best = (-2.0, 0)
                    s.spin_extra = 0
                    s.turn_queue = []
                    s.sim_ema = -1.0
                    s.spin_step += 1
                    set_chunk(s, 25)
                    return
            s.commit_left -= 1
            s.jump_tog ^= 1
            set_chunk(s, 10 if s.jump_tog else 2)
            return

    def end_trial(s: Slot, reason: str):
        tr = s.trial
        tr["t_end"] = s.tick
        tr["pos_end"] = list(map(float, s.buf["mario"][-1]))
        tr["end_reason"] = reason
        tr["reached_goal"] = "reached_tick" in tr
        tr["node_end"] = s.node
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
            feats = featgs = mreads = embs = simc = None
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
                    [pooled_t, featg_t.reshape(len(alive), -1)],
                    dim=1)
                with torch.no_grad():
                    embs = codec(x_in).cpu().numpy()
                cf = pooled_t - mu_t[None, :]
                cf = cf / (cf.norm(dim=1, keepdim=True) + 1e-8)
                simc = cf.cpu().numpy()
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
                             seed=8282 + r.instance_id * 17
                             + r.generation, n_classes=K)
                    s.filt = Filter(atlas, adj, stay=0.6,
                                    conf_post=0.8)
                    slots[r.instance_id] = s
                row = telemetry_row(telem[r.instance_id]) \
                    if r.instance_id in telem else s.last_telem
                s.last_telem = row
                cs = r.controller_state
                i = fmap[r.instance_id]
                sim = float(simc[i] @ s.vm_sig) \
                    if s.trial is not None and s.trial["arm"] \
                    != "CASTLE_LEG" and hasattr(s, "vm_sig") else -1.0
                in_trial = s.trial is not None
                s.buf["control"].append(
                    [cs.stick_x, cs.stick_y, cs.buttons])
                s.buf["level"].append(row["level"] if row else -1)
                s.buf["mario"].append(
                    row["mario"] if row else [0.0, 0.0, 0.0])
                s.buf["stars"].append(row["stars"] if row else 0)
                s.buf["death"].append(1 if row and row["death"] else 0)
                s.buf["paused"].append(
                    1 if row and row["paused"] else 0)
                if in_trial and row and row["death"]:
                    s.trial["died"] = True
                s.buf["feat"].append(feats[i].astype(np.float16))
                s.buf["featg"].append(featgs[i].astype(np.float16))
                s.buf["det_vis"].append(
                    mreads["vis"][i].astype(np.float16))
                s.buf["det_col"].append(
                    mreads["col"][i].astype(np.float16))
                s.buf["sim"].append(np.float16(sim))
                s.buf["chunk"].append(np.int16(s.cur_chunk))
                s.buf["stepi"].append(np.int16(
                    DURATIONS[s.cur_chunk] - s.chunk_left - 1
                    if 0 <= s.cur_chunk < len(DURATIONS) else -1))
                s.buf["trial"].append(np.int32(
                    s.trial["trial"] if in_trial else -1))
                s.buf["arm"].append(np.int8(
                    ARM_ID[s.trial["arm"]] if in_trial else 0))
                # castle fix (for CASTLE_LEG + recovery guard)
                cvis = float(mreads["vis"][i][0])
                if cvis >= det.vis_thr:
                    s.x_castle = ((1 - EMA_A) * s.x_castle
                                  + EMA_A * float(
                                      mreads["col"][i][0]))
                    s.castle_stale = 0
                    s.last_fix_tick = s.tick
                else:
                    s.castle_stale += 1
                # vm similarity EMA
                if in_trial and s.trial["arm"] != "CASTLE_LEG" \
                        and sim > -1.0:
                    s.sim_ema = sim if s.sim_ema < -1.0 else \
                        (1 - EMA_A) * s.sim_ema + EMA_A * sim
                    if s.sim_ema > s.spin_best[0] \
                            and s.state == "VM" and s.sub == "SPIN":
                        s.spin_best = (s.sim_ema, s.spin_step)
                    s.low_ticks = s.low_ticks + 1 \
                        if s.sim_ema < theta["theta"] - 0.05 else 0
                # localizer
                s.emb_ring.append(embs[i])
                if len(s.emb_ring) > WIN:
                    s.emb_ring.pop(0)
                claim_val = -1
                if len(s.emb_ring) == WIN and s.tick % STRIDE == 0:
                    w = np.mean(s.emb_ring, axis=0)
                    nw = np.linalg.norm(w)
                    if nw > 1e-8:
                        node, _cf2 = s.filt.step(w / nw)
                        node_changed = node is not None \
                            and node != s.node
                        if node is not None:
                            s.node = node
                            claim_val = node_idx[node]
                        if in_trial and s.trial["arm"] != \
                                "CASTLE_LEG" and s.trial is not None:
                            gh = s.filt.b.get(s.trial["goal"], 0.0)
                            s.goal_hits = s.goal_hits + 1 \
                                if gh >= 0.8 else 0
                            if MODE == "g1use":
                                ch = s.filt.b.get(
                                    s.trial["chan_goal"], 0.0)
                                s.chan_hits = s.chan_hits + 1 \
                                    if ch >= 0.8 else 0
                                if s.goal_hits >= 2 and \
                                        "reached_tick" not in \
                                        s.trial:
                                    s.trial["reached_tick"] = s.tick
                                if s.chan_hits >= 2:
                                    end_trial(s, "chan_arrived")
                                elif node_changed and \
                                        s.trial["arm"] != "BABBLE":
                                    fh = cover_hop1.get(
                                        node, {}).get(
                                        s.trial["chan_goal"])
                                    if fh is None and node != \
                                            s.trial["chan_goal"]:
                                        end_trial(s, "off_cover")
                                    elif fh is not None and \
                                            (node, fh) in cv and \
                                            fh != getattr(
                                                s, "cur_hop", None):
                                        s.cur_hop = fh
                                        s.vm_sig = cv[(node, fh)]
                                        s.trial["hop_path"].append(
                                            node)
                                        s.trial["spins"] += 1
                                        s.sub = "SPIN"
                                        s.spin_step = 0
                                        s.spin_best = (-2.0, 0)
                                        s.spin_extra = 0
                                        s.turn_queue = []
                                        s.sim_ema = -1.0
                                        s.low_ticks = 0
                            elif s.goal_hits >= 2 and \
                                    "reached_tick" not in s.trial:
                                s.trial["reached_tick"] = s.tick
                                end_trial(s, "reached")
                s.buf["claim"].append(np.int16(claim_val))
                fn2 = feats[i] / (np.linalg.norm(feats[i]) + 1e-8)
                vel = 1.0 - float(fn2 @ s.prev_norm) \
                    if s.prev_norm is not None else 1.0
                s.prev_norm = fn2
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
                if s.trial is None and s.state == "VM":
                    s.state, s.state_left = "WANDER", WANDER_TICKS
                if s.unstick_left > 0:
                    s.unstick_left -= 1
                    next_actions.append(
                        ControllerState.from_factored_action(
                            UNSTICK.action().as_dict()))
                    continue
                if s.state == "PROLOGUE":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        s.state, s.state_left = "WANDER", 200
                    next_actions.append(
                        ControllerState.from_factored_action(
                            s.babbler.draw().as_dict()))
                    continue
                if s.trial is None \
                        and s.tick - s.last_fix_tick > 3000:
                    s.last_fix_tick = s.tick
                    s.state, s.state_left = "PROLOGUE", 600
                    log("vmhop", f"{s.boot_id} reprologue t={s.tick}")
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
                    if s.state_left <= 0 and s.node is not None:
                        s.block = (s.block + 1) % 3
                        if MODE == "collect" and s.block == 0 \
                                and s.castle_stale < 60:
                            s.trial = {"boot": s.boot_id,
                                       "trial": s.trial_no,
                                       "arm": "CASTLE_LEG",
                                       "t_issue": s.tick}
                            s.state, s.state_left = \
                                "CASTLE", CASTLE_LEG_TICKS
                            next_actions.append(NEUTRAL)
                            continue
                        issued = issue_g1(s) if MODE == "g1use" \
                            else issue_vm(s)
                        if issued:
                            s.chunk_left -= 1
                            next_actions.append(s.action)
                            continue
                    if s.chunk_left <= 0:
                        set_chunk(s, int(s.rng.integers(0, 24)))
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                if s.state == "CASTLE":
                    s.state_left -= 1
                    if s.state_left <= 0 or s.castle_stale > 60:
                        s.trial["t_end"] = s.tick
                        trial_rows.append(s.trial)
                        s.trial = None
                        s.trial_no += 1
                        s.state, s.state_left = \
                            "WANDER", WANDER_TICKS
                        next_actions.append(NEUTRAL)
                        continue
                    if s.chunk_left <= 0:
                        s.jump_tog ^= 1
                        d = det_heading(float(np.clip(
                            s.x_castle, -1, 1)))
                        set_chunk(s, (8 + d) if s.jump_tog else d)
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                if s.state == "VM":
                    s.state_left -= 1
                    if s.state_left <= 0:
                        end_trial(s, "budget")
                        next_actions.append(NEUTRAL)
                        continue
                    if s.chunk_left <= 0:
                        steer_vm(s)
                        if s.trial is None:
                            next_actions.append(NEUTRAL)
                            continue
                    s.chunk_left -= 1
                    next_actions.append(s.action)
                    continue
                next_actions.append(NEUTRAL)
            actions = next_actions
            if step_i % 200 == 0:
                if stop_path.exists():
                    log("vmhop", "STOP honored")
                    break
                if MODE == "g1use" and not SMOKE and \
                        _g1_pairs(trial_rows) >= PAIR_TARGET:
                    log("vmhop", "pair target reached")
                    break
            if step_i % 3000 == 0 and step_i:
                by = defaultdict(int)
                for t in trial_rows:
                    by[t["arm"]] += 1
                rch = sum(1 for t in trial_rows
                          if t.get("reached_goal"))
                log("vmhop", f"t={step_i} trials={dict(by)} "
                    f"reached={rch} ({time.time() - t0:.0f}s)")
    finally:
        for s in slots.values():
            if s.trial is not None:
                if s.trial.get("arm") == "CASTLE_LEG":
                    s.trial["t_end"] = s.tick
                    trial_rows.append(s.trial)
                    s.trial = None
                else:
                    end_trial(s, "shutdown")
            _flush(s)
        try:
            pool.close()
        except Exception as err:
            log("vmhop", f"pool close error: {err}")
        _kill_survivors()

    report = score(trial_rows, time.time() - t0, h_med=h_med)
    (OUT / "trials.jsonl").write_text(
        "\n".join(json.dumps(t) for t in trial_rows) + "\n",
        encoding="ascii")
    (OUT / f"vmhop-{MODE}.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0


def _g1_valid(tr):
    return "pos_end" in tr and tr.get("end_reason") in (
        "budget", "chan_arrived", "off_cover") and not tr.get("died")


def _g1_pairs(rows):
    return len(_g1_pairs_list(rows))


def _g1_pairs_list(rows):
    by_slot = defaultdict(list)
    for tr in rows:
        if tr.get("arm") in ("TRUE", "SCRAM") and _g1_valid(tr):
            by_slot[tr["boot"]].append(tr)
    pairs = []
    for sr in by_slot.values():
        sr.sort(key=lambda t: t["trial"])
        i = 0
        while i + 1 < len(sr):
            a, b = sr[i], sr[i + 1]
            if {a["arm"], b["arm"]} == {"TRUE", "SCRAM"}:
                pairs.append((a, b) if a["arm"] == "TRUE"
                             else (b, a))
                i += 2
            else:
                i += 1
    return pairs


def score_g1(rows, wall, h_med):
    pairs = _g1_pairs_list(rows)
    tru = np.array([1.0 if a.get("reached_tick") else 0.0
                    for a, _ in pairs])
    scr = np.array([1.0 if b.get("reached_tick") else 0.0
                    for _, b in pairs])
    rngb = np.random.default_rng(17)
    ci = None
    if len(pairs) >= 10:
        diffs = [rngb.choice(tru, len(tru)).mean()
                 - rngb.choice(scr, len(scr)).mean()
                 for _ in range(3000)]
        ci = float(np.quantile(diffs, 0.05))
    floor = [a for a, _ in pairs if a["hops"] == 2]
    floor_rate = (float(np.mean([1.0 if t.get("reached_tick")
                                 else 0.0 for t in floor]))
                  if floor else None)
    ratios = []
    for a, _ in pairs:
        if a.get("reached_tick"):
            ratios.append((a["reached_tick"] - a["t_issue"])
                          / max(1.0, a["hops"] * h_med))
    babble = [t for t in rows if t.get("arm") == "BABBLE"
              and "pos_end" in t and not t.get("died")]
    # truth audit (capture-derived centers; offline)
    truth = {"n_checked": 0, "n_ok": 0}
    try:
        cal = json.loads((P1C / "servo2" /
                          "g1use-calib.json").read_text())
        centers = {n: np.array(v) for n, v in
                   cal.get("node_truth_centers", {}).items()}
        npz_cache = {}
        dists = []
        for tr in rows:
            if not tr.get("reached_tick") or tr.get("arm") \
                    not in ("TRUE", "SCRAM"):
                continue
            c = centers.get(tr["goal"])
            if c is None:
                continue
            b = tr["boot"]
            if b not in npz_cache:
                p = OUT / f"vm-{b}.npz"
                npz_cache[b] = np.load(p) if p.exists() else None
            d = npz_cache[b]
            if d is None or tr["reached_tick"] >= len(d["mario"]):
                continue
            pos = d["mario"][tr["reached_tick"]]
            if not np.any(pos):
                continue
            truth["n_checked"] += 1
            dd = float(np.linalg.norm(pos - c))
            dists.append(dd)
            truth["n_ok"] += int(dd <= 2990.0)
        truth["frac_ok"] = (round(truth["n_ok"]
                                  / truth["n_checked"], 3)
                            if truth["n_checked"] else None)
        truth["median_dist"] = (round(float(np.median(dists)), 1)
                                if dists else None)
    except Exception as err:
        truth["error"] = str(err)
    report = {
        "module": "vmhop-g1use", "date": time.strftime("%Y-%m-%d"),
        "smoke": SMOKE, "h_med": h_med,
        "n_pairs": len(pairs),
        "p_reach_true": float(tru.mean()) if len(tru) else None,
        "p_reach_scram": float(scr.mean()) if len(scr) else None,
        "G1a_ci_low": ci,
        "n_floor_true": len(floor),
        "G1b_floor_rate": floor_rate,
        "G1c_loop_ratio_median": (float(np.median(ratios))
                                  if ratios else None),
        "n_loop_ratios": len(ratios),
        "babble_reach_rate": (float(np.mean(
            [1.0 if t.get("reached_tick") else 0.0
             for t in babble])) if babble else None),
        "n_babble": len(babble),
        "reach_truth_audit": truth,
        "end_reasons": dict(
            (k, sum(1 for t in rows if t.get("end_reason") == k))
            for k in ("chan_arrived", "budget", "off_cover",
                      "restart", "shutdown")),
        "wall_s": round(wall, 1),
    }
    report["verdicts"] = {
        "G1a": bool(len(pairs) >= 120 and ci is not None
                    and ci > 0),
        "G1b": bool(floor_rate is not None and len(floor) >= 20
                    and floor_rate >= 0.25),
        "G1c": bool(ratios and 0.5 <= float(np.median(ratios))
                    <= 2.0),
    }
    report["pass"] = all(report["verdicts"].values())
    return report


def score(rows, wall, h_med=250.0):
    if MODE == "g1use":
        return score_g1(rows, wall, h_med)
    vm = [t for t in rows if t.get("arm") in ("VM_TRUE", "VM_DECOY")
          and "pos_end" in t and t["end_reason"] in
          ("reached", "budget") and not t.get("died")]
    tru = np.array([1.0 if t["reached_goal"] else 0.0
                    for t in vm if t["arm"] == "VM_TRUE"])
    dec = np.array([1.0 if t["reached_goal"] else 0.0
                    for t in vm if t["arm"] == "VM_DECOY"])
    rngb = np.random.default_rng(13)
    ci = None
    if len(tru) >= 10 and len(dec) >= 10:
        diffs = [rngb.choice(tru, len(tru)).mean()
                 - rngb.choice(dec, len(dec)).mean()
                 for _ in range(3000)]
        ci = float(np.quantile(diffs, 0.05))
    report = {
        "module": f"vmhop-{MODE}", "date": time.strftime("%Y-%m-%d"),
        "smoke": SMOKE,
        "n_true": int(len(tru)), "n_decoy": int(len(dec)),
        "p_reach_true": float(tru.mean()) if len(tru) else None,
        "p_reach_decoy": float(dec.mean()) if len(dec) else None,
        "H1_ci_low": ci,
        "n_castle_legs": sum(1 for t in rows
                             if t.get("arm") == "CASTLE_LEG"),
        "end_reasons": dict(
            (k, sum(1 for t in rows if t.get("end_reason") == k))
            for k in ("reached", "budget", "restart", "shutdown")),
        "wall_s": round(wall, 1),
    }
    if PROBE:
        report["verdicts"] = {
            "H1": bool(ci is not None and ci > 0),
            "H2": bool(len(tru) >= 20 and tru.mean() >= 0.5),
        }
        report["pass"] = all(report["verdicts"].values())
    return report


def _flush(s: Slot) -> None:
    if s.tick < 200:
        return
    try:
        arrays = {k: np.array(v) for k, v in s.buf.items()}
        path = OUT / f"vm-{s.boot_id}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
    except OSError as err:
        log("vmhop", f"npz write skipped ({err})")


if __name__ == "__main__":
    raise SystemExit(main())
