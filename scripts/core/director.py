"""CONTRACT — director.py: the Phase-2 chooser (build-plan Phase 2
module 2; spec §4.6). Async semantic goal selection over the agent's
OWN recorded frames; menu ownership; the decision record.

Inputs:  runs/phase2/keyframes/ (per-node JPEGs minted by --keyframes
         from capture localizer claims — the §4.2 bounded exception),
         atlas2 graph, judge.py admission machinery (score >= 7,
         margin >= 2, inverse — I8), llama server.
Outputs: runs/phase2/decisions.jsonl (append-only: every proposal,
         admitted or not, with shortlist + wall time), decision
         outcome rows appended by the live harness to
         runs/phase2/decision-outcomes.jsonl (linkage for G2).
Invariants: I8 (unadmitted picks are DISCARDED, never acted on),
         I10 (the live control loop holds no VLM handle — Director
         calls run between waves, minutes-scale, and MenuPolicy is a
         deterministic press pattern with zero VLM), I13 (prompts
         are generic elicitation — judge.PROPOSE_PROMPT verbatim; the
         target->servo-class map uses only the detector's own class
         vocabulary).

SHORTLIST (dumb + auditable, logged whole with every decision):
  <= 6 nodes = route next hops (when a chain exists) + top-visited
  keyframed nodes, greedily max-hop-separated for diversity. No
  scores, no learned curation — the shortlist IS the policy and must
  stay legible (spec §4.6 CON).

MENU OWNERSHIP (build-plan module 4): MenuPolicy replaces the fixed
prologue as the PRIMARY menu escape: deterministic press pattern
(A-tap / START-tap alternating, dwell between), each press self-
verified by the screen-change gap (menus are static — the spin-
contamination class does not exist there); falls back to prologue
babble after menu_budget ticks (recorded as a policy failure in the
decision row). The §5.6 START/A-on-static UI prior, made owned and
audited.

Acceptance (no fleet): --replay runs shortlist -> pick -> admission
on recorded frames 3x salted, asserts >= 1 admission, schema-valid
rows, servo-class mapping, and a nonsense-statement rejection
control. Out: runs/phase2/director-replay.json.

Run: .venv/Scripts/python.exe scripts/core/director.py --keyframes
     .venv/Scripts/python.exe scripts/core/director.py --replay
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from goals import append_jsonl, read_jsonl  # noqa: E402

OUT = REPO / "runs" / "phase2"
KEY = OUT / "keyframes"
P1C = REPO / "runs" / "phase1c"
DECISIONS = OUT / "decisions.jsonl"
OUTCOMES = OUT / "decision-outcomes.jsonl"
K_PER_NODE = 3
SHORTLIST_N = 6
# target-text -> detector class, from the detector's OWN vocabulary
# (point_distill.CLASSES); synonyms are morphological only.
CLASS_TOKENS = {0: ("castle", "building", "tower"),
                1: ("tree", "trees"),
                2: ("wall", "walls")}
# Chain-actionable classes = channels that passed their LIVE servo
# bars (servo2: castle only; trees/wall D-COL .641/.52, never
# live-validated — closure report lists multi-class servoing as
# Phase-2+ hardening). A capability constraint, not route text:
# picks needing unwired channels are recorded + retried.
WIRED_CLASSES = {0}


def mint_keyframes() -> int:
    """Replay the accepted localizer over the capture boots; store
    <= K_PER_NODE JPEGs per node at confident claim ticks (time-
    spread). Bounded pixel store per §4.2."""
    import shutil
    import torch
    from atlas2 import load_atlas2, localizer_nodes
    from harness import log, pick_4090
    from place_head import PlaceHead

    device = pick_4090()
    atlas, _edges, adj = load_atlas2()
    ck = torch.load(REPO / "runs" / "phase1b" / "place-head-v2.pt",
                    map_location=device, weights_only=False)
    model = PlaceHead(in_dim=ck["in_dim"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    from PIL import Image
    from features import FrozenEncoder
    from point_live import LiveDetector

    encoder = FrozenEncoder(device)
    det = LiveDetector(device)
    per_node: dict[str, list] = {}
    for boot in ("s0g0", "s1g0"):
        claims = localizer_nodes(boot, atlas, adj, model, device)
        for t, node in claims.items():
            jp = P1C / "capture" / f"cap-{boot}" / f"t{t:05d}.jpg"
            if jp.exists():
                per_node.setdefault(node, []).append((boot, t, jp))
    KEY.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for node, rows in per_node.items():
        rows.sort(key=lambda r: (r[0], r[1]))
        step = max(1, len(rows) // K_PER_NODE)
        picks = rows[::step][:K_PER_NODE]
        (KEY / node).mkdir(exist_ok=True)
        stored, vis = [], []
        for boot, t, jp in picks:
            dst = KEY / node / f"{boot}-t{t:05d}.jpg"
            try:
                shutil.copyfile(jp, dst)
            except OSError:
                continue
            img = np.asarray(Image.open(jp).convert("RGB"))
            mr = det.read_multi(encoder._tokens(img))
            stored.append(dst.name)
            vis.append([round(float(v), 3) for v in mr["vis"][0]])
        manifest[node] = {"n_claims": len(rows), "stored": stored,
                          "det_vis": vis}
    (KEY / "manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="ascii")
    log("director", f"keyframes: {len(manifest)} nodes, "
        f"{sum(len(v['stored']) for v in manifest.values())} JPEGs")
    return 0


def _hops():
    from atlas2 import graph_distances, load_atlas2
    atlas, edges, _adj = load_atlas2()
    ids, idx, _D, Hd = graph_distances(edges, atlas.nodes)
    return ids, idx, Hd


def shortlist(route_hops: list[str] | None = None) -> list[dict]:
    """<= SHORTLIST_N candidates: route next hops first, then top-
    claimed keyframed nodes greedily max-hop-separated."""
    man = json.loads((KEY / "manifest.json").read_text())
    ids, idx, Hd = _hops()
    have = [n for n in man if man[n]["stored"] and n in idx]
    out: list[str] = []
    for n in (route_hops or []):
        if n in have and n not in out:
            out.append(n)
    ranked = sorted(have, key=lambda n: -man[n]["n_claims"])
    while len(out) < SHORTLIST_N and ranked:
        if not out:
            out.append(ranked.pop(0))
            continue
        best, best_d = None, -1.0
        for n in ranked:
            d = min(float(Hd[idx[n], idx[o]]) for o in out)
            if np.isinf(d):
                d = 99.0
            if d > best_d:
                best, best_d = n, d
        out.append(best)
        ranked.remove(best)

    def rep_img(n):
        """Representative keyframe = max detector vis over classes
        (the chain needs a SERVOABLE landmark in view; curation by
        the agent's own gated detector, logged in the manifest)."""
        vis = man[n].get("det_vis") or []
        if not vis:
            return man[n]["stored"][0]
        return man[n]["stored"][int(np.argmax([max(v) for v in vis]))]

    return [{"node": n, "img": str(KEY / n / rep_img(n)),
             "n_claims": man[n]["n_claims"]} for n in out]


def servo_class(target: str) -> int | None:
    low = target.lower()
    for cls, toks in CLASS_TOKENS.items():
        if any(t in low for t in toks):
            return cls
    return None


DISTINCT_LINE = (
    "\nThe landmark must be DISTINCTIVE: clearly visible in the image "
    "you pick but NOT visible from most of the other images (a "
    "far-away landmark seen from everywhere identifies nothing).")


def _propose(judge, deck: list[Path], ledger: str, attempt: int,
             salt: str):
    """judge.propose_grounded's admission machinery VERBATIM
    (score >= 7, margin >= 2 over the field median, inverse
    majority), with the generic distinctiveness requirement appended
    to the prompt and a cache salt per campaign."""
    from judge import PROPOSE_PROMPT, VERIFY_PROMPT, _yes_no
    prompt = PROPOSE_PROMPT.format(
        n=len(deck), ledger=ledger[-2600:] or "(none yet)")
    prompt += DISTINCT_LINE
    if attempt:
        prompt += f"\n(Fresh look, round {attempt + 1}.)"
    reply = judge.vlm._generate(deck, prompt, max_new_tokens=260,
                                salt=salt)
    pick, statement, why = None, None, ""
    for line in reply.splitlines():
        upper = line.strip().upper()
        if upper.startswith("PICK:"):
            digits = "".join(ch for ch in line.split(":", 1)[1]
                             if ch.isdigit())
            pick = int(digits) if digits else None
        elif upper.startswith("TARGET:"):
            statement = line.split(":", 1)[1].strip().strip('."')
        elif upper.startswith("WHY:"):
            why = line.split(":", 1)[1].strip()
    if pick is None or statement is None or len(statement) < 6 \
            or not (1 <= pick <= len(deck)):
        return None, "parse"
    frame = deck[pick - 1]
    score, _ = judge.vlm.score(str(frame), statement)
    if score < 7.0:
        return None, "score"
    others = [judge.vlm.score(str(p), statement)[0]
              for p in deck if p != frame]
    if others:
        median = sorted(others)[len(others) // 2]
        if score - median < 2.0:
            return None, "margin"
    verdict, _ = _yes_no(judge.vlm, frame,
                         VERIFY_PROMPT.format(statement=statement))
    if not verdict:
        return None, "inverse"
    return (statement, frame, float(score), why), "ok"


def pick_target(judge, cands: list[dict], ledger: str,
                campaign: str, attempts: int = 4) -> dict | None:
    """Retrieval pick + admission. EVERY proposal round is recorded;
    only an admitted, class-mapped pick is returned (I8)."""
    deck = [Path(c["img"]) for c in cands]
    admitted = None
    for k in range(attempts):
        t0 = time.time()
        res, why_failed = _propose(judge, deck, ledger, k,
                                   salt=campaign)
        row = {"decision_id": uuid.uuid4().hex[:12],
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "kind": "chain_pick", "campaign": campaign,
               "attempt": k,
               "shortlist": [c["node"] for c in cands],
               "keyframes": [c["img"] for c in cands],
               "wall_s": round(time.time() - t0, 1),
               "admitted": False, "fail": None}
        if res is not None:
            statement, frame, score, why = res
            node = frame.parent.name
            cls = servo_class(statement)
            ok = cls in WIRED_CLASSES
            row.update({"pick_node": node, "target": statement,
                        "why": why, "bind_score": score,
                        "servo_class": cls, "admitted": ok,
                        "fail": None if ok else (
                            "channel_unwired" if cls is not None
                            else "no_servo_class")})
        else:
            row["fail"] = why_failed
        append_jsonl(DECISIONS, [row])
        if row["admitted"]:
            admitted = row
            break
    return admitted


def link_outcome(decision_id: str, boot_id: str, outcome: dict):
    append_jsonl(OUTCOMES, [{
        "decision_id": decision_id, "boot_id": boot_id,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **outcome}])


class MenuPolicy:
    """Deterministic Director-owned menu escape (§5.6 UI prior, made
    owned and audited). Defect lineage, recorded 2026-08-08: v1's
    rotating nudges pinned the cursor in corners; v2/v3's own logs
    (control array vs keyframes) measured the REAL mechanics — the
    hand cursor is free-moving, PERSISTS on release, is edge-
    bounded, and full deflection crosses the screen in well under 20
    ticks, so v3's 12-tick click-holds rammed it into the top edge
    above the clickable grid. v4: per cycle, tap START (title ->
    UI), PIN the cursor into the top-left corner (NW full 12 ticks —
    edge-bounded, position known), walk it back down-right a SHORT
    cycling k = 1 + (cyc % 6) ticks (sweeping the unknown cursor
    speed), release (persists), click A, dwell. Self-verified per
    press by the feature gap; episode outcome goes to the decision
    record. Zero VLM (I10); generic UI mechanics, no game object
    named."""

    TAP = 3
    D1 = 15            # dwell after START
    PIN = 12           # NW full: corner-pin (edge-bounded)
    SETTLE = 2         # release; cursor persists
    D2 = 25            # dwell after the click
    N_SWEEP = 6

    def __init__(self):
        self.i = 0
        self.cyc = 0
        self.phase = 0
        self.presses = 0
        self.verified = 0

    def _k(self) -> int:
        return 1 + (self.cyc % self.N_SWEEP)

    def action(self) -> tuple[int, bool, bool]:
        """-> (stick_index, press_a, press_start) for this tick."""
        k = self._k()
        b_start = self.TAP
        b_d1 = b_start + self.D1
        b_pin = b_d1 + self.PIN
        b_sweep = b_pin + k
        b_settle = b_sweep + self.SETTLE
        b_a = b_settle + self.TAP
        b_end = b_a + self.D2
        p = self.phase
        self.phase += 1
        self.i += 1
        if self.phase >= b_end:
            self.phase = 0
            self.cyc += 1
        if p < b_start:
            return 0, False, True                 # START tap
        if p < b_d1:
            return 0, False, False
        if p < b_pin:
            return 1 + 3 * 3 + 2, False, False    # NW full: pin
        if p < b_sweep:
            return 1 + 7 * 3 + 2, False, False    # SE full: k ticks
        if p < b_settle:
            return 0, False, False
        if p < b_a:
            return 0, True, False                 # A click
        return 0, False, False

    def press_boundary(self) -> bool:
        """True on the tick a press begins (for gap bookkeeping)."""
        p = self.phase - 1
        k = self._k()
        return p == 0 or \
            p == self.TAP + self.D1 + self.PIN + k + self.SETTLE

    def row(self, boot_id: str, campaign: str, exit_tick: int | None,
            fallback: bool) -> dict:
        return {"decision_id": uuid.uuid4().hex[:12],
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "kind": "menu_policy", "campaign": campaign,
                "boot_id": boot_id, "presses": self.presses,
                "verified_changes": self.verified,
                "menu_exit_tick": exit_tick,
                "fell_back_to_babble": fallback,
                "admitted": True}


def g2_stats() -> dict:
    """G2-DECISIONS bookkeeping from the append-only record."""
    rows = read_jsonl(DECISIONS)
    outs = read_jsonl(OUTCOMES)
    acted = {o["decision_id"] for o in outs}
    chain = [r for r in rows if r["kind"] == "chain_pick"]
    acted_chain = [r for r in chain if r["decision_id"] in acted]
    return {
        "n_chain_proposals": len(chain),
        "n_chain_admitted": sum(1 for r in chain if r["admitted"]),
        "n_acted_on": len(acted_chain),
        "n_acted_admitted": sum(1 for r in acted_chain
                                if r["admitted"]),
        "acted_bind_admitted_frac": (
            round(sum(1 for r in acted_chain if r["admitted"])
                  / len(acted_chain), 3) if acted_chain else None),
        "n_outcome_rows": len(outs),
        "n_menu_rows": sum(1 for r in rows
                           if r["kind"] == "menu_policy"),
    }


def replay() -> int:
    from harness import log
    from judge import Judge

    OUT.mkdir(parents=True, exist_ok=True)
    judge = Judge(OUT)
    cands = shortlist()
    log("director", f"replay shortlist: {[c['node'] for c in cands]}")
    picks = []
    for salt in range(3):
        d = pick_target(judge, cands, ledger="(fresh boot)",
                        campaign=f"replay{salt}")
        picks.append(d)
        log("director", f"pick[{salt}]: "
            + (f"{d['pick_node']} '{d['target'][:60]}' cls="
               f"{d['servo_class']} score={d['bind_score']}"
               if d else "NONE"))
    # rejection control: a nonsense statement must not bind
    nonsense = judge.bind(
        "The player is riding a bright purple submarine",
        [Path(c["img"]) for c in cands])
    n_admit = sum(1 for d in picks if d)
    report = {
        "module": "director-replay", "date": time.strftime("%Y-%m-%d"),
        "shortlist": [c["node"] for c in cands],
        "n_pick_rounds": 3, "n_admitted": n_admit,
        "picks": [{"node": d["pick_node"], "target": d["target"],
                   "servo_class": d["servo_class"],
                   "score": d["bind_score"]} if d else None
                  for d in picks],
        "nonsense_rejected": nonsense is None,
        "verdicts": {
            "ADMISSION": bool(n_admit >= 1),
            "REJECTION": bool(nonsense is None),
            "CLASS_MAPPED": bool(any(
                d and d["servo_class"] in WIRED_CLASSES
                for d in picks)),
        },
    }
    report["pass"] = all(report["verdicts"].values())
    (OUT / "director-replay.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    if "--keyframes" in sys.argv:
        raise SystemExit(mint_keyframes())
    if "--replay" in sys.argv:
        raise SystemExit(replay())
    print(__doc__)
    raise SystemExit(0)
