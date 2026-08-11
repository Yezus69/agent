"""CONTRACT — atlas2: the ACCEPTED Phase-1 map substrate, live + load
paths (consolidated 2026-08-08 cleanup; the one home for everything
the wired stack reads from the map).

Provenance: Atlas2/Node2/Filter/Codec and the WIN/STRIDE constants
are the rebuild1b.py originals (escalation-accepted substrate,
docs/phase1b-report + phase1c L-SHADOW 99.0%); load_atlas2 and
graph_distances are the steering1c.py originals (map-bearing PASS
24.3°); localizer_nodes is the capture-replay utility (g1use_calib
original). Builders of those files: see git history; behavior here is
verbatim.

Inputs:  runs/phase1b/atlas2/{nodes.jsonl, sigs.npz, edges.jsonl},
         runs/phase1b/{rebuild-gates.json, place-head-v2.pt}.
Outputs: Atlas2 (view signatures + matching), Filter (Bayesian
         belief localizer; conf_post 0.8 / stay 0.6 are the recorded
         sweep picks), Codec (w20 window means), graph loaders.
Invariants: I1 (pixels-only live inputs), I3 (edges are evidence).
CAUTION (measured): atlas2 edge dt is claim-transition time (~10x
under physical travel) — topology-valid, NEVER a time currency.
Offline test: python -c "from atlas2 import load_all; load_all()"
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from goals import read_jsonl  # noqa: E402

P1B = REPO / "runs" / "phase1b"
P1C = REPO / "runs" / "phase1c"
A2 = P1B / "atlas2"
WIN = 20                 # codec window (the winning variant's w)
STRIDE = 5               # localization cadence, ticks
K_VIEWS = 6
OFF_LEAK = 0.03


class Codec:
    """Per-boot embedding streams + window-mean codes."""

    def __init__(self, emb: dict[str, np.ndarray]):
        self.emb = emb

    def code(self, boot: str, t: int) -> np.ndarray | None:
        e = self.emb[boot]
        if t < WIN:
            return None
        w = e[t - WIN + 1: t + 1].mean(axis=0)
        n = np.linalg.norm(w)
        return w / n if n > 1e-8 else None


class Node2:
    __slots__ = ("nid", "views", "raws", "visits", "pos_samples")

    def __init__(self, nid, view, raw):
        self.nid = nid
        self.views = [view]          # unit code vectors
        self.raws = [raw]            # raw pooled feat
        self.visits = 1
        self.pos_samples = []        # AUDIT ONLY (never read by logic)


class Atlas2:
    def __init__(self, theta_loc, theta_new, tau_soft):
        self.nodes: dict[str, Node2] = {}
        self.theta_loc = theta_loc
        self.theta_new = theta_new
        self.tau = tau_soft
        self._mat = None
        self._owners = []

    def _matrix(self):
        if self._mat is None:
            rows, owners = [], []
            for nid, n in self.nodes.items():
                for v in n.views:
                    rows.append(v)
                    owners.append(nid)
            self._mat = np.stack(rows) if rows else np.zeros((0, 1))
            self._owners = owners
        return self._mat, self._owners

    def match_all(self, code) -> dict[str, float]:
        mat, owners = self._matrix()
        if not len(mat):
            return {}
        sims = mat @ code
        best = {}
        for o, s in zip(owners, sims):
            if s > best.get(o, -1.0):
                best[o] = float(s)
        return best

    def mint(self, code, raw) -> str:
        nid = f"m{len(self.nodes):05d}"
        self.nodes[nid] = Node2(nid, code, raw)
        self._mat = None
        return nid

    def add_view(self, nid, code, raw):
        n = self.nodes[nid]
        sims = [float(v @ code) for v in n.views]
        bi = int(np.argmax(sims))
        if sims[bi] >= self.theta_loc:
            n.views[bi] = n.views[bi] * 0.85 + code * 0.15
            n.views[bi] /= np.linalg.norm(n.views[bi]) + 1e-8
            n.raws[bi] = n.raws[bi] * 0.85 + raw * 0.15
        elif len(n.views) < K_VIEWS:
            n.views.append(code)
            n.raws.append(raw)
            self._mat = None
        n.visits += 1


class Filter:
    """Belief over nodes + OFF; graph kernel optional."""

    def __init__(self, atlas: Atlas2, adj: dict | None = None,
                 stay: float = 0.90, conf_post: float = 0.5):
        self.atlas = atlas
        self.adj = adj or {}
        self.stay = stay
        self.conf_post = conf_post
        self.b: dict[str, float] = {"OFF": 1.0}

    def step(self, code) -> tuple[str | None, float]:
        a = self.atlas
        ids = list(a.nodes)
        nb = defaultdict(float)
        for s, p in self.b.items():
            if s == "OFF":
                nb["OFF"] += p * (1 - OFF_LEAK)
                if ids:
                    for n in ids:
                        nb[n] += p * OFF_LEAK / len(ids)
            else:
                nb[s] += p * self.stay
                nb["OFF"] += p * OFF_LEAK
                nbrs = self.adj.get(s, ())
                move = 1 - self.stay - OFF_LEAK
                if nbrs:
                    for m in nbrs:
                        nb[m] += p * move / len(nbrs)
                else:
                    nb["OFF"] += p * move
        sims = a.match_all(code)
        post = {}
        for s, p in nb.items():
            if p <= 1e-12:
                continue
            sim = sims.get(s, -1.0) if s != "OFF" else a.theta_loc
            post[s] = p * float(np.exp((sim - a.theta_loc) / a.tau))
        z = sum(post.values())
        self.b = {s: p / z for s, p in post.items()} if z > 0 \
            else {"OFF": 1.0}
        top = max(self.b, key=self.b.get)
        if top != "OFF" and self.b[top] >= self.conf_post:
            return top, self.b[top]
        return None, self.b.get("OFF", 0.0)


def load_atlas2(thresholds=None):
    """(atlas, edges, adj). thresholds default to the accepted
    rebuild-gates.json values."""
    if thresholds is None:
        th = json.loads(
            (P1B / "rebuild-gates.json").read_text())["thresholds"]
        thresholds = (th["theta_loc"], th["theta_new"], th["tau"])
    theta_loc, theta_new, tau = thresholds
    atlas = Atlas2(theta_loc, theta_new, tau)
    sigs = np.load(A2 / "sigs.npz")
    for key in sigs.files:
        if key.endswith("__raw"):
            continue
        views = np.atleast_2d(sigs[key].astype(np.float32))
        raws = np.atleast_2d(sigs[key + "__raw"].astype(np.float32))
        node = Node2(key, views[0], raws[0])
        node.views = list(views)
        node.raws = list(raws)
        atlas.nodes[key] = node
    edges = read_jsonl(A2 / "edges.jsonl")
    adj = defaultdict(set)
    for e in edges:
        adj[e["a"]].add(e["b"])
    return atlas, edges, adj


def graph_distances(edges, nodes):
    """(ids, idx, D, Hd) — D in claim-transition dt units (see
    CAUTION above), Hd hop counts; both Floyd-Warshall closed."""
    cost = defaultdict(list)
    for e in edges:
        if not e.get("portal") and e["dt"] <= 600:
            cost[(e["a"], e["b"])].append(e["dt"])
    ids = sorted(nodes)
    idx = {n: i for i, n in enumerate(ids)}
    n = len(ids)
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0.0)
    for (a, b), dts in cost.items():
        if a in idx and b in idx:
            m = float(np.median(dts))
            D[idx[a], idx[b]] = min(D[idx[a], idx[b]], m)
            D[idx[b], idx[a]] = min(D[idx[b], idx[a]], m)
    H = (np.isfinite(D) & (D > 0)).astype(np.int32)
    Hd = np.where(H > 0, 1.0, np.inf)
    np.fill_diagonal(Hd, 0.0)
    for k in range(n):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
        Hd = np.minimum(Hd, Hd[:, k:k + 1] + Hd[k:k + 1, :])
    return ids, idx, D, Hd


def localizer_nodes(boot: str, atlas, adj, model, device) -> dict:
    """{tick: node} confident claims — causal Filter replay over a
    capture boot's stored in-stream features (offline utility)."""
    import torch
    d = np.load(P1C / "capture" / f"cap-cap-{boot}.npz")
    x = np.concatenate(
        [d["feat"].astype(np.float32),
         d["featg"].astype(np.float32).reshape(len(d["feat"]), -1)],
        axis=1)
    with torch.no_grad():
        emb = []
        for j in range(0, len(x), 2048):
            emb.append(model(torch.tensor(
                x[j:j + 2048], device=device)).cpu().numpy())
    emb = np.concatenate(emb)
    filt = Filter(atlas, adj, stay=0.6, conf_post=0.8)
    claims = {}
    for t in range(WIN, len(emb), STRIDE):
        w = emb[t - WIN + 1: t + 1].mean(axis=0)
        n = np.linalg.norm(w)
        if n < 1e-8:
            continue
        node, _ = filt.step(w / n)
        if node is not None:
            claims[t] = node
    return claims


def load_all():
    """Smoke: load the substrate end to end."""
    atlas, edges, adj = load_atlas2()
    ids, idx, D, Hd = graph_distances(edges, atlas.nodes)
    assert len(atlas.nodes) == 87 and len(ids) == 87
    return atlas, edges, adj
