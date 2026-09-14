import numpy as np

from couch.configs import load
from couch.memory.replay import LEDGER_KIND, TABLES
from couch.memory.schemas import unit
from couch.student.goal_encoder import symlog

CFG = load("sm64")["ledger"]
NODE_REACHED, PLACE_TRANSITION, STATE_CHANGE = 1, 2, 3
KIND = {k: i for i, k in enumerate(LEDGER_KIND)}
TOKEN = "completion crossing root_event life_lost reset".split()
TOKEN_KINDS = {KIND[k] for k in TOKEN[:4]}
NAMES = [n for n, *_ in TABLES["ledger"]]
TYPE_EMB = {k: unit(np.random.default_rng(1000 + i).standard_normal(256)) for k, i in KIND.items()}
MIN10, MIN30 = 600, 1800
SYMLOG = [0, 1, 2, 3, 6, 13, 14]


def pad(ids):
    out = np.full(32, -1, np.int32)
    ids = [int(i) for i in ids][:32]
    out[: len(ids)] = ids
    return out


def row(kind, **kw):
    r = dict(t=0, kind=KIND[kind], instance=0, schema_id=-1, success=-1, confirmation=-1, soft=0, paid=1, provisional=0)
    r.update(
        node=-1, from_node=-1, to_node=-1, elem=-1, elem_name="", k=0, arg_node=-1, target_track=0, value_before=0.0
    )
    r.update(value_after=0.0, text="", e_g=np.zeros(256, np.float32), pre_region=pad(()))
    r.update(kw)
    return r


def args_of(r):
    args = (r["elem_name"] or None, r["k"] or None, r["arg_node"] if r["arg_node"] >= 0 else None)
    return args + (r["target_track"],) if r["success"] == STATE_CHANGE else args


def todict(r):
    d = {}
    for k in NAMES:
        v = r[k]
        d[k] = v.decode(errors="replace") if isinstance(v, bytes) else v.copy() if v.ndim else v.item()
    return d


class Ledger:
    def __init__(self, table, hz, desc=None):
        self.table, self.hz, self.desc = table, hz, desc or (lambda i: None)
        self.rows, self.cleared, self.n, self._ev = [], set(), 0, None
        self.names, self.hazards = {}, set()

    def sync(self):
        rows = self.table.rows
        for r in rows[self.n :]:
            self._ingest(todict(r))
        self.n = len(rows)

    def _ingest(self, r):
        self.rows.append(r)
        if r["kind"] == KIND["life_lost_cleared"]:
            self.cleared.add(r["t"])
        elif r["kind"] == KIND["place_name"]:
            self.names[r["node"]] = r["text"]
        elif r["kind"] == KIND["hazard_tag"]:
            self.hazards.add((r["node"], r["text"]))
        self._ev = None
        return r

    def _append(self, kind, **kw):
        r = row(kind, **kw)
        self.table.append(**{k: v.encode() if isinstance(v, str) else v for k, v in r.items()})
        self.n += 1
        return self._ingest(r)

    def _dropped(self, r):
        return r["kind"] == KIND["life_lost"] and r["provisional"] and r["t"] in self.cleared

    def completion(self, t, inst, schema_id, args, success, confirmation, soft, paid, node, text, e_g, pre_region=()):
        elem_name, k, arg_node = args[:3]
        return self._append(
            "completion",
            t=t,
            instance=inst,
            schema_id=schema_id,
            success=success,
            confirmation=confirmation,
            soft=int(soft),
            paid=int(paid and not soft),
            node=node,
            elem_name=elem_name or "",
            k=k or 0,
            arg_node=-1 if arg_node is None else int(arg_node),
            target_track=int(args[3]) if success == STATE_CHANGE and len(args) == 4 else 0,
            text=text,
            e_g=np.asarray(e_g, np.float32),
            pre_region=pad(pre_region),
        )

    def crossing(self, t, inst, from_node, to_node, pre_region):
        return self._append(
            "crossing",
            t=t,
            instance=inst,
            from_node=from_node,
            to_node=to_node,
            node=to_node,
            pre_region=pad(pre_region),
        )

    def root_event(self, t_inc, elem, elem_name, before, after, confirmation, node):
        return self._append(
            "root_event",
            t=t_inc,
            elem=elem,
            elem_name=elem_name,
            value_before=float(before),
            value_after=float(after),
            confirmation=confirmation,
            node=node,
        )

    def life_lost(self, t, node, provisional):
        return self._append("life_lost", t=t, node=node, provisional=int(provisional))

    def clear_life_lost(self, t):
        return self._append("life_lost_cleared", t=t)

    def reset(self, t, node):
        return self._append("reset", t=t, node=node)

    def nocontrol(self, t, node, start):
        return self._append("nocontrol_start" if start else "nocontrol_end", t=t, node=node)

    def hazard_tag(self, t, node, text):
        return self._append("hazard_tag", t=t, node=node, text=text)

    def place_name(self, t, node, text):
        return self._append("place_name", t=t, node=node, text=text)

    def narrative(self, t, narrative, topomap):
        for key in ("places", "hazards"):
            for fact in narrative.get(key) or []:
                node = fact.get("node")
                node = -1 if node is None else int(node)
                if node >= topomap.next_id or node < -1:
                    continue
                if key == "places":
                    name = fact.get("name")
                    if node < 0 or not name:
                        continue
                    if self.names.get(node) != name:
                        self.place_name(t, node, name)
                    topomap.names[node] = name
                else:
                    text = fact.get("text")
                    if not text:
                        continue
                    if (node, text) not in self.hazards:
                        self.hazard_tag(t, node, text)
                    if node >= 0:
                        topomap.flags[node] |= 4

    def events(self, kind=None, t_from=None, t_to=None):
        k = None if kind is None else KIND[kind]
        return [
            r
            for r in self.rows
            if (k is None or r["kind"] == k)
            and (t_from is None or r["t"] >= t_from)
            and (t_to is None or r["t"] <= t_to)
            and not self._dropped(r)
        ]

    def last(self, kind):
        return max((r["t"] for r in self.events(kind)), default=-1)

    def done(self):
        keys = ("schema_id", "t", "node", "soft", "success", "text", "instance")
        return [
            dict({k: r[k] for k in keys}, args=args_of(r), row=i)
            for i, r in enumerate(self.rows)
            if r["kind"] == KIND["completion"]
        ]

    def undone(self, d, cur, hops):
        if d["success"] == PLACE_TRANSITION:
            back = cur >= 0 and cur in self.rows[d["row"]]["pre_region"]
            return back or max(self.last("life_lost"), self.last("reset")) > d["t"]
        if d["success"] == NODE_REACHED:
            node = d["args"][2]
            h = -1 if node is None else hops(cur, node)
            return np.isfinite(h) and h >= CFG["node_reached_undone_min_hops"]
        return False

    def done_for_guards(self, cur, hops):
        return [dict(d, undone=self.undone(d, cur, hops)) for d in self.done()]

    def completions_since(self, schema_id, args, t_from):
        return sum(d["schema_id"] == schema_id and d["args"] == tuple(args) and d["t"] > t_from for d in self.done())

    def pre_region(self, node_history, t, window_ticks):
        h = np.asarray(node_history[max(0, t - window_ticks) : t]).tolist()[::-1]
        return pad(i for i in dict.fromkeys(h) if i >= 0)

    def _cache(self):
        if self._ev is None:
            ev = sorted(
                (r["t"], i) for i, r in enumerate(self.rows) if r["kind"] in TOKEN_KINDS and not self._dropped(r)
            )
            tok = np.zeros((len(ev) + 1, 520), np.float32)
            for j, (_, i) in enumerate(ev, 1):
                r, kind = self.rows[i], LEDGER_KIND[self.rows[i]["kind"]]
                tok[j, :256] = r["e_g"] if kind == "completion" else TYPE_EMB[kind]
                tok[j, 256 + TOKEN.index(kind)] = 1
                d = self.desc(r["node"]) if r["node"] >= 0 else None
                if d is not None:
                    tok[j, 262:518] = d
                tok[j, 519] = 1 - max(r["soft"], r["provisional"])
            self._ev = np.array([0, *(t for t, _ in ev)], np.int64), tok
        return self._ev

    def tokens_batch(self, ts):
        et, tok = self._cache()
        ts = np.asarray(ts, np.int64)
        idx = np.searchsorted(et[1:], ts, "left")[:, None] - np.arange(8)
        mask = idx >= 1
        idx = np.where(mask, idx, 0)
        out = tok[idx]
        out[..., 518] = np.where(mask, np.minimum((ts[:, None] - et[idx]) / (self.hz * MIN30), 2), 0)
        return out.astype(np.float16), mask.astype(np.uint8)

    def tokens(self, t):
        x, m = self.tokens_batch([t])
        return x[0], m[0]

    def flags(self, t, cur, m, attempts_stats, teacher_on, self_mode, nocontrol, shelved_count, births_per_min):
        hz, comp, roots = self.hz, self.events("completion", t_to=t), self.events("root_event", t_to=t)
        w10, w30 = t - MIN10 * hz, t - MIN30 * hz
        rnodes = {r["node"] for r in roots if r["node"] >= 0}
        hs = [h for h in (m.hops(cur, n) for n in rnodes) if h >= 0] if 0 <= cur < m.next_id else []
        lr, lc = max((r["t"] for r in roots), default=-1), max((r["t"] for r in comp), default=-1)
        f = np.array(
            [
                sum(r["t"] >= w10 and not r["soft"] and r["success"] != NODE_REACHED for r in comp),
                len(roots),
                sum(r["t"] >= w30 for r in roots),
                len(self.events("life_lost", w10, t)),
                int((m.merged_into[: m.next_id] == -1).sum()) / 1000,
                births_per_min,
                attempts_stats["recent"],
                attempts_stats["success_rate_last10"],
                teacher_on,
                self_mode,
                2 if lr < 0 else min((t - lr) / (hz * MIN30), 2),
                2 if lc < 0 else min((t - lc) / (hz * MIN10), 2),
                min(hs) / 10 if hs else 2,
                m.visits[cur] if 0 <= cur < m.next_id else 0,
                shelved_count,
                nocontrol,
            ],
            np.float32,
        )
        f[SYMLOG] = symlog(f[SYMLOG])
        return f
