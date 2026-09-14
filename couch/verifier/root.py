EXPIRE_S = 60


class Root:
    def __init__(self, cfg_root, hz, hud, ledger):
        self.d1, self.d2 = (round(s * hz) for s in cfg_root["followup_reads_s"])
        self.n_reads, self.expire, self.hud, self.ledger = cfg_root["persist_reads"], EXPIRE_S * hz, hud, ledger
        self.pending, self.seen = [], set()
        self.verify_after, self.verify_latched = -1, False

    def verify(self, rows, node_at):
        out = []
        for r in rows:
            t, answer = int(r["after_t"]), int(r["answer"])
            if r["instance"] != -1 or t <= self.verify_after:
                continue
            self.verify_after = t
            if answer == 0:
                self.verify_latched = False
            elif answer == 1 and not self.verify_latched and t >= int(r["before_t"]) + self.d1:
                self.verify_latched = True
                node = node_at(t)
                row = self.ledger.root_event(t, -1, "root_verify", 0, 1, 1, node)
                out.append(dict(kind="root_event", t=t, node=node, confirmation=1, row=row))
        return out

    def register(self, t, slot, name, before, after, node, down=False, source=0):
        key = (int(slot), float(after), int(self.hud.epoch[slot]), down)
        if key in self.seen or any(p["key"] == key and p["source"] == source for p in self.pending):
            return
        self.pending.append(
            dict(
                key=key,
                t=t,
                slot=int(slot),
                name=name,
                before=before,
                after=after,
                node=node,
                reads={},
                down=down,
                source=source,
            )
        )

    def followups(self, rows, now, source, teacher_on):
        for r in rows:
            t = int(r["t"])
            if r["hud_changed"] != 2:
                continue
            for p in self.pending:
                eligible = p["source"] == source and (p["down"] or source == 0 or not teacher_on)
                if eligible and r["mask"][p["slot"]] and t > p["t"]:
                    p["reads"][t] = float(r["vals"][p["slot"]])
        out, keep = [], []
        for p in self.pending:
            bad = any((v > p["after"]) if p["down"] else (v < p["after"]) for v in p["reads"].values())
            if bad or now - p["t"] > self.expire or p["key"] in self.seen:
                continue
            ok = sorted(
                t for t in p["reads"] if (t >= p["t"] + self.d1 if p["source"] else t - p["t"] in (self.d1, self.d2))
            )
            if len(ok) < self.n_reads or ok[-1] < p["t"] + self.d2:
                keep.append(p)
                continue
            self.seen.add(p["key"])
            confirmation = 1 - p["source"]
            if p["down"]:
                self.ledger.life_lost(p["t"], p["node"], 0)
                out.append(dict(kind="life_lost", t=p["t"], node=p["node"], provisional=0, elem=p["slot"]))
                continue
            row = self.ledger.root_event(p["t"], p["slot"], p["name"], p["before"], p["after"], confirmation, p["node"])
            out.append(
                dict(
                    kind="root_event",
                    t=p["t"],
                    elem=p["slot"],
                    elem_name=p["name"],
                    value_before=p["before"],
                    value_after=p["after"],
                    confirmation=confirmation,
                    node=p["node"],
                    row=row,
                )
            )
        self.pending = keep
        return out
