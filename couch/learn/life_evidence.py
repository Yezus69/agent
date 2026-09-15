import hashlib
import json
import threading
from pathlib import Path

import numpy as np

from couch.memory.replay import LEDGER_KIND, TABLES, Replay, Table
from couch.teacher.guards import OUTCOME


def flags(values, ticks, deaths, hz):
    out = values.copy()
    count = np.searchsorted(deaths, ticks, side="right") - np.searchsorted(deaths, ticks - 600 * hz, side="left")
    out[..., 3] = np.log1p(count)
    return out


class SourceEvidence:
    def __init__(self, run, cfg, closed=False, replay=None):
        self.run, self.cfg, self.closed = Path(run), cfg, closed
        self.enabled = cfg["learn"].get("independent_life_evidence", False)
        self.tables, self.schemas, self.offset = {}, {}, 0
        self.comparisons, self.image_hashes, self.replay = {}, {}, replay
        self.log_hash, self.key, self.current = hashlib.sha256(), None, None
        self.lock = threading.Lock()

    def rows(self, name):
        if name not in self.tables and (self.run / "replay" / f"{name}_layout.json").exists():
            self.tables[name] = Table.open(self.run / "replay", name, "r")
        return self.tables[name].rows.copy() if name in self.tables else np.zeros(0, np.dtype(TABLES[name]))

    def read_schemas(self):
        path = self.run / "teacher.log"
        if not path.exists():
            return
        with path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                self.log_hash.update(line)
                if not any(kind in line for kind in (b'"HUD_SCHEMA"', b'"hud_source"')):
                    continue
                try:
                    row = json.loads(line)
                    if not row["ok"] or row.get("aborted") or row.get("verdict"):
                        continue
                    answer = json.loads(row["result"])
                    if row["kind"] == "HUD_SCHEMA":
                        self.schemas[int(row["tag"]["t"])] = answer["elements"]
                    elif row["kind"] in ("HUD_READ", "HUD_FOLLOWUP"):
                        source = row["hud_source"]
                        key = (
                            int(source["schema_t"]),
                            int(source["after_t"]),
                            int(source["query_t"]),
                            int(source.get("slot", -1)),
                        )
                        self.comparisons[key] = dict(source, answer=answer, kind=row["kind"])
                except (ValueError, KeyError, TypeError):
                    continue

    def paired(self, before, after, schema, query_t, labels, slot, followup=False):
        strict = any(key[0] == schema and key[2] <= query_t for key in self.comparisons)
        record = self.comparisons.get(
            (schema, after, query_t, slot), self.comparisons.get((schema, after, query_t, -1))
        )
        if not strict:
            return True
        if record is None or record["before_t"] != before:
            return False
        if record.get("slot", slot) != slot:
            return False
        if record["kind"] != ("HUD_FOLLOWUP" if followup else "HUD_READ"):
            return False
        answer = record["answer"]
        if not answer.get("changed"):
            return False
        for name, tick in (("before", before), ("after", after)):
            matching = labels[
                (labels["schema_t"] == schema)
                & (labels["query_t"] == query_t)
                & (labels["t"] == tick)
                & (labels["mask"][:, slot] > 0)
            ]
            if not len(matching) or answer.get(name) is None or not np.all(matching["vals"][:, slot] == answer[name]):
                return False
            if tick not in self.image_hashes:
                if self.replay is None:
                    self.replay = Replay.open(self.run / "replay", "r")
                if not 0 <= tick < len(self.replay):
                    return False
                self.image_hashes[tick] = hashlib.sha256(self.replay.jpeg(tick)).hexdigest()
            if self.image_hashes[tick] != record.get(f"{name}_sha256"):
                return False
        return True

    def proof(self, tick, labels, raw):
        hz = self.cfg["runtime"]["tick_hz"]
        offsets = [round(v * hz) for v in self.cfg["ledger"]["root"]["followup_reads_s"]]
        if "schema_t" not in labels.dtype.names:
            return None
        for schema, elements in self.schemas.items():
            for slot, element in enumerate(elements[:8]):
                if not element.get("lives") or element.get("type") != "counter":
                    continue
                ids = np.flatnonzero((labels["schema_t"] == schema) & (labels["mask"][:, slot] > 0))
                after = ids[labels["t"][ids] == tick]
                for a in map(int, after[::-1]):
                    before = ids[
                        (labels["t"][ids] < tick)
                        & (labels["t"][ids] >= schema)
                        & (labels["query_t"][ids] == labels[a]["query_t"])
                    ]
                    if not len(before):
                        continue
                    b = int(before[-1])
                    start = int(labels[b]["t"])
                    resets = raw["t"][raw["kind"] == LEDGER_KIND.index("reset")]
                    if np.any((resets >= start) & (resets <= tick + max(offsets))):
                        continue
                    if any(start < epoch <= tick + max(offsets) for epoch in self.schemas):
                        continue
                    if not self.paired(start, tick, schema, int(labels[a]["query_t"]), labels, slot):
                        continue
                    low = float(labels[a]["vals"][slot])
                    if not np.isfinite(low) or low < 0 or not labels[b]["vals"][slot] > low:
                        continue
                    if any(not np.isfinite(labels[i]["vals"][slot]) or labels[i]["vals"][slot] != low for i in after):
                        continue
                    following = ids[(labels["hud_changed"][ids] == 2) & (labels["t"][ids] > tick)]
                    following = following[labels["t"][following] <= tick + max(offsets)]
                    if any(
                        labels[i]["vals"][slot] > low or not np.isfinite(labels[i]["vals"][slot]) for i in following
                    ):
                        continue
                    followups = [following[labels["t"][following] == tick + offset] for offset in offsets]
                    if any(not len(indices) for indices in followups):
                        continue
                    valid = True
                    for indices in followups:
                        index = int(indices[-1])
                        query = int(labels[index]["query_t"])
                        paired = ids[(labels["query_t"][ids] == query) & (labels["t"][ids] < labels[index]["t"])]
                        if any(key[0] == schema and key[2] <= query for key in self.comparisons):
                            valid &= bool(len(paired)) and self.paired(
                                int(labels[paired[-1]]["t"]) if len(paired) else -1,
                                int(labels[index]["t"]),
                                schema,
                                query,
                                labels,
                                slot,
                                True,
                            )
                    if not valid:
                        continue
                    if (
                        len({int(labels[i]["t"]) for indices in followups for i in indices})
                        < self.cfg["ledger"]["root"]["persist_reads"]
                    ):
                        continue
                    return dict(
                        schema_t=schema,
                        slot=slot,
                        name=element["name"],
                        before_row=b,
                        after_row=a,
                        followup_rows=[int(indices[-1]) for indices in followups],
                        before=float(labels[b]["vals"][slot]),
                        after=low,
                        comparison=self.comparisons.get(
                            (schema, tick, int(labels[a]["query_t"]), slot),
                            self.comparisons.get((schema, tick, int(labels[a]["query_t"]), -1)),
                        ),
                    )
        return None

    def refresh(self):
        with self.lock:
            if self.closed and self.current is not None:
                return self.current
            if self.enabled:
                self.read_schemas()
            raw, labels, attempts = (self.rows(name) for name in ("ledger", "hud_labels", "attempts"))
            hashes = [hashlib.sha256(rows.tobytes()).hexdigest() for rows in (raw, labels, attempts)]
            key = (*hashes, self.offset)
            if key == self.key:
                return self.current
            death = raw["kind"] == LEDGER_KIND.index("life_lost")
            cleared = raw["t"][raw["kind"] == LEDGER_KIND.index("life_lost_cleared")]
            keep, unknown, records = np.ones(len(raw), bool), [], []
            for index in np.flatnonzero(death):
                row, tick = raw[index], int(raw[index]["t"])
                proof = self.proof(tick, labels, raw) if self.enabled else None
                dropped = bool(row["provisional"] and tick in cleared)
                keep[index] = proof is not None and not dropped if self.enabled else True
                if not keep[index]:
                    unknown.append(tick)
                records.append(
                    dict(row=int(index), t=tick, status="admitted" if keep[index] else "uncorroborated", proof=proof)
                )
            ledger = raw[keep].copy()
            if self.enabled:
                ledger["provisional"][ledger["kind"] == LEDGER_KIND.index("life_lost")] = 0
            deaths = np.sort(ledger["t"][ledger["kind"] == LEDGER_KIND.index("life_lost")])
            unknown = np.setdiff1d(unknown, deaths)
            affected = (attempts["outcome"] == OUTCOME.index("death")) & np.isin(attempts["t_end"], unknown)
            manager = attempts[~affected].copy()
            if self.enabled:
                for end in ("start", "end"):
                    manager[f"ledger_flags_{end}"] = flags(
                        manager[f"ledger_flags_{end}"], manager[f"t_{end}"], deaths, self.cfg["runtime"]["tick_hz"]
                    )
            for rows in (ledger, unknown, deaths, manager):
                rows.flags.writeable = False
            self.key = key
            self.current = dict(
                ledger=ledger,
                unknown=unknown,
                deaths=deaths,
                attempts=manager,
                enabled=self.enabled,
                meta=dict(
                    independent=self.enabled,
                    records=records,
                    original_ledger_sha256=hashes[0],
                    hud_labels_sha256=hashes[1],
                    teacher_log_sha256=self.log_hash.hexdigest(),
                    admitted_ledger_sha256=hashlib.sha256(ledger.tobytes()).hexdigest(),
                    excluded_manager_instances=attempts["instance"][affected].tolist(),
                ),
            )
            return self.current
