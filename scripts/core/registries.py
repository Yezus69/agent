"""CONTRACT — PredicateRegistry v1 + EntityRegistry v1 (spec §4.5,
§17.9, §17.11; build step 1e).

Inputs:  entry dataclasses / plain rows; an optional DurableJournal
         path — every mutation is a durable event (§18.1), state is
         rebuilt by replay via .open(path).
Outputs: canonicalization surfaces the rest of the slice MUST use:
         canonical_atom() (predicates) and resolve() (entities).
         UNREGISTERED STRINGS ARE SCHEMA VIOLATIONS (§4.5) — both
         raise RegistryViolationError, never warn.
Invariants touched:
  I-F  — every entry carries machine-checkable provenance: elicitation
         {session_id, template_hash, frame_refs} | experiment
         {experiment_id} | builder {waiver_ref → the manifest's dated
         waiver list}. The §13.9 audit walks these chains.
  I10  — pure data + one journal file; no torch, no clients.
§4.5 mechanics:
  - mutex group IS a categorical belief field (one structure with
    §4.2): members must share arg_signature and scope; the belief
    field's absorbing states are the group's IRREVERSIBLE members
    (mutex_members()/absorbing_members() feed taskstate wiring).
  - persistence_class defaults BOOT_LOCAL; ONLY a §9 persistence
    experiment upgrades it, monotonically (BOOT_LOCAL →
    SAVE_PERSISTENT → IRREVERSIBLE), experiment_id recorded.
  - aliases: proposed with recorded evidence (vlm-compare |
    behavioral-coflip), merged only on that evidence, versioned, and
    REVERSIBLE — split() restores the absorbed entry; resolution
    follows merge redirects transitively.
  - negation_of is kept symmetric (backlink set at register).
Journal note: mutations apply in memory, then append the event; if the
append raises (JournalWriteError, §18.1 fail-loudly) memory is ahead
of disk by that one event and the campaign MUST abort — never continue
on a registry whose journal cannot persist.
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_registries.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core",):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from buckets import Atom, _SAFE as SAFE_ID  # noqa: E402
from options import DurableJournal, read_journal  # noqa: E402
from taskstate import SCOPES  # noqa: E402

SCHEMA_VERSION = 1

PERSISTENCE_CLASSES = ("BOOT_LOCAL", "SAVE_PERSISTENT", "IRREVERSIBLE")
ALIAS_EVIDENCE = ("vlm-compare", "behavioral-coflip")
ALIAS_STATUS = ("candidate", "accepted", "rejected")
FAMILY_STATUS = ("hypothesis", "split", "merged")
ARG_TYPES = ("str", "int")
PROVENANCE_SOURCES = ("elicitation", "builder", "experiment")
# producer link (S18 item 3; the perception_link precedent applied to
# predicates): a LIVE terminal may bind only a predicate whose entry
# names the gated instrument that PRODUCES its value. event_latch =
# the predicate becomes true when the named gated Eye event fires
# within the consuming stage (driver-owned latch).
PRODUCER_KINDS = ("event_latch",)
PRODUCER_EVENTS = ("DEATH", "TRANSITION", "STAR")


def check_producer(producer) -> dict:
    if not isinstance(producer, dict) \
            or producer.get("kind") not in PRODUCER_KINDS:
        raise RegistryViolationError(f"bad producer {producer!r}")
    if producer.get("event") not in PRODUCER_EVENTS:
        raise RegistryViolationError(
            f"producer event must be one of {PRODUCER_EVENTS}")
    for k in ("instrument", "gate_ref"):
        if not isinstance(producer.get(k), str) or not producer[k]:
            raise RegistryViolationError(f"producer needs {k}")
    return producer


class RegistryViolationError(ValueError):
    pass


def _safe(what: str, s) -> None:
    if not isinstance(s, str) or not SAFE_ID.match(s):
        raise RegistryViolationError(f"unsafe {what} {s!r}")


def check_provenance(prov) -> dict:
    """§13.9(b/c) machine-checkable chain, validated at mint time."""

    if not isinstance(prov, dict) or prov.get("source") \
            not in PROVENANCE_SOURCES:
        raise RegistryViolationError(f"bad provenance {prov!r}")
    need = {"elicitation": ("session_id", "template_hash", "frame_refs"),
            "builder": ("waiver_ref",),
            "experiment": ("experiment_id",)}[prov["source"]]
    for k in need:
        if not prov.get(k):
            raise RegistryViolationError(
                f"provenance source {prov['source']} needs {k}")
    if prov["source"] == "elicitation" and not isinstance(
            prov["frame_refs"], list):
        raise RegistryViolationError("frame_refs must be a list")
    return prov


def _row_io(cls):
    """goals.py-standard lossless wire methods, shared by both entries."""

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    def from_row(c, row: dict):
        return c(**{k: row.get(k) for k in c.__dataclass_fields__
                    if k in row})

    cls.to_row = to_row
    cls.from_row = classmethod(from_row)
    return cls


@_row_io
@dataclass
class PredicateEntry:
    """§17.9 row. status/merged_into implement the merge/split
    lifecycle the spec requires (reversible, versioned)."""

    predicate_id: str
    name: str
    arg_signature: list
    scope: str
    provenance: dict
    persistence_class: str = "BOOT_LOCAL"
    mutex_group: str | None = None
    negation_of: str | None = None
    producer: dict | None = None       # S18: gated-instrument link
    alias_candidates: list = field(default_factory=list)
    version: int = 1
    status: str = "live"
    merged_into: str | None = None
    history: list = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _safe("predicate_id", self.predicate_id)
        if not isinstance(self.name, str) or not self.name:
            raise RegistryViolationError("empty predicate name")
        if not isinstance(self.arg_signature, list) or any(
                t not in ARG_TYPES for t in self.arg_signature):
            raise RegistryViolationError(
                f"arg_signature must be from {ARG_TYPES}")
        if self.scope not in SCOPES:
            raise RegistryViolationError(f"bad scope {self.scope!r}")
        if self.persistence_class not in PERSISTENCE_CLASSES:
            raise RegistryViolationError(
                f"bad persistence_class {self.persistence_class!r}")
        if self.mutex_group is not None:
            _safe("mutex_group", self.mutex_group)
        if self.status not in ("live", "merged"):
            raise RegistryViolationError(f"bad status {self.status!r}")
        if self.producer is not None:
            check_producer(self.producer)
        check_provenance(self.provenance)
        for a in self.alias_candidates:
            if not isinstance(a, dict) \
                    or a.get("evidence") not in ALIAS_EVIDENCE \
                    or a.get("status") not in ALIAS_STATUS \
                    or not a.get("id"):
                raise RegistryViolationError(f"bad alias candidate {a!r}")


@_row_io
@dataclass
class EntityClassEntry:
    """§17.11 row. perception_link is None until a pointer prototype
    or detector class actually gates — absent, not guessed."""

    class_id: str
    provenance: dict
    elicited_aliases: list = field(default_factory=list)
    family_links: list = field(default_factory=list)
    perception_link: dict | None = None
    version: int = 1
    history: list = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _safe("class_id", self.class_id)
        check_provenance(self.provenance)
        for a in self.elicited_aliases:
            if not isinstance(a, dict) or not a.get("name") \
                    or not a.get("source") \
                    or a.get("status") not in ALIAS_STATUS:
                raise RegistryViolationError(f"bad alias {a!r}")
        for fl in self.family_links:
            if not isinstance(fl, dict) or not fl.get("family_id") \
                    or fl.get("status") not in FAMILY_STATUS \
                    or not isinstance(fl.get("version"), int):
                raise RegistryViolationError(f"bad family link {fl!r}")
        if self.perception_link is not None:
            keys = set(self.perception_link)
            if len(keys) != 1 or not keys <= {"pointer_prototype_id",
                                              "detector_class"} \
                    or not next(iter(self.perception_link.values())):
                raise RegistryViolationError(
                    f"perception_link needs exactly one of "
                    f"pointer_prototype_id|detector_class, got "
                    f"{self.perception_link!r}")


class _JournalBacked:
    def __init__(self, journal: DurableJournal | None = None) -> None:
        self._journal = journal

    def _record(self, op: str, payload: dict) -> None:
        if self._journal is not None:
            self._journal.append({"op": op, "payload": payload})

    def close(self) -> None:
        if self._journal is not None:
            self._journal.close()
            self._journal = None

    @classmethod
    def open(cls, path, **journal_kw):
        rows, _ = read_journal(path)
        reg = cls()
        for rec in rows:
            reg._apply(rec["op"], rec["payload"])
        reg._journal = DurableJournal(path, **journal_kw)
        return reg

    @classmethod
    def replay(cls, path):
        """READ-ONLY replay (S18 audit r1 finding 1): rebuild state
        from the journal WITHOUT attaching a writer — no file is
        opened for append, so read-only consumers (acceptance
        scripts, auditors, replay drivers) never touch the tree.
        Mutations on a replayed registry raise nothing but are
        NEVER persisted — callers that mean to write use open()."""
        rows, _ = read_journal(path)
        reg = cls()
        for rec in rows:
            reg._apply(rec["op"], rec["payload"])
        return reg


class PredicateRegistry(_JournalBacked):
    """§4.5 canonicalization + alias/merge/split + persistence law."""

    def __init__(self, journal: DurableJournal | None = None) -> None:
        super().__init__(journal)
        self._entries: dict = {}
        self._by_name: dict = {}

    # -- resolution ----------------------------------------------------
    def resolve(self, name_or_id: str) -> str:
        pid = self._by_name.get(name_or_id, name_or_id)
        seen = set()
        while pid in self._entries:
            e = self._entries[pid]
            if e.status != "merged":
                return pid
            if pid in seen:
                raise RegistryViolationError(f"redirect cycle at {pid}")
            seen.add(pid)
            pid = e.merged_into
        raise RegistryViolationError(
            f"unregistered predicate {name_or_id!r} (schema violation)")

    def entry(self, name_or_id: str) -> PredicateEntry:
        return self._entries[self.resolve(name_or_id)]

    def canonical_atom(self, name_or_id: str, comparator: str,
                       args=(), literal=None) -> Atom:
        """The §4.5 ingestion gate: surface name -> canonical Atom,
        argument signature enforced."""

        e = self.entry(name_or_id)
        sig = e.arg_signature
        if len(args) != len(sig):
            raise RegistryViolationError(
                f"{e.predicate_id}: {len(args)} args, signature wants "
                f"{len(sig)}")
        for a, t in zip(args, sig):
            ok = (t == "int" and isinstance(a, int)
                  and not isinstance(a, bool)) \
                or (t == "str" and isinstance(a, str))
            if not ok:
                raise RegistryViolationError(
                    f"{e.predicate_id}: arg {a!r} does not match "
                    f"signature slot {t}")
        return Atom(name=e.predicate_id, comparator=comparator,
                    args=list(args), literal=literal)

    # -- mutations (apply, then journal) --------------------------------
    def register(self, entry: PredicateEntry) -> str:
        row = entry.to_row()
        self._do_register(row)
        self._record("pred.register", row)
        return entry.predicate_id

    def propose_alias(self, a: str, b: str, evidence: str) -> None:
        payload = {"a": self.resolve(a), "b": self.resolve(b),
                   "evidence": evidence}
        self._do_alias(payload)
        self._record("pred.alias", payload)

    def reject_alias(self, a: str, b: str) -> None:
        payload = {"a": self.resolve(a), "b": self.resolve(b)}
        self._do_alias_status(dict(payload, status="rejected"))
        self._record("pred.alias_status",
                     dict(payload, status="rejected"))

    def merge(self, keep: str, absorb: str) -> None:
        payload = {"keep": self.resolve(keep),
                   "absorb": self.resolve(absorb)}
        self._do_merge(payload)
        self._record("pred.merge", payload)

    def split(self, absorbed_id: str) -> None:
        payload = {"absorbed": absorbed_id}
        self._do_split(payload)
        self._record("pred.split", payload)

    def upgrade_persistence(self, name_or_id: str, new_class: str,
                            experiment_id: str) -> None:
        payload = {"id": self.resolve(name_or_id), "to": new_class,
                   "experiment_id": experiment_id}
        self._do_persistence(payload)
        self._record("pred.persistence", payload)

    def set_producer(self, name_or_id: str, producer: dict) -> None:
        """Link the gated instrument that PRODUCES this predicate's
        value (S18 item 3; set_perception_link precedent). An
        existing DIFFERENT producer refuses — re-linking is a
        construct change, version the predicate instead."""
        payload = {"id": self.resolve(name_or_id),
                   "producer": producer}
        self._do_producer(payload)
        self._record("pred.producer", payload)

    # -- views -----------------------------------------------------------
    def mutex_members(self, group: str) -> list:
        return sorted(pid for pid, e in self._entries.items()
                      if e.mutex_group == group and e.status == "live")

    def absorbing_members(self, group: str) -> list:
        return [pid for pid in self.mutex_members(group)
                if self._entries[pid].persistence_class == "IRREVERSIBLE"]

    def to_rows(self) -> list:
        return [self._entries[k].to_row() for k in sorted(self._entries)]

    # -- internal mutators (shared with replay) ---------------------------
    def _apply(self, op: str, payload: dict) -> None:
        {"pred.register": self._do_register,
         "pred.alias": self._do_alias,
         "pred.alias_status": self._do_alias_status,
         "pred.merge": self._do_merge,
         "pred.split": self._do_split,
         "pred.persistence": self._do_persistence,
         "pred.producer": self._do_producer}[op](payload)

    def _do_register(self, row: dict) -> None:
        e = PredicateEntry.from_row(row)
        if e.predicate_id in self._entries:
            raise RegistryViolationError(f"duplicate id {e.predicate_id}")
        if e.name in self._by_name:
            raise RegistryViolationError(f"duplicate name {e.name!r}")
        if e.mutex_group is not None:
            for pid in self.mutex_members(e.mutex_group):
                other = self._entries[pid]
                if other.arg_signature != e.arg_signature \
                        or other.scope != e.scope:
                    raise RegistryViolationError(
                        f"mutex group {e.mutex_group}: members must "
                        "share arg_signature and scope (one belief "
                        "field, §4.5)")
        if e.negation_of is not None:
            neg = self._entries.get(e.negation_of)
            if neg is None:
                raise RegistryViolationError(
                    f"negation_of unknown id {e.negation_of}")
            if neg.negation_of not in (None, e.predicate_id):
                raise RegistryViolationError(
                    f"{neg.predicate_id} already negates "
                    f"{neg.negation_of}")
            neg.negation_of = e.predicate_id     # symmetric backlink
        self._entries[e.predicate_id] = e
        self._by_name[e.name] = e.predicate_id

    def _find_candidate(self, a: str, b: str):
        for src, dst in ((a, b), (b, a)):
            for cand in self._entries[src].alias_candidates:
                if cand["id"] == dst:
                    return cand
        return None

    def _do_alias(self, p: dict) -> None:
        a, b, ev = p["a"], p["b"], p["evidence"]
        if ev not in ALIAS_EVIDENCE:
            raise RegistryViolationError(f"bad alias evidence {ev!r}")
        if a == b:
            raise RegistryViolationError("self-alias")
        if self._find_candidate(a, b) is None:
            self._entries[a].alias_candidates.append(
                {"id": b, "evidence": ev, "status": "candidate"})

    def _do_alias_status(self, p: dict) -> None:
        cand = self._find_candidate(p["a"], p["b"])
        if cand is None:
            raise RegistryViolationError("no such alias candidate")
        cand["status"] = p["status"]

    def _do_merge(self, p: dict) -> None:
        keep, absorb = p["keep"], p["absorb"]
        if keep == absorb:
            raise RegistryViolationError("cannot merge an id into itself")
        ek, ea = self._entries[keep], self._entries[absorb]
        cand = self._find_candidate(keep, absorb)
        if cand is None:
            raise RegistryViolationError(
                "merge requires a recorded alias candidate (§4.5 "
                "evidence rule)")
        if ea.arg_signature != ek.arg_signature:
            raise RegistryViolationError("cannot merge different "
                                         "arg signatures")
        if ea.mutex_group is not None or ek.mutex_group is not None:
            raise RegistryViolationError(
                "merging mutex-group members restructures a belief "
                "field — not a v1 operation (ledger D10)")
        if ea.negation_of is not None:
            raise RegistryViolationError(
                "absorbed entry carries a negation link — not a v1 "
                "merge (ledger D10)")
        cand["status"] = "accepted"
        ea.status, ea.merged_into = "merged", keep
        ea.version += 1
        ek.version += 1
        ea.history.append({"op": "merged_into", "other": keep,
                           "version": ea.version})
        ek.history.append({"op": "absorbed", "other": absorb,
                           "version": ek.version})

    def _do_split(self, p: dict) -> None:
        e = self._entries.get(p["absorbed"])
        if e is None or e.status != "merged":
            raise RegistryViolationError(
                f"split target {p['absorbed']!r} is not a merged entry")
        cand = self._find_candidate(e.merged_into, e.predicate_id)
        if cand is not None:
            cand["status"] = "rejected"     # the evidence did not hold
        e.status, e.merged_into = "live", None
        e.version += 1
        e.history.append({"op": "split", "version": e.version})

    def _do_persistence(self, p: dict) -> None:
        e = self._entries[p["id"]]
        if p["to"] not in PERSISTENCE_CLASSES:
            raise RegistryViolationError(f"bad class {p['to']!r}")
        if not p.get("experiment_id"):
            raise RegistryViolationError(
                "persistence upgrades require a §9 experiment_id")
        if PERSISTENCE_CLASSES.index(p["to"]) <= \
                PERSISTENCE_CLASSES.index(e.persistence_class):
            raise RegistryViolationError(
                f"persistence changes are monotonic upgrades only "
                f"({e.persistence_class} -> {p['to']})")
        e.persistence_class = p["to"]
        e.version += 1
        e.history.append({"op": "persistence", "to": p["to"],
                          "experiment_id": p["experiment_id"],
                          "version": e.version})

    def _do_producer(self, p: dict) -> None:
        e = self._entries[p["id"]]
        prod = check_producer(p["producer"])
        if e.producer is not None and e.producer != prod:
            raise RegistryViolationError(
                f"{e.predicate_id} already carries a different "
                f"producer — re-linking is a construct change; "
                f"version the predicate, never re-point")
        if e.producer == prod:
            return                       # idempotent
        e.producer = dict(prod)
        e.version += 1
        e.history.append({"op": "producer", "producer": dict(prod),
                          "version": e.version})


class EntityRegistry(_JournalBacked):
    """§17.11 canonical entity classes; the §4.5 rule applied to
    entities: unregistered class strings are schema violations."""

    def __init__(self, journal: DurableJournal | None = None) -> None:
        super().__init__(journal)
        self._classes: dict = {}
        self._by_alias: dict = {}       # accepted alias name -> class_id

    def resolve(self, name_or_id: str) -> str:
        if name_or_id in self._classes:
            return name_or_id
        if name_or_id in self._by_alias:
            return self._by_alias[name_or_id]
        raise RegistryViolationError(
            f"unregistered entity class {name_or_id!r} (schema "
            "violation)")

    def entry(self, name_or_id: str) -> EntityClassEntry:
        return self._classes[self.resolve(name_or_id)]

    def register_class(self, entry: EntityClassEntry) -> str:
        row = entry.to_row()
        self._do_register(row)
        self._record("ent.register", row)
        return entry.class_id

    def add_alias(self, class_id: str, name: str, source: str,
                  status: str = "candidate") -> None:
        payload = {"class_id": self.resolve(class_id), "name": name,
                   "source": source, "status": status}
        self._do_alias(payload)
        self._record("ent.alias", payload)

    def set_alias_status(self, class_id: str, name: str,
                         status: str) -> None:
        payload = {"class_id": self.resolve(class_id), "name": name,
                   "status": status}
        self._do_alias_status(payload)
        self._record("ent.alias_status", payload)

    def link_family(self, class_id: str, family_id: str,
                    status: str) -> None:
        payload = {"class_id": self.resolve(class_id),
                   "family_id": family_id, "status": status}
        self._do_family(payload)
        self._record("ent.family", payload)

    def set_perception_link(self, class_id: str, link: dict) -> None:
        payload = {"class_id": self.resolve(class_id), "link": link}
        self._do_plink(payload)
        self._record("ent.plink", payload)

    def to_rows(self) -> list:
        return [self._classes[k].to_row() for k in sorted(self._classes)]

    # -- internal mutators (shared with replay) ---------------------------
    def _apply(self, op: str, payload: dict) -> None:
        {"ent.register": self._do_register,
         "ent.alias": self._do_alias,
         "ent.alias_status": self._do_alias_status,
         "ent.family": self._do_family,
         "ent.plink": self._do_plink}[op](payload)

    def _claim_alias(self, name: str, class_id: str) -> None:
        owner = self._by_alias.get(name)
        if owner is not None and owner != class_id:
            raise RegistryViolationError(
                f"alias {name!r} already resolves to {owner}")
        self._by_alias[name] = class_id

    def _do_register(self, row: dict) -> None:
        e = EntityClassEntry.from_row(row)
        if e.class_id in self._classes:
            raise RegistryViolationError(f"duplicate class {e.class_id}")
        for a in e.elicited_aliases:
            if a["status"] == "accepted":
                self._claim_alias(a["name"], e.class_id)
        self._classes[e.class_id] = e

    def _do_alias(self, p: dict) -> None:
        if p["status"] not in ALIAS_STATUS:
            raise RegistryViolationError(f"bad status {p['status']!r}")
        if not p.get("name") or not p.get("source"):
            raise RegistryViolationError("alias needs name + source")
        e = self._classes[p["class_id"]]
        if any(a["name"] == p["name"] for a in e.elicited_aliases):
            raise RegistryViolationError(
                f"alias {p['name']!r} already listed on {e.class_id}")
        if p["status"] == "accepted":
            self._claim_alias(p["name"], e.class_id)
        e.elicited_aliases.append({"name": p["name"],
                                   "source": p["source"],
                                   "status": p["status"]})

    def _do_alias_status(self, p: dict) -> None:
        e = self._classes[p["class_id"]]
        if p["status"] not in ALIAS_STATUS:
            raise RegistryViolationError(f"bad status {p['status']!r}")
        for a in e.elicited_aliases:
            if a["name"] == p["name"]:
                if p["status"] == "accepted":
                    self._claim_alias(a["name"], e.class_id)
                elif self._by_alias.get(a["name"]) == e.class_id:
                    del self._by_alias[a["name"]]
                a["status"] = p["status"]
                return
        raise RegistryViolationError(f"no alias {p['name']!r} on "
                                     f"{e.class_id}")

    def _do_family(self, p: dict) -> None:
        if p["status"] not in FAMILY_STATUS:
            raise RegistryViolationError(f"bad family status "
                                         f"{p['status']!r}")
        _safe("family_id", p["family_id"])
        e = self._classes[p["class_id"]]
        e.version += 1
        for fl in e.family_links:
            if fl["family_id"] == p["family_id"]:
                fl["status"], fl["version"] = p["status"], e.version
                return
        e.family_links.append({"family_id": p["family_id"],
                               "status": p["status"],
                               "version": e.version})

    def _do_plink(self, p: dict) -> None:
        e = self._classes[p["class_id"]]
        probe = EntityClassEntry(
            class_id=e.class_id, provenance=e.provenance,
            perception_link=p["link"])       # reuse entry validation
        e.perception_link = probe.perception_link
        e.version += 1
        e.history.append({"op": "perception_link", "link": p["link"],
                          "version": e.version})
