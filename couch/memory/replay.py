import json
from pathlib import Path

import numpy as np

FORMAT = 2
SCRIPTED_SOURCE = ["none", "probe", "macro", "servo", "injected", "mixed"]

GOAL = np.dtype(
    [
        ("encoder_inputs", "f2", (945,)),
        ("issued_t", "i8"),
        ("ttl_s", "f4"),
        ("source", "u1"),
        ("family", "u1"),
        ("type", "u1"),
        ("target_node", "i4"),
        ("hops_at_start", "i2"),
        ("valid", "u1"),
    ]
)


def fields(P, S, L):
    return {
        "t": ("i8", ()),
        "capture_ns": ("i8", ()),
        "F": ("f2", (P, 128)),
        "c": ("f2", (192,)),
        "desc": ("f2", (256,)),
        "hud_feat": ("f2", (8, 128)),
        "hud_mask": ("u1", (8,)),
        "hud_vals": ("f4", (8,)),
        "hud_val_mask": ("u1", (8,)),
        "hud_source": ("u1", (8,)),
        "tgt_feat": ("f2", (6, 128)),
        "tgt_mask": ("u1", (6,)),
        "tfeats": ("f4", (6, 8)),
        "rgb_prior": ("f4", (8,)),
        "rgb_prior_active": ("u1", ()),
        "a": ("i2", (S,)),
        "a_exposure": ("i2", (S,)),
        "ambiguous": ("u1", ()),
        "mu_logprob": ("f4", (S,)),
        "logits": ("f2", (L,)),
        "flags": ("f2", (32,)),
        "scripted": ("u1", ()),
        "scripted_source": ("u1", ()),
        "motor_trial": ("u1", ()),
        "override_mask": ("u1", (S,)),
        "pause_mask": ("u1", (S,)),
        "lag": ("u1", ()),
        "nocontrol": ("u1", ()),
        "pre_pca": ("u1", ()),
        "goal_instance_id": ("i4", ()),
        "node_id": ("i4", ()),
        "view_idx": ("i1", ()),
        "new_node": ("u1", ()),
        "visits": ("i4", ()),
        "planner_ids": ("i4", (32,)),
        "planner_feats": ("f2", (32, 6)),
        "planner_adj": ("u1", (32, 32)),
        "target_source": ("u1", ()),
        "cmd_id": ("i4", ()),
        "ledger_flags": ("f4", (16,)),
        "psi": ("f4", ()),
        "ms": ("f4", ()),
    }


class Replay:
    def __init__(self, root, P, S, L, capacity, mode="w"):
        self.root, self.mode, self.capacity = Path(root), mode, capacity
        hdr = {"format": FORMAT, "P": P, "S": S, "L": L, "capacity": capacity}
        if mode == "w":
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "header.json").write_text(json.dumps(hdr))
            (self.root / "n.bin").write_bytes(np.zeros(1, np.int64).tobytes())
            self.nf = open(self.root / "n.bin", "r+b")
            self.jf = open(self.root / "jpeg.bin", "wb")
            self.n = 0
        else:
            if json.loads((self.root / "header.json").read_text()) != hdr:
                raise ValueError("Incompatible replay layout; start a new run (format 2, 945 contract inputs).")
        mm = "w+" if mode == "w" else "r"
        self.m = {}
        for k, (d, s) in fields(P, S, L).items():
            path = self.root / f"{k}.bin"
            if mode != "w" and k in ("rgb_prior", "rgb_prior_active", "motor_trial") and not path.exists():
                continue
            self.m[k] = np.memmap(path, d, mm, shape=(capacity, *s))
        self.hz = np.memmap(self.root / "hz.bin", "f2", mm, shape=(capacity // 16, 5120))
        self.hz_valid = np.memmap(self.root / "hz_valid.bin", "u1", mm, shape=(capacity // 16,))
        self.offsets = np.memmap(self.root / "offsets.bin", "i8", mm, shape=(capacity + 1,))
        self.goals = np.memmap(self.root / "goals.bin", GOAL, mm, shape=(capacity // 8 + 1,))

    @classmethod
    def open(cls, root, mode="r"):
        h = json.loads((Path(root) / "header.json").read_text())
        return cls(root, h["P"], h["S"], h["L"], h["capacity"], mode)

    def __len__(self):
        return self.n if self.mode == "w" else int(np.fromfile(self.root / "n.bin", np.int64)[0])

    def append(self, **step):
        if "motor_trial" in self.m:
            step.setdefault("motor_trial", 0)
        if "rgb_prior" in self.m:
            step.setdefault("rgb_prior", np.zeros(8, np.float32))
            step.setdefault("rgb_prior_active", 0)
        assert step.keys() == self.m.keys(), set(self.m) ^ set(step)
        i = self.n
        assert i < self.capacity
        for k, v in step.items():
            self.m[k][i] = v
        self.n = i + 1
        self.nf.seek(0)
        self.nf.write(np.int64(self.n).tobytes())
        self.nf.flush()
        return i

    def append_hz(self, i, h, z):
        assert i % 16 == 0
        self.hz[i // 16, :3072] = h
        self.hz[i // 16, 3072:] = z
        self.hz_valid[i // 16] = 1

    def append_jpeg(self, i, data):
        o = self.jf.tell()
        self.jf.write(data)
        self.jf.flush()
        self.offsets[i], self.offsets[i + 1] = o, o + len(data)

    def jpeg(self, i):
        with open(self.root / "jpeg.bin", "rb") as f:
            f.seek(self.offsets[i])
            return f.read(int(self.offsets[i + 1] - self.offsets[i]))

    def sample_windows(
        self, B, T, burnin, rng, recent_frac=0.5, recent_s=1800, holdout_s=120, tick_hz=10, holdout=False
    ):
        W, n = burnin + T, len(self)
        h = n - holdout_s * tick_hz
        lo, hi = (max(0, h - burnin), n - W) if holdout else (0, h - W)
        assert lo <= hi, (n, holdout_s * tick_hz, W)
        cs = np.concatenate([[0], np.cumsum(self.m["pre_pca"][:n], dtype=np.int64)])
        ok = np.flatnonzero(cs[W : hi + W + 1] == cs[: hi + 1])
        ok = ok[(ok % 16 == 0) & (ok >= lo)]
        assert len(ok), "every window touches a pre_pca step"
        rec = ok[:0] if holdout else ok[ok >= h - recent_s * tick_hz]
        nr = int(B * recent_frac) if len(rec) else 0
        starts = np.concatenate([rng.choice(rec, nr), rng.choice(ok, B - nr)]).astype(np.int64)
        idx = starts[:, None] + np.arange(W)
        out = {k: v[idx] for k, v in self.m.items()}
        a = starts // 16
        out["start"], out["hz0"], out["hz0_valid"] = starts, self.hz[a], self.hz_valid[a].astype(bool)
        out["hz0"][~out["hz0_valid"]] = 0
        return out

    def add_goal(self, instance_id, encoder_inputs, issued_t, ttl_s, source, family, type, target_node, hops_at_start):
        self.goals[instance_id] = (encoder_inputs, issued_t, ttl_s, source, family, type, target_node, hops_at_start, 1)

    def goal_inputs(self, instance_ids):
        return self.goals["encoder_inputs"][np.asarray(instance_ids)]

    def goal_row(self, instance_id):
        r = self.goals[instance_id]
        return {k: r[k].copy() for k in GOAL.names}


LEGACY_HUD = {
    "hud_labels": [("t", "i8"), ("vals", "f4", (8,)), ("mask", "u1", (8,)), ("hud_changed", "u1"), ("query_t", "i8")],
    "hud_crops": [("t", "i8"), ("crops", "u1", (8, 64, 64, 3)), ("mask", "u1", (8,))],
}
TABLES = {
    "clip_labels": [
        ("t_start", "i8"),
        ("t_end", "i8"),
        ("instance", "i4"),
        ("end_state", "i1"),
        ("within", "i1"),
        ("camera_only", "i1"),
        ("damage", "i1"),
        ("weight", "f4"),
        ("kind", "u1"),
        ("query_t", "i8"),
        ("caption", "S160"),
    ],
    "pair_labels": [
        ("clip_a", "i4"),
        ("clip_b", "i4"),
        ("preferred", "i1"),
        ("query_t", "i8"),
        ("consistent", "u1", (5,)),
        ("order", "u1"),
    ],
    "verify_labels": [("instance", "i4"), ("before_t", "i8"), ("after_t", "i8"), ("answer", "i1"), ("query_t", "i8")],
    "hud_labels": LEGACY_HUD["hud_labels"] + [("schema_t", "i8")],
    "hud_crops": LEGACY_HUD["hud_crops"] + [("schema_t", "i8"), ("is_bar", "u1", (8,))],
    "contracts": [
        ("proposal_id", "i4"),
        ("schema_id", "i4"),
        ("issued_t", "i8"),
        ("sent_frame_t", "i8"),
        ("tag_instance", "i4"),
        ("ttl_s", "f4"),
        ("source", "u1"),
        ("family", "u1"),
        ("type", "u1"),
        ("success", "u1"),
        ("elem", "i1"),
        ("elem_name", "S40"),
        ("k", "i4"),
        ("node", "i4"),
        ("target_node", "i4"),
        ("target_track", "i8"),
        ("hops_at_start", "i2"),
        ("parent", "i4"),
        ("pre_at_node", "i4"),
        ("pre_elem", "i1"),
        ("pre_min", "i4"),
        ("stale", "u1"),
        ("menu_verified", "u1"),
        ("justification", "S80"),
        ("text", "S120"),
        ("evidence", "S160"),
        ("macro", "S320"),
        ("e_g", "f4", (256,)),
        ("encoder_inputs", "f2", (945,)),
        ("boxes", "i2", (6, 4)),
        ("tgt_feats", "f2", (6, 128)),
        ("tgt_valid", "u1", (6,)),
    ],
    "attempts": [
        ("instance", "i4"),
        ("proposal_id", "i4"),
        ("schema_id", "i4"),
        ("source", "u1"),
        ("family", "u1"),
        ("type", "u1"),
        ("success", "u1"),
        ("elem", "i1"),
        ("elem_name", "S40"),
        ("k", "i4"),
        ("node", "i4"),
        ("target_node", "i4"),
        ("target_track", "i8"),
        ("hops_at_start", "i2"),
        ("target_source", "u1"),
        ("stale", "u1"),
        ("parent", "i4"),
        ("t_start", "i8"),
        ("t_end", "i8"),
        ("outcome", "i1"),
        ("node_start", "i4"),
        ("node_end", "i4"),
        ("ttl_s", "f4"),
        ("n_attempts", "u1"),
        ("shelved_until", "i8"),
        ("justification", "S80"),
        ("text", "S120"),
        ("evidence", "S160"),
        ("e_g", "f4", (256,)),
        ("encoder_inputs", "f2", (945,)),
        ("ledger_flags_start", "f4", (16,)),
        ("ledger_flags_end", "f4", (16,)),
        ("cands", "f2", (12, 945)),
        ("cand_mask", "u1", (12,)),
        ("successor", "i4"),
        ("macro_ms", "i4"),
        ("macro_run", "u1"),
    ],
    "ground_labels": [
        ("query_id", "i8"),
        ("sent_frame_t", "i8"),
        ("issued_t", "i8"),
        ("source_instance", "i4"),
        ("type", "i2"),
        ("visible", "u1"),
        ("e_g", "f4", (256,)),
        ("box", "i2", (4,)),
        ("source_sha256", "S64"),
        ("target_text", "S512"),
        ("goal_text", "S480"),
    ],
    "ledger": [
        ("t", "i8"),
        ("kind", "u1"),
        ("instance", "i4"),
        ("schema_id", "i4"),
        ("success", "i1"),
        ("confirmation", "i1"),
        ("soft", "u1"),
        ("paid", "u1"),
        ("provisional", "u1"),
        ("node", "i4"),
        ("from_node", "i4"),
        ("to_node", "i4"),
        ("elem", "i1"),
        ("elem_name", "S40"),
        ("k", "i4"),
        ("arg_node", "i4"),
        ("target_track", "i8"),
        ("value_before", "f4"),
        ("value_after", "f4"),
        ("text", "S120"),
        ("e_g", "f4", (256,)),
        ("pre_region", "i4", (32,)),
    ],
    "macros": [
        ("t", "i8"),
        ("instance", "i4"),
        ("macro", "S320"),
        ("sent_frame_t", "i8"),
        ("boxes", "i2", (6, 4)),
        ("tgt_feats", "f2", (6, 128)),
        ("tgt_valid", "u1", (6,)),
    ],
    "requests": [
        ("t", "i8"),
        ("kind", "u1"),
        ("reason", "u1"),
        ("instance", "i4"),
        ("before_t", "i8"),
        ("after_t", "i8"),
        ("n_attempts", "u1"),
        ("shelved", "u1"),
        ("text", "S120"),
        ("evidence", "S160"),
    ],
}
CHUNK = 4096
LEDGER_KIND = "completion crossing root_event life_lost reset nocontrol_start nocontrol_end hazard_tag place_name"
LEDGER_KIND = LEDGER_KIND.split() + ["life_lost_cleared"]
REQUEST_KIND = ["LIVE", "VERIFY", "STRATEGY"]
LIVE_REASON = "boot stuck timeout life_lost nocontrol psi_cross target_lost proposal precondition".split()
VERIFY_REASON = ["necessary", "psi_cross", "sample", "achieved", "scene_change", "goal_switch"]


class Table:
    def __init__(self, root, name, dtype, mode="r"):
        self.root, self.name, self.dtype, self.mode = Path(root), name, np.dtype(dtype), mode
        self.path, self.npath = self.root / f"{name}.bin", self.root / f"{name}_n.bin"
        layout = self.root / f"{name}_layout.json"
        signature = json.dumps(self.dtype.descr)
        if mode == "w":
            self.root.mkdir(parents=True, exist_ok=True)
            self.npath.write_bytes(np.zeros(1, np.int64).tobytes())
            self.nf = open(self.npath, "r+b")
            self.n = 0
            self.m = np.memmap(self.path, self.dtype, "w+", shape=(CHUNK,))
            tmp = layout.with_suffix(".tmp")
            tmp.write_text(signature)
            tmp.replace(layout)
        else:
            if not layout.exists() or layout.read_text() != signature:
                raise ValueError(f"Incompatible table layout: {self.path}; start a new run.")
            self.m = np.memmap(self.path, self.dtype, "r", shape=(self.path.stat().st_size // self.dtype.itemsize,))

    @classmethod
    def open(cls, root, name, mode="r"):
        dtype, layout = TABLES[name], Path(root) / f"{name}_layout.json"
        if mode == "r" and name in LEGACY_HUD and layout.exists():
            if layout.read_text() == json.dumps(np.dtype(LEGACY_HUD[name]).descr):
                dtype = LEGACY_HUD[name]
        if mode == "r" and name == "contracts" and layout.exists():
            legacy = [field for field in TABLES[name] if field[0] != "menu_verified"]
            if layout.read_text() == json.dumps(np.dtype(legacy).descr):
                dtype = legacy
        return cls(root, name, dtype, mode)

    def __len__(self):
        return self.n if self.mode == "w" else int(np.fromfile(self.npath, np.int64)[0])

    def append(self, **row):
        assert not row.keys() - set(self.dtype.names), row.keys() - set(self.dtype.names)
        i = self.n
        if i == len(self.m):
            self.m = None
            self.m = np.memmap(self.path, self.dtype, "r+", shape=(i + CHUNK,))
        for k, v in row.items():
            self.m[k][i] = v
        self.n = i + 1
        self.nf.seek(0)
        self.nf.write(np.int64(self.n).tobytes())
        self.nf.flush()
        return i

    @property
    def rows(self):
        n = len(self)
        if n > len(self.m):
            self.m = np.memmap(self.path, self.dtype, "r", shape=(self.path.stat().st_size // self.dtype.itemsize,))
        return self.m[:n]
