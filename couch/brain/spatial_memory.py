"""Pure-Pixel 3D Metric-Topological Spatial Memory, Affordance Extractor & Causal Verifier (H1/H6 strict).

Zero telemetry, zero game-specific coordinates, zero hardcoded button names:
  1. `extract_3d_affordances`: lifts SpatialEye3D geometry + DINOv3 saliency + RGB wall contrast
     into a compact set of 3D-grounded navigable/interactive candidates (openings, wall features
     like paintings/doors, foreground 3D objects, elevated ledges/stairs, walkable frontiers,
     plus 360-deg back/look/confirm/recover meta-candidates).
  2. `SpatialMemory3D`: maintains a room-level topological portal graph (via fade/scene-cut loop
     closure on mean-centered DINOv3 descriptors), within-room 3D metric coverage (immune to
     in-place camera rotation), and spatial-visual negative causal memory (blocked, slid-back,
     backtrack, hazard).
  3. `ModalAndCausalMonitor`: detects modal freeze (dialogs/menus) purely from action-motion
     controllability collapse, self-calibrates confirm & interact buttons by causal contingency,
     and optionally runs self-discovered pure-pixel HUD `Indicators` (`< 0.3 ms` GPU) to detect
     resource/objective gains and health/fluid hazard states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.indicators import Indicators
from couch.brain.motor.body_schema import extract_foreground_objects, stick_vec
from couch.brain.spatial3d import SpatialState3D, grav_to_world, world_to_grav

CAND_KINDS = (
    "opening",
    "wall_feature",
    "object",
    "ledge",
    "path",
    "back",
    "look_l",
    "look_r",
    "confirm",
    "recover",
)
CAND_KIND_IDX = {k: i for i, k in enumerate(CAND_KINDS)}
CAND_BASE_DIM = 32  # geometric + geodesic reachability + kind one-hot + memory stats (before 12-d DINO PCA)


@dataclass
class Candidate3D:
    cid: int
    kind: str
    default_mode: str
    uv: np.ndarray  # (2,) normalized [0, 1]
    rel_grav: np.ndarray  # (3,) gravity-aligned meters (right, up, fwd)
    target_world: np.ndarray  # (3,) integrated room-world meters
    dist_m: float
    dy_m: float
    param: float = 0.0
    dino_feat: np.ndarray | None = None  # (768,) unit mean-centered DINOv3 patch descriptor
    dino_raw: np.ndarray | None = None  # (768,) raw DINOv3 patch descriptor for PCA
    salience: float = 0.0
    novelty_m: float = 4.0
    fail_count: int = 0
    fail_reason: str = ""
    is_entry_portal: bool = False
    success_count: int = 0
    is_spatial: bool = True
    detour_ratio: float = 1.0
    los_clear: bool = True
    path_blocked: bool = False
    geodesic_cost: float = 0.0
    is_memory_frontier: bool = False
    in_view: bool = True

    def feature_vec(self, pca_mean: np.ndarray | None = None, pca_proj: np.ndarray | None = None) -> np.ndarray:
        """Compact 44-d fixed feature vector (32 geometric/geodesic/memory + 12 DINO PCA) for SubgoalBrainNet."""
        dx, dy, dz = float(self.rel_grav[0]), float(self.rel_grav[1]), float(self.rel_grav[2])
        d_xz = math.hypot(dx, dz)
        bearing = math.atan2(dx, dz) if d_xz > 0.08 else 0.0
        k_oh = np.zeros(len(CAND_KINDS), dtype=np.float32)
        k_oh[CAND_KIND_IDX.get(self.kind, 4)] = 1.0
        base = np.array(
            [
                float(self.uv[0]) * 2.0 - 1.0,
                float(self.uv[1]) * 2.0 - 1.0,
                math.tanh(dx / 5.0),
                math.tanh(dy / 2.5),
                math.tanh(dz / 5.0),
                math.log1p(d_xz) / 3.0,
                math.sin(bearing),
                math.cos(bearing),
                float(np.clip(self.salience / 4.0, 0.0, 2.0)),
                float(np.clip(self.novelty_m / 6.0, 0.0, 2.0)),
                float(np.clip(self.fail_count / 3.0, 0.0, 2.0)),
                1.0 if self.is_entry_portal else 0.0,
                float(np.clip(self.success_count / 3.0, 0.0, 2.0)),
                1.0 if self.is_spatial else 0.0,
                1.0 if self.fail_reason == "backtrack" else 0.0,
                1.0 if self.fail_reason == "hazard" else 0.0,
                1.0 if self.fail_reason in ("blocked", "slid_back") else 0.0,
                float(np.clip(self.param / 90.0, -1.5, 1.5)),
                math.tanh(max(0.0, float(self.detour_ratio) - 1.0) / 1.5),
                1.0 if self.los_clear else 0.0,
                1.0 if self.path_blocked else 0.0,
                math.tanh(float(self.geodesic_cost) / 15.0),
            ],
            dtype=np.float32,
        )
        vec = np.concatenate([base, k_oh], axis=0)  # 22 + 10 = 32
        if self.dino_raw is not None and pca_mean is not None and pca_proj is not None:
            z12 = np.clip((self.dino_raw.astype(np.float32) - pca_mean) @ pca_proj, -4.0, 4.0).astype(np.float32)
        else:
            z12 = np.zeros(12, dtype=np.float32)
        return np.concatenate([vec, z12], axis=0)  # 44-d


@dataclass
class _OutcomeMark:
    pos_world: np.ndarray
    dino_feat: np.ndarray | None
    kind: str
    reason: str
    tick: int


@dataclass
class RoomNode:
    room_id: int
    depth: int
    has_resource_hud: bool = False
    view_sigs: list[np.ndarray] = field(default_factory=list)  # list of unit (768,) CLS/mean descriptors
    visited_pts: list[np.ndarray] = field(default_factory=list)
    failures: list[_OutcomeMark] = field(default_factory=list)
    successes: list[_OutcomeMark] = field(default_factory=list)
    exit_backtracks: list[_OutcomeMark] = field(default_factory=list)
    modal_marks: list[_OutcomeMark] = field(default_factory=list)
    entry_portal_pos: np.ndarray | None = None
    entry_portal_fwd: np.ndarray | None = None
    visits: int = 1
    max_y: float = 0.0


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return (v / max(n, 1e-6)).astype(np.float32)


def _scene_signature(st: SpatialState3D) -> np.ndarray | None:
    """Compact unit visual signature of a scene from DINOv3 CLS + spatially pooled patches."""
    if st.dino_cls is None:
        return None
    return _unit(st.dino_cls.astype(np.float32))


def _patch_at_uv(st: SpatialState3D, u: float, v: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    if st.dino_patches is None:
        return None, None
    f = st.dino_patches.astype(np.float32)
    gy = int(np.clip(round(v * 15 - 0.5), 0, 14))
    gx = int(np.clip(round(u * 20 - 0.5), 0, 19))
    raw = f[gy, gx].copy()
    fc = f - f.mean(axis=(0, 1), keepdims=True)
    cen = _unit(fc[gy, gx])
    return cen, raw


class SpatialMemory3D:
    """Metric-topological 3D place, portal, frontier, and negative-causal-outcome memory."""

    def __init__(self, loop_cos_thr: float = 0.84, waypoint_spacing_m: float = 2.0, settle_ticks: int = 5):
        self.loop_cos_thr = float(loop_cos_thr)
        self.waypoint_spacing_m = float(waypoint_spacing_m)
        self.settle_ticks = max(2, int(settle_ticks))
        self.reset()

    def reset(self):
        self.rooms: dict[int, RoomNode] = {}
        self.current_room_id: int = 0
        self.prev_room_id: int = -1
        self.ticks_in_room: int = 0
        self.total_ticks: int = 0
        self.scene_cut_seq: int = 0
        self._pending_cut_settle: int = 0
        self._pre_cut_room: int = 0
        self._pre_cut_depth: int = 0
        self._pre_cut_pos: np.ndarray = np.zeros(3, dtype=np.float32)
        self._pre_cut_feat: np.ndarray | None = None
        self._last_room_transition: str = ""  # "deeper" | "backtrack" | "revisit" | ""
        self._entry_spawn_world: np.ndarray = np.zeros(3, dtype=np.float32)
        self._entry_fwd_world: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._has_entered_via_cut: bool = False
        self._room_edges: set[tuple[int, int]] = set()
        self._last_ego_pos: np.ndarray = np.zeros(3, dtype=np.float32)
        self._last_target_feat: np.ndarray | None = None
        self._last_sig: np.ndarray | None = None

    @property
    def current_room(self) -> RoomNode:
        if self.current_room_id not in self.rooms:
            self.rooms[self.current_room_id] = RoomNode(room_id=self.current_room_id, depth=0)
        return self.rooms[self.current_room_id]

    def _recompute_depths(self):
        """BFS shortest-path depth from spawn room 0 so depths never inflate from cycles."""
        if 0 not in self.rooms:
            return
        dist = {0: 0}
        q = [0]
        while q:
            u = q.pop(0)
            for a, b in self._room_edges:
                nxt = b if a == u else (a if b == u else -1)
                if nxt >= 0 and nxt not in dist:
                    dist[nxt] = dist[u] + 1
                    q.append(nxt)
        for rid, node in self.rooms.items():
            if rid in dist:
                node.depth = dist[rid]

    def _match_or_create_room(self, sig: np.ndarray, has_resource_hud: bool, prev_rid: int) -> tuple[int, str]:
        best_rid, best_cos = -1, -1.0
        for rid, node in self.rooms.items():
            # Rooms with vs without active course-resource HUD are structurally distinct spaces!
            if node.has_resource_hud != has_resource_hud:
                continue
            for vs in node.view_sigs:
                c = float(np.dot(sig, vs))
                if c > best_cos:
                    best_cos, best_rid = c, rid
        # Staying inside the exact same room across a scene cut requires high visual match (e.g. side-room fade),
        # preventing borderline exterior-portal views from falsely trapping an exit inside prev_rid!
        thr = max(self.loop_cos_thr, 0.92) if best_rid == prev_rid else self.loop_cos_thr
        if best_rid >= 0 and best_cos >= thr:
            node = self.rooms[best_rid]
            node.visits += 1
            if best_rid != prev_rid:
                self._room_edges.add((min(prev_rid, best_rid), max(prev_rid, best_rid)))
                self._recompute_depths()
            prev_d = self.rooms[prev_rid].depth if prev_rid in self.rooms else 0
            if node.depth < prev_d:
                return best_rid, "backtrack"
            if node.depth > prev_d:
                return best_rid, "deeper"
            return best_rid, "revisit"

        new_id = len(self.rooms)
        prev_d = self.rooms[prev_rid].depth if prev_rid in self.rooms else 0
        self.rooms[new_id] = RoomNode(
            room_id=new_id,
            depth=prev_d + 1,
            has_resource_hud=has_resource_hud,
            view_sigs=[sig.copy()],
        )
        if prev_rid in self.rooms:
            self._room_edges.add((min(prev_rid, new_id), max(prev_rid, new_id)))
            self._recompute_depths()
        return new_id, "deeper"

    def step(
        self,
        st: SpatialState3D,
        has_resource_hud: bool = False,
        active_target_feat: np.ndarray | None = None,
    ) -> dict:
        """Ingest one SpatialState3D frame, updating room topology and 3D visited coverage."""
        self.total_ticks += 1
        self._last_room_transition = ""
        if active_target_feat is not None:
            self._last_target_feat = active_target_feat

        if st.is_fade:
            return dict(
                room_id=self.current_room_id,
                room_depth=self.current_room.depth,
                transition="",
                novelty_gain=0.0,
            )

        sig = _scene_signature(st)
        # Initialize room 0 on first non-fade frame
        if not self.rooms:
            self.rooms[0] = RoomNode(
                room_id=0,
                depth=0,
                has_resource_hud=has_resource_hud,
                view_sigs=[sig.copy()] if sig is not None else [],
            )
            self.current_room_id = 0

        if st.scene_cut:
            self.scene_cut_seq += 1
            self._pre_cut_room = self.current_room_id
            self._pre_cut_depth = self.current_room.depth
            self._pre_cut_pos = self._last_ego_pos.copy()
            self._pre_cut_feat = None if self._last_target_feat is None else self._last_target_feat.copy()
            # Always record the exact pre-portal view in the origin room so exiting back out guarantees loop closure!
            if self._last_sig is not None and self._pre_cut_room in self.rooms:
                pre_node = self.rooms[self._pre_cut_room]
                if not pre_node.view_sigs or max(float(np.dot(self._last_sig, vs)) for vs in pre_node.view_sigs) < 0.94:
                    pre_node.view_sigs.append(self._last_sig.copy())
                    if len(pre_node.view_sigs) > 64:
                        pre_node.view_sigs.pop(0)
            self._pending_cut_settle = (
                self.settle_ticks
            )  # wait ~0.5s after fade so HUD & lighting settle before loop closure
            self.ticks_in_room = 0
            self._entry_spawn_world = st.ego_pos_world.copy()
            self._entry_fwd_world = _unit(grav_to_world(st, np.array([0.0, 0.0, 1.0], dtype=np.float32)))
            self._has_entered_via_cut = True

        transition = ""
        if self._pending_cut_settle > 0:
            self._pending_cut_settle -= 1
            if self._pending_cut_settle == 0 and sig is not None:
                # Ignore menu-only transitions where walkable ground is essentially absent
                walk_frac = float(st.walkable_mask.mean()) if st.valid_mask.any() else 0.0
                if walk_frac >= 0.05:
                    new_rid, transition = self._match_or_create_room(sig, has_resource_hud, self._pre_cut_room)
                    self.prev_room_id = self._pre_cut_room
                    self.current_room_id = new_rid
                    self._last_room_transition = transition
                    # Reset room-local metric waypoints because SpatialEye3D reset ego_pos_world to 0
                    self.current_room.visited_pts = [st.ego_pos_world.copy()]
                    self.current_room.max_y = float(st.ego_pos_world[1])
                    # Anchor entry portal AFTER fade & entry-walk animation settle (not on dark tick-0 fade!)
                    self._entry_spawn_world = st.ego_pos_world.copy()
                    self._entry_fwd_world = _unit(grav_to_world(st, np.array([0.0, 0.0, 1.0], dtype=np.float32)))
                    if self.current_room.depth >= 1:
                        self.current_room.entry_portal_pos = self._entry_spawn_world.copy()
                        self.current_room.entry_portal_fwd = self._entry_fwd_world.copy()
                    if transition == "backtrack" and self._pre_cut_room in self.rooms:
                        # Remember the doorway that sent us BACK to a shallower room!
                        self.rooms[self._pre_cut_room].exit_backtracks.append(
                            _OutcomeMark(
                                pos_world=self._pre_cut_pos.copy(),
                                dino_feat=self._pre_cut_feat,
                                kind="opening",
                                reason="backtrack",
                                tick=self.total_ticks,
                            )
                        )
                    elif transition == "deeper" and self._pre_cut_room in self.rooms:
                        self.rooms[self._pre_cut_room].successes.append(
                            _OutcomeMark(
                                pos_world=self._pre_cut_pos.copy(),
                                dino_feat=self._pre_cut_feat,
                                kind="opening",
                                reason="room_deeper",
                                tick=self.total_ticks,
                            )
                        )

        node = self.current_room
        # HUD-class split correction: if a course-resource HUD appears shortly after a scene cut into a
        # room that previously had no resource HUD, split into a fresh deeper room instead of false loop closure!
        if (
            has_resource_hud
            and not node.has_resource_hud
            and self._has_entered_via_cut
            and self.ticks_in_room <= 15
            and node.visits > 1
            and sig is not None
        ):
            new_id = len(self.rooms)
            prev_d = self.rooms[self._pre_cut_room].depth if self._pre_cut_room in self.rooms else 0
            self.rooms[new_id] = RoomNode(
                room_id=new_id,
                depth=prev_d + 1,
                has_resource_hud=True,
                view_sigs=[sig.copy()],
            )
            if self._pre_cut_room in self.rooms:
                self._room_edges.add((min(self._pre_cut_room, new_id), max(self._pre_cut_room, new_id)))
                self._recompute_depths()
                # Undo any false backtrack recorded on this cut
                pre_bt = self.rooms[self._pre_cut_room].exit_backtracks
                if pre_bt and (self.total_ticks - pre_bt[-1].tick) <= 15:
                    pre_bt.pop()
            self.current_room_id = new_id
            transition = "deeper"
            self._last_room_transition = transition
            node = self.current_room
            node.visited_pts = [st.ego_pos_world.copy()]
            node.max_y = float(st.ego_pos_world[1])
        elif has_resource_hud and not node.has_resource_hud and self.ticks_in_room >= 5:
            node.has_resource_hud = True

        # Add diverse multi-view DINOv3 signatures to current room (FIFO cap of 64 distinct views)
        if sig is not None:
            self._last_sig = sig.copy()
        if sig is not None and self.ticks_in_room >= 3 and self.ticks_in_room % 12 == 0:
            if not node.view_sigs or max(float(np.dot(sig, vs)) for vs in node.view_sigs) < 0.88:
                node.view_sigs.append(sig.copy())
                if len(node.view_sigs) > 64:
                    node.view_sigs.pop(0)

        # Within-room metric 3D coverage (strictly 3D ego displacement — immune to camera rotation!)
        pos_w = st.ego_pos_world.astype(np.float32)
        self._last_ego_pos = pos_w.copy()
        novelty_gain = 0.0
        if not node.visited_pts:
            node.visited_pts.append(pos_w.copy())
        else:
            d_min = min(float(np.hypot(pos_w[0] - p[0], pos_w[2] - p[2])) for p in node.visited_pts)
            if d_min >= self.waypoint_spacing_m:
                node.visited_pts.append(pos_w.copy())
                if len(node.visited_pts) > 256:
                    node.visited_pts.pop(0)
                novelty_gain = d_min
        if float(pos_w[1]) > node.max_y:
            node.max_y = float(pos_w[1])

        self.ticks_in_room += 1
        return dict(
            room_id=self.current_room_id,
            room_depth=node.depth,
            transition=transition,
            novelty_gain=novelty_gain,
            n_rooms=len(self.rooms),
        )

    def novelty_of_point(self, target_world: np.ndarray) -> float:
        pts = self.current_room.visited_pts
        if not pts:
            return 5.0
        return float(min(math.hypot(float(target_world[0] - p[0]), float(target_world[2] - p[2])) for p in pts))

    def record_outcome(
        self,
        pos_world: np.ndarray,
        dino_feat: np.ndarray | None,
        kind: str,
        success: bool,
        reason: str,
        room_id: int | None = None,
    ):
        rid = self.current_room_id if room_id is None else room_id
        if rid not in self.rooms:
            return
        mark = _OutcomeMark(
            pos_world=np.asarray(pos_world, dtype=np.float32).copy(),
            dino_feat=None if dino_feat is None else _unit(dino_feat),
            kind=kind,
            reason=reason,
            tick=self.total_ticks,
        )
        node = self.rooms[rid]
        if success:
            node.successes.append(mark)
            if len(node.successes) > 64:
                node.successes.pop(0)
        else:
            node.failures.append(mark)
            if len(node.failures) > 64:
                node.failures.pop(0)

    def record_modal_trigger(
        self,
        pos_world: np.ndarray,
        dino_feat: np.ndarray | None,
        kind: str = "opening",
        room_id: int | None = None,
    ) -> bool:
        """Track modal dialogs triggered by spatial interaction; flag repeated non-progressing triggers as locked!"""
        rid = self.current_room_id if room_id is None else room_id
        if rid not in self.rooms:
            return False
        node = self.rooms[rid]
        pw = np.asarray(pos_world, dtype=np.float32).copy()
        df = None if dino_feat is None else _unit(dino_feat)
        is_repeat = False
        for mk in node.modal_marks:
            cos_m = float(np.dot(df, mk.dino_feat)) if (df is not None and mk.dino_feat is not None) else 0.0
            d_m = float(np.linalg.norm(pw - mk.pos_world))
            if d_m < 2.6 or cos_m > 0.72:
                is_repeat = True
                break
        mark = _OutcomeMark(pos_world=pw, dino_feat=df, kind=kind, reason="locked_modal", tick=self.total_ticks)
        node.modal_marks.append(mark)
        if len(node.modal_marks) > 32:
            node.modal_marks.pop(0)
        if is_repeat:
            node.failures.append(mark)
            if len(node.failures) > 64:
                node.failures.pop(0)
        return is_repeat

    def annotate_candidate(self, cand: Candidate3D, st: SpatialState3D):
        """Attach novelty, prior causal failures, entry-portal warning, and prior successes."""
        if not cand.is_spatial:
            return
        node = self.current_room
        cand.novelty_m = self.novelty_of_point(cand.target_world)

        # Detect whether candidate lies on this room's entry portal (persists across entire room visit!)
        ep_pos = (
            node.entry_portal_pos
            if node.entry_portal_pos is not None
            else (self._entry_spawn_world if (self._has_entered_via_cut and self.ticks_in_room < 80) else None)
        )
        ep_fwd = node.entry_portal_fwd if node.entry_portal_fwd is not None else self._entry_fwd_world
        if ep_pos is not None and node.depth >= 1:
            d_spawn = math.hypot(
                float(cand.target_world[0] - ep_pos[0]),
                float(cand.target_world[2] - ep_pos[2]),
            )
            v_from_spawn = cand.target_world - ep_pos
            vn = math.hypot(float(v_from_spawn[0]), float(v_from_spawn[2]))
            fwd_dot = (
                float(v_from_spawn[0] * ep_fwd[0] + v_from_spawn[2] * ep_fwd[2]) / max(vn, 1e-4) if vn > 0.3 else 1.0
            )
            if (
                cand.kind in ("opening", "wall_feature", "path")
                and d_spawn < 4.8
                and fwd_dot > 0.55
                and cand.rel_grav[2] > 0.5
            ):
                cand.is_entry_portal = True

        # Match against failed outcomes & backtrack exits in this room (3D radius OR DINOv3 visual match)
        fails = 0
        reason = ""
        for mk in node.exit_backtracks:
            cos_m = (
                float(np.dot(cand.dino_feat, mk.dino_feat))
                if (cand.dino_feat is not None and mk.dino_feat is not None)
                else 0.0
            )
            d_m = float(np.linalg.norm(cand.target_world - mk.pos_world))
            if cos_m > 0.68 or d_m < 2.2:
                fails += 2
                reason = "backtrack"
                cand.is_entry_portal = True
        for mk in node.failures:
            # Decay very old failures slightly after 400 ticks so re-trying from a new angle is possible
            if self.total_ticks - mk.tick > 450:
                continue
            cos_m = (
                float(np.dot(cand.dino_feat, mk.dino_feat))
                if (cand.dino_feat is not None and mk.dino_feat is not None)
                else 0.0
            )
            d_m = float(np.linalg.norm(cand.target_world - mk.pos_world))
            if d_m < 2.0 or cos_m > 0.76:
                fails += 2 if mk.reason == "locked_modal" else 1
                if not reason or mk.reason == "locked_modal":
                    reason = mk.reason
        cand.fail_count = fails
        cand.fail_reason = reason

        succ = 0
        for mk in node.successes:
            cos_m = (
                float(np.dot(cand.dino_feat, mk.dino_feat))
                if (cand.dino_feat is not None and mk.dino_feat is not None)
                else 0.0
            )
            d_m = float(np.linalg.norm(cand.target_world - mk.pos_world))
            if d_m < 2.2 or cos_m > 0.76:
                succ += 1
        cand.success_count = succ

    def summary_text(self) -> str:
        node = self.current_room
        parts = [
            f"room=#{node.room_id} depth={node.depth} (total_rooms={len(self.rooms)})",
            f"ticks_in_room={self.ticks_in_room}",
            f"visited_3d_spots={len(node.visited_pts)}",
            f"max_elev={node.max_y:+.1f}m",
        ]
        if node.has_resource_hud:
            parts.append("INSIDE_ACTIVE_COURSE(resource_counter_visible)")
        else:
            parts.append("HUB_OR_EXTERIOR(no_course_resource_counter)")
        if self._has_entered_via_cut and self.ticks_in_room < 35 and node.depth >= 1:
            parts.append("JUST_ENTERED_NEW_ROOM(door_ahead_may_be_exit_behind_you; explore_into_room_or_turn_away)")
        if node.failures:
            rec = [f"{m.kind}:{m.reason}" for m in node.failures[-3:]]
            parts.append("recent_fails=" + ",".join(rec))
        return " | ".join(parts)


def extract_3d_affordances(
    st: SpatialState3D,
    frame_rgb: np.ndarray | None = None,
    memory: SpatialMemory3D | None = None,
    local_map=None,
    max_spatial: int = 8,
    include_meta: bool = True,
    allow_confirm: bool = False,
) -> list[Candidate3D]:
    """Extract compact, NMS-separated 3D affordance candidates + canonical meta-actions from SpatialState3D."""
    cands: list[Candidate3D] = []
    if st.is_fade or not st.valid_mask.any():
        if include_meta:
            cands.append(_meta_cand(1, "confirm", "confirm", 0.0, st))
        return cands

    H, W = st.depth_m.shape
    feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
    rel = st.points_grav - feet[None, None, :]
    dist_xz = np.hypot(rel[..., 0], rel[..., 2])
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    Y, X = np.meshgrid(ys, xs, indexing="ij")

    # Dilate avatar exclusion zone & exclude top/bottom-right HUD margins so markers NEVER land on self or HUD icons!
    av_excl = st.avatar_mask.copy()
    if st.has_avatar:
        au, av_ = float(st.avatar_uv[0]), float(st.avatar_uv[1])
        fu, fv = float(st.avatar_feet_uv[0]), float(st.avatar_feet_uv[1])
        av_excl |= ((X - au) ** 2 / (0.095**2) + (Y - av_) ** 2 / (0.14**2)) <= 1.0
        av_excl |= ((X - fu) ** 2 / (0.085**2) + (Y - fv) ** 2 / (0.10**2)) <= 1.0
    hud_excl = (Y < 0.14) | ((Y > 0.84) & (X > 0.78))
    valid = st.valid_mask & (~av_excl) & (~hud_excl) & (Y >= 0.14) & (Y <= 0.88) & (X >= 0.03) & (X <= 0.97)

    def try_add(kind: str, default_mode: str, u: float, v: float, rel_g: np.ndarray, sal: float):
        rg = np.asarray(rel_g, dtype=np.float32).copy()
        if not np.isfinite(rg).all():
            return
        # Reject any point falling inside avatar or HUD exclusion zone
        if st.has_avatar:
            if math.hypot(u - float(st.avatar_uv[0]), v - float(st.avatar_uv[1])) < 0.115:
                return
        if v < 0.14 or (v > 0.84 and u > 0.78):
            return
        # True distance for display, but cap motor anchor at 10m along the 3D ray so distant landmarks
        # (castles, bridges, summits 15-35m away) steer smoothly without odometry overshoot!
        true_dist = float(math.hypot(float(rg[0]), float(rg[2])))
        if true_dist > 10.5:
            scale = 10.5 / true_dist
            rg_anchor = np.array(
                [rg[0] * scale, float(np.clip(rg[1] * scale, -2.5, 2.5)), rg[2] * scale], dtype=np.float32
            )
        else:
            rg_anchor = rg
        for c in cands:
            duv = math.hypot(u - float(c.uv[0]), v - float(c.uv[1]))
            d3 = float(np.linalg.norm(rg_anchor - c.rel_grav))
            if duv < 0.12 or d3 < 1.2:
                return
        tw = (st.ego_pos_world + grav_to_world(st, rg_anchor)).astype(np.float32)
        feat_c, feat_r = _patch_at_uv(st, u, v)
        cand = Candidate3D(
            cid=len(cands) + 1,
            kind=kind,
            default_mode=default_mode,
            uv=np.array([u, v], dtype=np.float32),
            rel_grav=rg_anchor,
            target_world=tw,
            dist_m=round(true_dist, 1),
            dy_m=round(float(rg[1]), 1),
            dino_feat=feat_c,
            dino_raw=feat_r,
            salience=float(sal),
            is_spatial=True,
        )
        if memory is not None:
            memory.annotate_candidate(cand, st)
        cands.append(cand)

    # 1. Doorways / passable openings (close or distant structures up to 32m!)
    dm = valid & st.doorway_mask & (dist_xz >= 0.8) & (dist_xz <= 32.0)
    if dm.sum() >= 20:
        cy, cx = np.nonzero(dm)
        for lo, hi in ((0.0, 0.35), (0.35, 0.65), (0.65, 1.0)):
            m = (cx / W >= lo) & (cx / W < hi)
            if m.sum() >= 15:
                u = float(np.median(cx[m]) + 0.5) / W
                v = float(np.median(cy[m]) + 0.5) / H
                rg = np.median(rel[cy[m], cx[m]], axis=0)
                try_add("opening", "enter", u, v, rg, 3.2 + m.sum() / 250.0)

    # 2. High-salience vertical wall features (paintings, closed doors, castle facades, murals, switches!)
    # Strictly excludes avatar patches so avatar colors NEVER trigger a wall feature!
    wm_v = valid & st.wall_mask & (dist_xz >= 0.6) & (dist_xz <= 34.0) & (Y >= 0.14) & (Y <= 0.78)
    if wm_v.sum() >= 40 and st.dino_patches is not None:
        f = st.dino_patches.astype(np.float32)
        fn = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)
        w15 = F.adaptive_avg_pool2d(torch.from_numpy(wm_v.astype(np.float32))[None, None], (15, 20))[0, 0].numpy()
        av15 = F.adaptive_avg_pool2d(torch.from_numpy(av_excl.astype(np.float32))[None, None], (15, 20))[0, 0].numpy()
        w_sel = (w15 > 0.25) & (av15 < 0.05)
        if w_sel.any():
            wall_mean_f = _unit(fn[w_sel].mean(axis=0))
            dino_sal = 1.0 - (fn * wall_mean_f[None, None, :]).sum(axis=-1)  # (15, 20)
            rgb_sal = np.zeros((15, 20), dtype=np.float32)
            if frame_rgb is not None:
                im_f = frame_rgb.astype(np.float32) / 255.0
                im15 = (
                    F.adaptive_avg_pool2d(torch.from_numpy(im_f.transpose(2, 0, 1))[None], (15, 20))[0]
                    .numpy()
                    .transpose(1, 2, 0)
                )  # (15, 20, 3)
                med_col = np.median(im15[w_sel], axis=0)
                rgb_sal = np.linalg.norm(im15 - med_col[None, None, :], axis=-1)
            sal_map = (dino_sal + 0.90 * rgb_sal) * w_sel.astype(np.float32)
            sal_map[:2, :] = 0.0
            for _ in range(2):
                idx = int(np.argmax(sal_map))
                py, px = divmod(idx, 20)
                val = float(sal_map[py, px])
                if val < 0.36:
                    break
                u, v = (px + 0.5) / 20.0, (py + 0.5) / 15.0
                y0, y1 = max(0, int(v * H) - 6), min(H, int(v * H) + 7)
                x0, x1 = max(0, int(u * W) - 6), min(W, int(u * W) + 7)
                sub_m = wm_v[y0:y1, x0:x1]
                rg = np.median(rel[y0:y1, x0:x1][sub_m], axis=0) if sub_m.any() else rel[int(v * H), int(u * W)]
                try_add("wall_feature", "enter", u, v, rg, 2.8 + val)
                sal_map[max(0, py - 2) : min(15, py + 3), max(0, px - 2) : min(20, px + 3)] = 0.0

    # 3. Foreground 3D objects (NPCs, signs, enemies, items, pillars) strictly excluding avatar
    objs = extract_foreground_objects(st, max_objects=6)
    av_uv = st.avatar_uv if st.has_avatar else np.array([-1.0, -1.0])
    for o in objs:
        if math.hypot(float(o["uv"][0] - av_uv[0]), float(o["uv"][1] - av_uv[1])) < 0.14:
            continue
        if o["depth_m"] < 1.2 or o["depth_m"] > 22.0:
            continue
        rg = o["pos_grav"] - feet
        try_add("object", "interact", float(o["uv"][0]), float(o["uv"][1]), rg, 2.4 + o["prot"])

    # 4. Elevated climbable ledges / stairs / bridges (cap height <= 2.2m to reject floating treetops!)
    lm = valid & st.ledge_mask & (dist_xz >= 1.2) & (dist_xz <= 24.0) & (rel[..., 1] >= 0.30) & (rel[..., 1] <= 2.20)
    if lm.sum() >= 25:
        cy, cx = np.nonzero(lm)
        for lo, hi in ((0.0, 0.38), (0.38, 0.62), (0.62, 1.0)):
            m = (cx / W >= lo) & (cx / W < hi)
            if m.sum() >= 18:
                u = float(np.median(cx[m]) + 0.5) / W
                v = float(np.median(cy[m]) + 0.5) / H
                rg = np.median(rel[cy[m], cx[m]], axis=0)
                # Reject close, steep unreachable canopy tops (e.g. > 1.55m high at < 4m distance)
                d_l = math.hypot(float(rg[0]), float(rg[2]))
                if d_l < 4.2 and float(rg[1]) > 1.55:
                    continue
                try_add("ledge", "goto", u, v, rg, 2.2 + min(float(rg[1]), 1.5))

    # 5. Walkable ground frontiers across 4 azimuth sectors (reachable 2.5..14m dry paths, avoiding cliffs!)
    wm = valid & st.walkable_mask & (~st.cliff_mask) & (dist_xz >= 2.5) & (dist_xz <= 14.0)
    if wm.sum() >= 35:
        for lo, hi in ((0.04, 0.28), (0.28, 0.50), (0.50, 0.72), (0.72, 0.96)):
            m = wm & (X >= lo) & (X < hi)
            if m.sum() >= 18:
                cy, cx = np.nonzero(m)
                ds = dist_xz[cy, cx]
                target_d = float(np.percentile(ds, 78))
                k = int(np.argmin(np.abs(ds - target_d)))
                u, v = (cx[k] + 0.5) / W, (cy[k] + 0.5) / H
                try_add("path", "goto", u, v, rel[cy[k], cx[k]], 1.6 + float(ds[k]) / 10.0)

    # 5b. Persistent reachable 3D geodesic frontiers from LocalSpatialMap3D (including out-of-FOV memory!)
    if local_map is not None:
        for fr in local_map.extract_reachable_frontiers(st, max_frontiers=2):
            tw_f = fr["target_world"]
            if any(float(np.linalg.norm(tw_f - c.target_world)) < 2.5 for c in cands):
                continue
            rg_f = fr["rel_grav"]
            uv_f = fr["uv"]
            feat_c, feat_r = _patch_at_uv(st, float(uv_f[0]), float(uv_f[1])) if fr["in_view"] else (None, None)
            cand_f = Candidate3D(
                cid=len(cands) + 1,
                kind="path",
                default_mode="goto",
                uv=uv_f,
                rel_grav=rg_f,
                target_world=tw_f,
                dist_m=round(float(fr["dist_m"]), 1),
                dy_m=round(float(rg_f[1]), 1),
                dino_feat=feat_c,
                dino_raw=feat_r,
                salience=2.3,
                is_spatial=True,
                is_memory_frontier=True,
                in_view=bool(fr["in_view"]),
            )
            if memory is not None:
                memory.annotate_candidate(cand_f, st)
            cands.append(cand_f)

    # 6. Always offer an explicit "walk toward camera / turn away" 3D spatial candidate when close to a wall
    #    or shortly after entering a new room (breaks foyer exit-door traps cleanly!)
    need_back = (
        st.wall_ahead_dist_m < 3.4
        or len(cands) < 3
        or (memory is not None and memory._has_entered_via_cut and memory.ticks_in_room < 50)
    )
    if need_back and len(cands) < max_spatial:
        rg_back = np.array([0.0, 0.0, -4.5], dtype=np.float32)
        tw_back = (st.ego_pos_world + grav_to_world(st, rg_back)).astype(np.float32)
        c_back = Candidate3D(
            cid=len(cands) + 1,
            kind="back",
            default_mode="goto",
            uv=np.array([0.50, 0.92], dtype=np.float32),
            rel_grav=rg_back,
            target_world=tw_back,
            dist_m=4.5,
            dy_m=0.0,
            salience=1.4,
            is_spatial=True,
            in_view=False,
        )
        if memory is not None:
            memory.annotate_candidate(c_back, st)
        cands.append(c_back)

    # Annotate every spatial candidate with exact 3D geodesic reachability & detour ratio from LocalSpatialMap3D
    if local_map is not None:
        for c in cands:
            if c.is_spatial:
                q = local_map.query_target(
                    st, c.target_world, allow_wall_endpoint=(c.kind in ("opening", "wall_feature", "object"))
                )
                c.detour_ratio = float(q["detour_ratio"])
                c.los_clear = bool(q["los_clear"])
                c.path_blocked = bool(q["path_blocked"])
                c.geodesic_cost = float(q["geodesic_cost"])
                if local_map.is_visited_world(c.target_world):
                    c.novelty_m = min(c.novelty_m, 0.5)

    cands = cands[:max_spatial]
    # Re-index cleanly 1..K
    for idx, c in enumerate(cands, start=1):
        c.cid = idx

    if include_meta:
        base_id = len(cands) + 1
        cands.append(_meta_cand(base_id, "look_l", "look", -85.0, st))
        cands.append(_meta_cand(base_id + 1, "look_r", "look", 85.0, st))
        if allow_confirm:
            cands.append(_meta_cand(base_id + 2, "confirm", "confirm", 0.0, st))
            cands.append(_meta_cand(base_id + 3, "recover", "recover", 0.0, st))
        else:
            cands.append(_meta_cand(base_id + 2, "recover", "recover", 0.0, st))

    return cands


def _meta_cand(cid: int, kind: str, mode: str, param: float, st: SpatialState3D) -> Candidate3D:
    uv_map = {"look_l": [0.10, 0.50], "look_r": [0.90, 0.50], "confirm": [0.50, 0.50], "recover": [0.50, 0.80]}
    return Candidate3D(
        cid=cid,
        kind=kind,
        default_mode=mode,
        uv=np.array(uv_map.get(kind, [0.5, 0.5]), dtype=np.float32),
        rel_grav=np.zeros(3, dtype=np.float32),
        target_world=st.ego_pos_world.copy(),
        dist_m=0.0,
        dy_m=0.0,
        param=float(param),
        is_spatial=False,
    )


class ModalAndCausalMonitor:
    """Pure-pixel modal/dialog/menu detector + self-discovered HUD Indicators + causal button calibration (H1/H6)."""

    def __init__(
        self,
        nb: int,
        allowed: np.ndarray,
        disc_jump_btn: int = -1,
        disc_cam_right_btn: int = -1,
        disc_cam_left_btn: int = -1,
        indicators_path: str | Path | None = None,
        device: str | torch.device = "cuda:0",
    ):
        self.nb = int(nb)
        self.allowed = np.asarray(allowed, dtype=bool)
        self.jump_btn = int(disc_jump_btn)
        self.cam_btns = {b for b in (disc_cam_right_btn, disc_cam_left_btn) if 0 <= b < self.nb}
        self.device = torch.device(device)

        self.indicators: Indicators | None = None
        if indicators_path is not None and Path(indicators_path).is_file():
            st_ind = torch.load(Path(indicators_path), map_location="cpu", weights_only=True)
            self.indicators = Indicators(st_ind, self.device)

        # Online empirical causal button tables (persist across episodes inside same game!)
        self.confirm_hits = np.zeros(self.nb, dtype=np.float32)
        self.confirm_tries = np.zeros(self.nb, dtype=np.float32)
        self.interact_hits = np.zeros(self.nb, dtype=np.float32)
        self.interact_tries = np.zeros(self.nb, dtype=np.float32)
        # Online causal fluid-rise discovery: compares forward vs backward (+ jump pulse) vertical ego_dy in fluid!
        # 0 = back+jump_pulse, 1 = forward+jump_pulse (initialized neutrally, updated purely from observed ego_dy!)
        self.fluid_dy_sum = np.zeros(2, dtype=np.float32)
        self.fluid_dy_cnt = np.zeros(2, dtype=np.float32)
        self._fluid_probe = 0
        self._fluid_probe_ticks = 0
        self._confirm_probe_idx = 0
        self._interact_probe_idx = 0
        self.reset_episode()

    def reset_episode(self):
        self._prev_frame: np.ndarray | None = None
        self._frozen_streak = 0
        self._cutscene_streak = 0
        self._menu_streak = 0
        self._health_streak = 0
        self._post_modal_cooldown = 0
        self._modal_suppress = 0
        self._fluid_probe_ticks = 0
        self._prev_modal = False
        self._last_modal_btn = -1
        self._last_modal_pdiff_base = 0.0
        self._last_interact_btn = -1
        self._last_interact_age = 99
        self._prev_ind_curves: np.ndarray | None = None
        self._ind_hist: list[np.ndarray] = []
        self._health_idx = -1
        self._resource_idx = -1
        self._objective_idx = -1
        if self.indicators is not None:
            for j, role in enumerate(self.indicators.roles):
                if role == "health" and self._health_idx < 0:
                    self._health_idx = j
                elif role == "resource" and self._resource_idx < 0:
                    self._resource_idx = j
                elif role == "objective" and self._objective_idx < 0:
                    self._objective_idx = j

    def best_confirm_btn(self) -> int:
        """UCB1 causal bandit over non-camera buttons (favors verified dialog/page advances, zero mod-N lockups)."""
        cands = [b for b in range(self.nb) if self.allowed[b] and b not in self.cam_btns]
        if not cands:
            return -1
        tot = float(sum(self.confirm_tries[b] for b in cands))
        has_verified = any(float(self.confirm_hits[b]) >= 0.40 for b in cands)
        # Exploit once a causal modal-dismiss/page-advance button is verified; keep full exploration until then
        c_exp = 0.04 if has_verified else 0.55
        scores = []
        for b in cands:
            tr = float(self.confirm_tries[b])
            ht = float(self.confirm_hits[b])
            prior = 0.25 if (b == self.jump_btn and tr < 3.0) else 0.0
            ucb = (ht + 0.05) / (tr + 1.05) + c_exp * math.sqrt(math.log(tot + 2.0) / (tr + 1.0)) + prior
            scores.append(ucb)
        return cands[int(np.argmax(scores))]

    def best_interact_btn(self) -> int:
        """Select interact button from empirical causal success (excluding cam buttons & prioritizing non-jump)."""
        non_jump = [b for b in range(self.nb) if self.allowed[b] and b not in self.cam_btns and b != self.jump_btn]
        cands = non_jump if non_jump else [b for b in range(self.nb) if self.allowed[b] and b not in self.cam_btns]
        if not cands:
            return -1
        if float(self.interact_hits.max()) >= 1.0:
            rates = [(self.interact_hits[b] + 0.2) / (self.interact_tries[b] + 1.0) for b in cands]
            return cands[int(np.argmax(rates))]
        return cands[self._interact_probe_idx % len(cands)]

    def suppress_closeup(self, ticks: int = 45):
        """Suppress false modal triggers after live body motion or ineffective confirm."""
        self._modal_suppress = max(self._modal_suppress, int(ticks))
        self._frozen_streak = 0
        self._cutscene_streak = 0
        self._menu_streak = 0

    def step(self, frame_rgb: np.ndarray, st: SpatialState3D, prev_pad: np.ndarray | None = None) -> dict:
        """Update pure-pixel modal, HUD-indicator, fluid, and causal button discovery signals."""
        pdiff = 0.0
        has_prev_frame = self._prev_frame is not None
        if has_prev_frame and not st.is_fade:
            pdiff = float(
                np.abs(frame_rgb[::4, ::4].astype(np.float32) - self._prev_frame[::4, ::4].astype(np.float32)).mean()
            )
        if not st.is_fade:
            self._prev_frame = frame_rgb.copy()

        # 1. Pure-pixel self-discovered HUD Indicators (< 0.3 ms GPU!)
        health_alert = False
        health_event = False
        resource_visible = False
        resource_event = False
        objective_event = False
        if self.indicators is not None and not st.is_fade:
            cv = self.indicators.measure(frame_rgb[None])[0].cpu().numpy()
            if self._health_idx >= 0:
                hm = self.indicators.markers[self._health_idx]
                health_alert = bool(cv[self._health_idx] >= float(hm["threshold"]))
                if self._prev_ind_curves is not None and cv[self._health_idx] >= float(hm["threshold"]):
                    if self._prev_ind_curves[self._health_idx] < float(hm["threshold"]):
                        health_event = True
            if self._resource_idx >= 0:
                rm = self.indicators.markers[self._resource_idx]
                resource_visible = bool(cv[self._resource_idx] >= float(rm["threshold"]) * 0.45)
                if (
                    self._prev_ind_curves is not None
                    and abs(float(cv[self._resource_idx] - self._prev_ind_curves[self._resource_idx])) > 0.12
                ):
                    if resource_visible:
                        resource_event = True
            if self._objective_idx >= 0 and self._prev_ind_curves is not None:
                if abs(float(cv[self._objective_idx] - self._prev_ind_curves[self._objective_idx])) > 0.12:
                    objective_event = True
            self._prev_ind_curves = cv.copy()

        # 2. Universal Fluid / Sustained Environmental Hazard detection:
        # Either health indicator active on open flat plane OR sustained continuous health alert (>= 8 ticks)
        # (catches underwater / near-wall swimming where walkable_mask drops below 0.70!)
        if health_alert and not st.is_fade:
            self._health_streak += 1
        elif not st.is_fade:
            self._health_streak = 0
        walk_frac = float(st.walkable_mask.mean()) if (not st.is_fade and st.valid_mask.any()) else 0.0
        in_fluid = bool(
            (not st.is_fade)
            and health_alert
            and ((walk_frac >= 0.70 and st.wall_ahead_dist_m > 2.6) or self._health_streak >= 8)
        )
        # Online causal vertical-rise calibration in fluid: learn whether stick-back or stick-fwd raises ego_dy!
        fluid_escape_dir = 0  # 0 = back (pull), 1 = forward (push)
        if in_fluid:
            if prev_pad is not None:
                sv = stick_vec(int(prev_pad[0]))
                if sv[1] < -0.3:
                    self.fluid_dy_sum[0] += float(st.ego_dy_world)
                    self.fluid_dy_cnt[0] += 1.0
                elif sv[1] > 0.3:
                    self.fluid_dy_sum[1] += float(st.ego_dy_world)
                    self.fluid_dy_cnt[1] += 1.0
            if self.fluid_dy_cnt[0] < 6.0 or self.fluid_dy_cnt[1] < 6.0:
                self._fluid_probe_ticks += 1
                # Pull away from newly entered hazard first (safer universal prior), then probe forward if still stuck
                fluid_escape_dir = 0 if (self.fluid_dy_cnt[0] < 6.0 and self._fluid_probe_ticks <= 8) else 1
            else:
                m0 = self.fluid_dy_sum[0] / max(self.fluid_dy_cnt[0], 1.0)
                m1 = self.fluid_dy_sum[1] / max(self.fluid_dy_cnt[1], 1.0)
                fluid_escape_dir = 0 if m0 >= m1 - 0.02 else 1
        else:
            self._fluid_probe_ticks = 0

        # 3. Universal Modal / Dialog / Menu Controllability Collapse Detector
        stick_pushed = False
        pressed_btns = []
        if prev_pad is not None:
            stick_pushed = float(stick_vec(int(prev_pad[0]))[2]) >= 0.45
            pressed_btns = [b for b in range(self.nb) if prev_pad[1 + b] > 0]

        if self._modal_suppress > 0:
            self._modal_suppress -= 1
        live_vertical = bool(abs(float(st.ego_dy_world)) >= 0.08 or float(st.ego_airborne_prob) >= 0.35)
        is_menu = bool((not st.is_fade) and walk_frac < 0.045 and (not live_vertical) and self._modal_suppress <= 0)
        if is_menu:
            self._menu_streak += 1
        else:
            self._menu_streak = 0

        # World frozen despite commanded stick/button input OR close-up NPC/dialog cutscene camera (walk_frac < 0.24).
        # Completely static pixels (pdiff < 0.85) under commanded input override single-tick depth-estimation noise!
        any_cmd = bool(stick_pushed or pressed_btns)
        pixel_frozen = bool(
            any_cmd
            and (not st.is_fade)
            and (not st.scene_cut)
            and (not live_vertical)
            and has_prev_frame
            and pdiff < 0.85
        )
        world_frozen = bool(
            pixel_frozen
            or (
                (not st.is_fade)
                and (not st.scene_cut)
                and st.ego_speed_xz < 0.07
                and (not live_vertical)
                and abs(st.cam_dyaw_deg) < 1.4
                and pdiff < 3.8
            )
        )
        # Agency-loss cutscene detector: body frozen while camera sweeps without any camera button pressed!
        no_cam_btn = not any(b in self.cam_btns for b in pressed_btns)
        uncommanded_cam = (abs(float(st.cam_dyaw_deg)) > 3.5 or abs(float(st.cam_dpitch_deg)) > 2.5) and no_cam_btn
        body_frozen_cut = bool(
            (not st.is_fade) and (not st.scene_cut) and st.ego_speed_xz < 0.06 and (not live_vertical)
        )
        if body_frozen_cut and uncommanded_cam and (stick_pushed or self._cutscene_streak > 0):
            self._cutscene_streak += 1
        else:
            self._cutscene_streak = 0
        in_cutscene = bool(self._cutscene_streak >= 2)

        closeup_dialog = bool(world_frozen and walk_frac < 0.24 and self._modal_suppress <= 0)
        if world_frozen and (
            stick_pushed or pixel_frozen or closeup_dialog or (self._frozen_streak > 0 and self._modal_suppress <= 0)
        ):
            self._frozen_streak += 1
        else:
            self._frozen_streak = 0

        is_modal = bool(self._menu_streak >= 2 or self._frozen_streak >= 4)

        # Credit causal button discovery when leaving modal state or advancing a multi-page dialog!
        if self._prev_modal and (not is_modal or st.scene_cut or pdiff > 6.0):
            if 0 <= self._last_modal_btn < self.nb:
                self.confirm_hits[self._last_modal_btn] += 1.0
            self._post_modal_cooldown = 14
            self._last_modal_btn = -1
        else:
            if self._prev_modal and is_modal and pdiff > 1.6 and 0 <= self._last_modal_btn < self.nb:
                # Multi-page dialog text advance: credit partial hit so true confirm button stays selected!
                self.confirm_hits[self._last_modal_btn] += 0.45
                self._last_modal_btn = -1
            if is_modal and pressed_btns:
                for b in pressed_btns:
                    if b not in self.cam_btns:
                        self.confirm_tries[b] += 1.0
                        self._last_modal_btn = b

        if self._last_interact_age <= 5:
            if is_modal or resource_event or objective_event or st.scene_cut:
                if 0 <= self._last_interact_btn < self.nb:
                    self.interact_hits[self._last_interact_btn] += 1.0
                self._last_interact_age = 99
            else:
                self._last_interact_age += 1
        if (not is_modal) and pressed_btns:
            for b in pressed_btns:
                if b not in self.cam_btns and b != self.jump_btn:
                    self.interact_tries[b] += 1.0
                    self._last_interact_btn = b
                    self._last_interact_age = 0
                    if self.interact_tries[b] >= 4.0 and self.interact_hits[b] < 1.0:
                        self._interact_probe_idx += 1

        if self._post_modal_cooldown > 0:
            self._post_modal_cooldown -= 1
        self._prev_modal = is_modal

        return dict(
            pdiff=pdiff,
            walk_frac=walk_frac,
            is_menu=is_menu,
            is_modal=is_modal,
            in_cutscene=in_cutscene,
            post_modal_cd=self._post_modal_cooldown,
            health_alert=health_alert,
            health_event=health_event,
            in_fluid=in_fluid,
            fluid_escape_dir=fluid_escape_dir,
            resource_visible=resource_visible,
            resource_event=resource_event,
            objective_event=objective_event,
            confirm_btn=self.best_confirm_btn(),
            interact_btn=self.best_interact_btn(),
        )


def verify_subgoal_outcome(
    start_pos_w: np.ndarray,
    end_pos_w: np.ndarray,
    max_dist_from_start: float,
    start_room_depth: int,
    end_room_depth: int,
    transition: str,
    ticks_elapsed: int,
    mean_blk: float,
    had_hazard: bool,
    had_resource: bool,
    had_objective: bool,
    cleared_modal: bool,
    novelty_gain: float,
    arrived: bool,
    mode: str,
) -> tuple[str, float, bool]:
    """Pure-pixel + 3D-geometry causal verifier for a completed subgoal (H1/H6 strict).

    Returns: (reason, reward, is_progress)
    """
    if had_objective:
        return "objective_gain", 4.0, True
    if transition == "deeper" or end_room_depth > start_room_depth:
        return "room_deeper", 3.0, True
    if transition == "backtrack" or end_room_depth < start_room_depth:
        return "backtrack", -1.8, False
    if cleared_modal:
        return "modal_cleared", 0.9, True
    if had_resource:
        return "resource_gain", 0.8, True
    if had_hazard:
        return "hazard", -1.2, False

    net_xz = math.hypot(float(end_pos_w[0] - start_pos_w[0]), float(end_pos_w[2] - start_pos_w[2]))
    dy = float(end_pos_w[1] - start_pos_w[1])

    if mode == "look":
        return ("looked", 0.15, True) if arrived else ("look_incomplete", -0.2, False)
    if mode == "confirm":
        return ("no_modal_effect", -0.35, False)

    # Slid-back invariant: moved away significantly (> 2.2m) then snapped/slid back near start (< 1.4m)!
    if max_dist_from_start > 2.2 and net_xz < 1.35 and ticks_elapsed >= 12:
        return "slid_back", -0.8, False

    if novelty_gain >= 2.8 or dy >= 0.75:
        return "frontier_advance", 0.40 + 0.10 * max(0.0, min(dy, 2.0)), True
    if arrived and mean_blk < 0.55:
        return "arrived", 0.25, True
    if net_xz < 0.95 and (mean_blk > 0.52 or ticks_elapsed >= 20):
        return "blocked", -0.8, False
    if net_xz >= 1.5 and mean_blk < 0.55:
        return "moved", 0.15, True
    return "stalled", -0.4, False


def relative_vector_now(st: SpatialState3D, target_world: np.ndarray) -> np.ndarray:
    """Convenience wrapper converting a stored room-world point to st's current gravity frame."""
    return world_to_grav(st, np.asarray(target_world, dtype=np.float32) - st.ego_pos_world)
