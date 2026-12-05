from collections import deque
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.tri_eye import TriEye
from couch.brain.triad.memory import (
    GRID_H,
    GRID_W,
    MODES,
    EpisodicWorkingMemory,
    PatchTracker,
    PixelOutcomeSensor,
)
from couch.brain.triad.motor import STILL, apply_button_hygiene, steer_to_cells
from couch.brain.triad.system1 import TriadNet, mode_directional_prior

DEFAULT_S2_URL = "http://127.0.0.1:8792/v1"
DEFAULT_S2_MODEL = "Qwen/Qwen4-35B-A3B-FP8"


class _NullBelief:
    def reset(self):
        pass

    def record_outcome(self, *args, **kwargs):
        pass

    def update_from_reply(self, *args, **kwargs):
        pass


def _make_sensor_note(
    mode_str: str,
    tx: float,
    ty: float,
    conf: float,
    depth_n: np.ndarray,
    text_box: bool,
    stage_hud: bool,
    health_vis: bool,
    fam: float,
    just_entered_s: float = -1.0,
) -> str:
    # Summarize 3D depth openness across left / center / right sectors (pure pixels from Depth-Anything-V2)
    mid = depth_n[4:11]  # horizon band (7, 20); higher values = closer wall, lower = open distance
    d_l = float(mid[:, :6].mean())
    d_c = float(mid[:, 7:13].mean())
    d_r = float(mid[:, 14:].mean())
    parts = [
        f"depth_closeness(L={d_l:+.2f},C={d_c:+.2f},R={d_r:+.2f}; lower=more_open)",
        f"stage_hud={'YES' if stage_hud else 'NO'}",
        f"dialog={'YES' if text_box else 'NO'}",
        f"health_meter={'SHOWN' if health_vis else 'hidden'}",
        f"view_familiarity={fam:.2f}",
    ]
    if just_entered_s >= 0.0:
        parts.append(
            f"JUST_ENTERED_NEW_AREA ({just_entered_s:.1f}s ago): move AWAY from the entrance doorway you just came through and explore DEEPER INSIDE this new room/area!"
        )
    if health_vis and (not stage_hud):
        parts.append("health_meter=SHOWN_IN_HUB (if character is actually swimming in water on screen, pick JUMP_TO onto nearest dry shore; if on dry land, navigate normally)")
    if conf > 0.0:
        parts.append(f"tracked_prev=({tx:.2f},{ty:.2f}) conf={conf:.2f} mode={mode_str}")
    return " | ".join(parts)


class TriadArm:
    """Unified 3-Timescale Real-Time Agent (System 1 + Working Memory + Async Local System 2).

    Compatible directly with scripts/gate.py (--mode rt and --mode lockstep).
    - use_s2=True: full 3-timescale agent (GPU 0/1 System 1 >=10-60 Hz + GPU 2 async Qwen4, $0, non-blocking).
    - use_s2=False: solo autonomous System 1 + Working Memory (0 LLM, tests compiled weights).
    """

    def __init__(
        self,
        ckpt=None,
        buttons=(),
        allowed=None,
        device="cuda:0",
        seed=0,
        game="sm64",
        use_s2: bool | None = None,
        s2_url: str = DEFAULT_S2_URL,
        s2_model: str = DEFAULT_S2_MODEL,
        enable_thinking: bool = False,
        reasoning_effort: str = "low",
        net: TriadNet | None = None,
        eye: TriEye | None = None,
        res_scale: float = 1.0,
        explore_noise: float = 0.0,
        s2_cadence_ticks: int = 35,
        ptr_ent_thr: float = 0.855,
        fam_thr: float = 0.72,
        s2_cooldown_ticks: int = 10,
    ):
        self.game = str(game)
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.allowed = np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(int(seed))
        self.res_scale = float(res_scale)
        self.explore_noise = float(explore_noise)
        self.s2_cadence_ticks = int(s2_cadence_ticks)
        self.ptr_ent_thr = float(ptr_ent_thr)
        self.fam_thr = float(fam_thr)
        self.s2_cooldown_ticks = int(s2_cooldown_ticks)
        self.gain_x = 1.35

        # Auto-detect whether System 2 is allowed/available (respects --block couch.brain.triad.system2)
        if use_s2 is None:
            try:
                from couch.brain.triad.system2 import AsyncSystem2

                s2_probe = AsyncSystem2(
                    game=self.game,
                    url=s2_url,
                    model=s2_model,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )
                if s2_probe.healthy(timeout=1.5):
                    self.s2 = s2_probe
                    self.use_s2 = True
                else:
                    s2_probe.close()
                    self.s2 = None
                    self.use_s2 = False
            except Exception:
                self.s2 = None
                self.use_s2 = False
        elif use_s2:
            from couch.brain.triad.system2 import AsyncSystem2

            self.s2 = AsyncSystem2(
                game=self.game,
                url=s2_url,
                model=s2_model,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            self.use_s2 = True
        else:
            self.s2 = None
            self.use_s2 = False

        if net is not None:
            self.net = net.to(self.device)
            self.ckpt_btn_map = list(range(self.nb))
        elif ckpt is not None:
            p = Path(ckpt)
            if not p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            data = torch.load(p, map_location="cpu", weights_only=False)
            ckpt_btns = tuple(data["buttons"])
            ch = int(data.get("ch", 96))
            h_dim = int(data.get("h_dim", 256))
            self.net = TriadNet(n_buttons=len(ckpt_btns), ch=ch, h_dim=h_dim).to(self.device).eval()
            missing, unexpected = self.net.load_state_dict(data["model"], strict=True)
            assert not missing and not unexpected, f"Key mismatch: {missing} / {unexpected}"
            self.ckpt_btn_map = [ckpt_btns.index(b) if b in ckpt_btns else -1 for b in self.buttons]
            self.res_scale = float(data.get("res_scale", self.res_scale))
        else:
            self.net = TriadNet(n_buttons=self.nb).to(self.device).eval()
            self.ckpt_btn_map = list(range(self.nb))

        self.eye = eye
        self.n = 0
        self.tick = 0
        self.sensor: PixelOutcomeSensor | None = None
        self.s2_log: list[dict] = []
        self.sync_calibration()

    def sync_calibration(self):
        self.R_np = self.net.polar_R().detach().cpu().numpy().astype(np.float32)
        self.stall_thr = float(self.net.stall_thr.detach().cpu().item())
        if self.sensor is not None:
            self.sensor.stall_thr = self.stall_thr

    def close(self):
        if self.s2 is not None:
            self.s2.close()
        if self.sensor is not None:
            self.sensor.close()

    def _ensure_eye(self, n: int):
        if self.eye is None:
            self.eye = TriEye(self.device, batch_size=n, use_vjepa=False, use_cudagraph=(self.device.type == "cuda"))
        elif self.eye.bs != n:
            self.eye.reset(n)

    def reset(self, n: int):
        self.n = int(n)
        self.tick = 0
        self._ensure_eye(self.n)
        self.eye.reset(self.n)

        if self.sensor is not None:
            self.sensor.close()
        self.sensor = PixelOutcomeSensor(self.game, self.n, self.device, stall_thr=self.stall_thr)
        self.tracker = PatchTracker(self.n, self.device)
        self.mem = EpisodicWorkingMemory(self.n, self.device)
        if self.use_s2:
            from couch.brain.triad.system2 import BeliefLog

            self.beliefs = [BeliefLog() for _ in range(self.n)]
        else:
            self.beliefs = [_NullBelief() for _ in range(self.n)]
        self.frame_hist: list[deque[np.ndarray]] = [deque(maxlen=40) for _ in range(self.n)]

        self.h = self.net.init_hidden(self.n, self.device)
        self.hold_len = np.zeros((self.n, self.nb), dtype=np.int32)
        self.escape_left = np.zeros(self.n, dtype=np.int32)
        self.consec_blocks = np.zeros(self.n, dtype=np.int32)
        self.frozen_cnt = np.zeros(self.n, dtype=np.int32)
        self.scene_enter_tick = np.full(self.n, -999, dtype=np.int32)
        self.scene_enter_cls = torch.zeros(self.n, 768, device=self.device, dtype=torch.float32)
        self.scene_wait_s2 = np.zeros(self.n, dtype=bool)
        self.scene_wait_until = np.zeros(self.n, dtype=np.int32)
        self.free_ticks = np.full(self.n, 100, dtype=np.int32)
        self.escape_sign = np.where((np.arange(self.n) % 2) == 0, 1.0, -1.0).astype(np.float32)
        self.last_s2_req_tick = np.full(self.n, -999, dtype=np.int32)
        self.s2_triggers = {"scene": 0, "event": 0, "dialog": 0, "water": 0, "unfam": 0, "uncert": 0, "ticks": 0}
        self.s2_log.clear()

        # Warm up System 1 network on GPU so tick 0 never spikes
        with torch.inference_mode():
            z_p = torch.zeros(self.n, GRID_H * GRID_W, 768, device=self.device, dtype=torch.float16)
            z_c = torch.zeros(self.n, 768, device=self.device, dtype=torch.float16)
            z_d = torch.zeros(self.n, 4, GRID_H, GRID_W, device=self.device, dtype=torch.float16)
            z_m = torch.zeros(self.n, 3, GRID_H, GRID_W, device=self.device, dtype=torch.float32)
            z_s = torch.zeros(self.n, 12, device=self.device, dtype=torch.float32)
            z_g = torch.zeros(self.n, GRID_H, GRID_W, device=self.device, dtype=torch.float32)
            z_hg = torch.zeros(self.n, device=self.device, dtype=torch.float32)
            z_mi = torch.zeros(self.n, device=self.device, dtype=torch.long)
            _ = self.net(z_p, z_p, z_c, z_d, z_m, z_s, z_g, z_hg, z_mi, self.h)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def warm(self, frames: np.ndarray):
        obs = self.eye.step(frames, first=np.zeros(self.n, dtype=bool))
        _ = obs["cls"]

    def _btn_index(self, name: str) -> int:
        try:
            idx = self.buttons.index(name)
            return idx if self.allowed[idx] else -1
        except ValueError:
            return -1

    @torch.inference_mode()
    def step_full(self, frames: np.ndarray, first: np.ndarray) -> tuple[np.ndarray, dict]:
        """Full 10-60 Hz step returning (pad, rich_info) for both real-time eval and online training."""
        self.tick += 1
        first = np.asarray(first, dtype=bool)
        if first.any():
            ft = torch.as_tensor(first, device=self.device, dtype=torch.bool)
            self.h[ft] = 0.0
            self.hold_len[first] = 0
            self.escape_left[first] = 0
            self.consec_blocks[first] = 0
            self.frozen_cnt[first] = 0
            self.scene_enter_tick[first] = -999
            self.scene_enter_cls[ft].zero_()
            self.scene_wait_s2[first] = False
            self.scene_wait_until[first] = 0
            self.free_ticks[first] = 100
            self.last_s2_req_tick[first] = -999
            for b in np.flatnonzero(first):
                self.beliefs[b].reset()
                self.frame_hist[b].clear()
                if self.s2 is not None:
                    self.s2.reset_body(b)

        for b in range(self.n):
            self.frame_hist[b].append(frames[b].copy())

        # 1. GPU-0 Perception (DINOv3 + Depth-Anything-V2 CUDA graphs)
        obs = self.eye.step(frames, first=first)
        p = obs["p"]
        dp = obs["dp"]
        cls = obs["cls"]
        cls_u = F.normalize(cls.float(), dim=-1)
        depth_map = obs["depth_map"]
        sim4 = obs["sim4"]
        loop_sim = obs["loop_sim"]

        # 2. Fast-Forward Patch Tracker
        track_out = self.tracker.push_and_track(self.tick, p, depth_map[:, 0], first)
        desc_grid = track_out["desc"]

        # 3. Pure-Pixel Outcome Sensor
        frames_gpu = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device, non_blocking=True)
        out_info = self.sensor.step(frames, frames_gpu, cls_u, sim4, loop_sim, first, self.tracker, track_out)
        events = out_info["events"]

        # 4. Update Episodic Working Memory (D087 neural keyframe bank)
        scene_changed_bodies = []
        for b in range(self.n):
            ev = events[b]
            ri = int(np.clip(round(float(self.tracker.cur_r[b])), 0, GRID_H - 1))
            ci = int(np.clip(round(float(self.tracker.cur_c[b])), 0, GRID_W - 1))
            tgt_patch = self.tracker.goal_desc[b] if self.tracker.active[b] else desc_grid[b, ri, ci]
            if ev == "SCENE_CHANGED":
                self.scene_enter_tick[b] = self.tick
                self.scene_enter_cls[b] = cls_u[b].clone()
                self.mem.write_slot(b, self.tick, cls_u[b], tgt_patch, outcome=ev, force=True)
                scene_changed_bodies.append(b)
            elif ev in ("BLOCKED", "DIALOG_LOCKED", "SLID_BACK", "HAZARD_HURT", "HUD_GAIN", "REACHED"):
                self.mem.write_slot(b, self.tick, cls_u[b], tgt_patch, outcome=ev, force=True)
            else:
                # Write routine visit patch (center view) for revisit suppression
                self.mem.write_slot(b, self.tick, cls_u[b], desc_grid[b, GRID_H // 2, GRID_W // 2], outcome="NONE", force=False)

        # Query BEFORE writing backdated (tick-25) doorway revisit slots so m_scene[b,0] reflects true pre-arrival novelty!
        mem_maps, m_scene = self.mem.query(self.tick, cls_u, desc_grid)
        for b in scene_changed_bodies:
            # Mark upper-center & center doorway patches as already-traversed to suppress revolving doors on subsequent ticks
            self.mem.write_slot(b, self.tick - 25, cls_u[b], desc_grid[b, GRID_H // 2, GRID_W // 2], outcome="NONE", force=True)
            self.mem.write_slot(b, self.tick - 25, cls_u[b], desc_grid[b, max(0, GRID_H // 3), GRID_W // 2], outcome="NONE", force=True)

        # Update pure-pixel frozen-screen modal detector (catches boxes/menus missed by text CNN, e.g. Bowser welcome)
        modal_frozen = np.zeros(self.n, dtype=bool)
        for b in range(self.n):
            if (float(sim4[b]) > 0.990) and (not bool(out_info["is_fade"][b])):
                self.frozen_cnt[b] += 1
            else:
                self.frozen_cnt[b] = 0
            modal_frozen[b] = self.frozen_cnt[b] >= 10

        # 5. Poll completed Async System-2 replies (ZERO blocking!)
        s2_events = []
        if self.use_s2 and self.s2 is not None:
            ready = self.s2.poll()
            for b, (req_tick, lat_s, reply) in ready.items():
                self.scene_wait_s2[b] = False
                if not reply.get("ok"):
                    continue
                if reply.get("dead_end") and (reply["mode"] in ("CONFIRM", "RETREAT", "SCAN_LEFT", "SCAN_RIGHT")):
                    ri = int(np.clip(round(float(self.tracker.cur_r[b])), 0, GRID_H - 1))
                    ci = int(np.clip(round(float(self.tracker.cur_c[b])), 0, GRID_W - 1))
                    self.mem.write_slot(b, self.tick, cls_u[b], desc_grid[b, ri, ci], outcome="DIALOG_LOCKED", force=True)
                self.beliefs[b].update_from_reply(reply)
                self.tracker.bind_subgoal(
                    b=b,
                    req_tick=req_tick,
                    mode_str=reply["mode"],
                    x=reply["x"],
                    y=reply["y"],
                    commit_s=reply["commit_s"],
                    target_desc=reply["target_desc"],
                )
                self.sensor.start_subgoal(b, cls_u[b])
                rec = {
                    "t": self.tick,
                    "b": b,
                    "req_t": req_tick,
                    "lag_t": self.tick - req_tick,
                    "lat_s": round(lat_s, 3),
                    "mode": reply["mode"],
                    "x": round(reply["x"], 2),
                    "y": round(reply["y"], 2),
                    "desc": reply["target_desc"],
                    "scene": reply["scene"],
                    "dead_end": reply["dead_end"],
                    "discovery": reply["discovery"],
                    "objective": reply["objective"],
                }
                self.s2_log.append(rec)
                s2_events.append(rec)
            # Re-read tracker heatmap if new goals just bound
            if ready:
                track_out["heatmap"] = self.tracker.last_heatmap
                track_out["tx"] = np.clip((self.tracker.cur_c + 0.5) / GRID_W, 0.0, 1.0).astype(np.float32)
                track_out["ty"] = np.clip((self.tracker.cur_r + 0.5) / GRID_H, 0.0, 1.0).astype(np.float32)
                track_out["active"] = self.tracker.active.copy()
                track_out["mode"] = self.tracker.mode.copy()

        # 6. Process hard outcomes, dialog transitions & escape arcs before System-1 forward pass
        dialog_done = np.zeros(self.n, dtype=bool)
        for b in range(self.n):
            ev = events[b]
            in_hub_water = bool(out_info["hud"]["health_vis"][b]) and (not bool(out_info["hud"]["stage_hud"][b]))
            dialog_now = bool(out_info["text_box"][b]) or bool(modal_frozen[b])

            # Exit CONFIRM early as soon as the dialog/menu has vanished
            if (
                self.tracker.active[b]
                and MODES[int(self.tracker.mode[b])] == "CONFIRM"
                and self.tracker.elapsed[b] >= 6
                and (not dialog_now)
                and (not bool(out_info["is_fade"][b]))
            ):
                self.tracker.clear(b)
                dialog_done[b] = True

            if ev in ("BLOCKED", "SLID_BACK"):
                if self.free_ticks[b] >= 25:
                    self.escape_sign[b] *= -1.0
                    self.consec_blocks[b] = 1
                else:
                    self.consec_blocks[b] = min(4, int(self.consec_blocks[b]) + 1)
                # Escalate smooth turning arc (6 -> 12 -> 18 ticks) to cleanly exit concave walls/corners
                self.escape_left[b] = 6 * int(self.consec_blocks[b])
                self.free_ticks[b] = 0

            if ev != "NONE":
                sub_str = (
                    f"mode={MODES[int(self.tracker.mode[b])]} target=({track_out['tx'][b]:.2f},{track_out['ty'][b]:.2f}) "
                    f"'{self.tracker.desc_str[b]}' dur={self.tracker.elapsed[b]/10.0:.1f}s"
                    if self.tracker.active[b]
                    else "(autonomous)"
                )
                self.beliefs[b].record_outcome(sub_str, ev, float(track_out["tx"][b]), float(track_out["ty"][b]))
                if ev in ("SCENE_CHANGED", "DIALOG_LOCKED", "BLOCKED", "SLID_BACK", "TARGET_LOST", "HAZARD_HURT"):
                    self.tracker.clear(b)

        # 7. GPU-0 System-1 Forward Pass (<1.5 ms) — computes w_auto uncertainty for confidence-gated System 2
        has_goal_t = torch.as_tensor(self.tracker.active, device=self.device, dtype=torch.float32)
        mode_idx_t = torch.as_tensor(self.tracker.mode, device=self.device, dtype=torch.long)
        goal_hm_t = self.tracker.last_heatmap

        net_out = self.net(p, dp, cls, depth_map, mem_maps, m_scene, goal_hm_t, has_goal_t, mode_idx_t, self.h)
        self.h = net_out["h_next"].detach()

        w_auto = net_out["w_auto"]
        log_k = math.log(GRID_H * GRID_W)
        ptr_ent = (-(w_auto * w_auto.clamp_min(1e-8).log()).sum(dim=-1) / log_k).cpu().numpy().astype(np.float32)
        xy_act = net_out["xy_act"].cpu().numpy()  # (B, 2) in [0, 1]
        res_stick = net_out["res_stick"].cpu().numpy()  # (B, 2)
        raw_btn_probs = torch.sigmoid(net_out["btn_logits"]).cpu().numpy()

        # 8. Confidence-Gated / On-Demand Async System-2 Trigger (NEVER overrides confident System 1 on familiar terrain!)
        self.s2_triggers["ticks"] += self.n
        for b in range(self.n):
            ev = events[b]
            in_hub_water = bool(out_info["hud"]["health_vis"][b]) and (not bool(out_info["hud"]["stage_hud"][b]))
            dialog_now = bool(out_info["text_box"][b]) or bool(modal_frozen[b])
            fam = float(m_scene[b, 0].item())
            enter_age = (self.tick - int(self.scene_enter_tick[b])) / 10.0
            sim_enter = float((cls_u[b] * self.scene_enter_cls[b]).sum()) if enter_age <= 15.0 else 0.0
            facing_entry = (0.0 <= enter_age <= 15.0) and (sim_enter > 0.80)
            is_unfam = (self.tick >= 16) and (fam < self.fam_thr)
            is_uncert = float(ptr_ent[b]) > self.ptr_ent_thr

            # Safety timeout for post-SCENE_CHANGED / post-entry-dialog S2 wait pause
            if self.scene_wait_s2[b] and ((self.tick > int(self.scene_wait_until[b])) or dialog_now or self.tracker.active[b]):
                self.scene_wait_s2[b] = False

            # When an active S2 subgoal finishes (REACHED/TIMEOUT), hand back to confident System 1 on familiar terrain!
            subgoal_finished = ev in ("REACHED", "TIMEOUT")
            if subgoal_finished:
                still_needs_s2 = is_unfam or is_uncert or dialog_now or facing_entry
                if still_needs_s2 and self.use_s2 and self.s2 is not None:
                    # Keep tracking smoothly until follow-up S2 reply arrives (no unguided gap on unfamiliar terrain)
                    self.tracker.elapsed[b] = 0
                else:
                    self.tracker.clear(b)

            if not (self.use_s2 and self.s2 is not None) or bool(out_info["is_fade"][b]):
                continue

            urgent_scene = ev == "SCENE_CHANGED"
            urgent_ev = ev in ("BLOCKED", "SLID_BACK", "DIALOG_LOCKED", "HAZARD_HURT")
            urgent_dlg = (dialog_now and not (self.tracker.active[b] and MODES[int(self.tracker.mode[b])] == "CONFIRM")) or bool(dialog_done[b])
            cooldown_ok = (self.tick - int(self.last_s2_req_tick[b])) >= self.s2_cooldown_ticks

            reason = None
            preempt = False
            if urgent_scene:
                reason = "scene"
                preempt = True
            elif urgent_ev and (self.tick - int(self.last_s2_req_tick[b]) >= 4):
                reason = "event"
                preempt = True
            elif urgent_dlg and (self.tick - int(self.last_s2_req_tick[b]) >= 4):
                reason = "dialog"
                preempt = True
            elif (not self.s2.is_busy(b)) and cooldown_ok:
                # On-demand only: when S1 is autonomous (or an S2 subgoal just ended / expired on unfamiliar terrain)
                can_ask = (not self.tracker.active[b]) or subgoal_finished or ((self.tick - int(self.last_s2_req_tick[b])) >= self.s2_cadence_ticks)
                if can_ask:
                    if facing_entry and (not self.tracker.active[b]):
                        reason = "scene"
                    elif is_unfam:
                        reason = "unfam"
                    elif is_uncert:
                        reason = "uncert"

            if reason is not None:
                if preempt:
                    self.s2.reset_body(b)
                if not self.s2.is_busy(b):
                    fh = self.frame_hist[b]
                    if len(fh) >= 20:
                        clip = [fh[-20], fh[-1]]
                    elif len(fh) >= 2:
                        clip = [fh[0], fh[-1]]
                    else:
                        clip = [fh[-1]]
                    dep_np = depth_map[b, 0].float().cpu().numpy()
                    just_ent = enter_age if facing_entry else -1.0
                    note = _make_sensor_note(
                        MODES[int(self.tracker.mode[b])],
                        float(track_out["tx"][b]),
                        float(track_out["ty"][b]),
                        float(track_out["conf"][b]),
                        dep_np,
                        bool(dialog_now),
                        bool(out_info["hud"]["stage_hud"][b]),
                        bool(out_info["hud"]["health_vis"][b]),
                        fam,
                        just_entered_s=just_ent,
                    )
                    prev_xy = (
                        (self.beliefs[b].last_x, self.beliefs[b].last_y)
                        if self.beliefs[b].last_outcome != "START"
                        else None
                    )
                    if self.s2.submit(
                        b=b,
                        req_tick=self.tick,
                        frames_chron=clip,
                        belief=self.beliefs[b],
                        sensor_note=note,
                        prev_xy=prev_xy,
                        prev_failed=self.beliefs[b].last_failed,
                    ):
                        self.last_s2_req_tick[b] = self.tick
                        self.s2_triggers[reason] += 1
                        if (urgent_scene or (bool(dialog_done[b]) and facing_entry)) and (not dialog_now):
                            self.scene_wait_s2[b] = True
                            self.scene_wait_until[b] = self.tick + 16

        # Calibrated Jacobian directional prior + learned neural residual
        vx_prior, vy_prior = mode_directional_prior(
            xy_act[:, 0], xy_act[:, 1], self.tracker.mode, self.tracker.active, self.escape_sign
        )
        vx = np.clip(vx_prior + self.res_scale * res_stick[:, 0], -1.0, 1.0)
        vy = np.clip(vy_prior + self.res_scale * res_stick[:, 1], -1.0, 1.0)

        if self.explore_noise > 0.0:
            vx = np.clip(vx + self.rng.normal(0.0, self.explore_noise, size=self.n).astype(np.float32), -1.0, 1.0)
            vy = np.clip(vy + self.rng.normal(0.0, self.explore_noise, size=self.n).astype(np.float32), -1.0, 1.0)

        # Short gentle lateral turn on hard stall/slide-back (never yank backward off bridges/cliffs!)
        esc = self.escape_left > 0
        if esc.any():
            vx = np.where(esc, self.escape_sign * 0.90, vx)
            vy = np.where(esc, 0.10, vy)
            self.escape_left[esc] -= 1
        self.free_ticks[~esc] += 1

        # Map learned button probabilities + universal dialog/mode intents
        probs = np.zeros((self.n, self.nb), dtype=np.float32)
        for j, cj in enumerate(self.ckpt_btn_map):
            if cj >= 0:
                probs[:, j] = raw_btn_probs[:, cj]

        idx_a = self._btn_index("A")
        idx_b = self._btn_index("B")
        dialog_any = np.zeros(self.n, dtype=bool)
        for b in range(self.n):
            dialog_any[b] = bool(out_info["text_box"][b]) or bool(modal_frozen[b])
            # Advance on-screen dialog / stage-select / modal prompts cleanly (pure pixel HUD + frozen check)
            if dialog_any[b] and idx_a >= 0:
                if (self.tick % 3) == 0:
                    probs[b, idx_a] = max(probs[b, idx_a], 0.95)
            elif self.tracker.active[b]:
                m_str = MODES[int(self.tracker.mode[b])]
                if m_str == "CONFIRM" and idx_a >= 0:
                    if (self.tick % 3) == 0:
                        probs[b, idx_a] = max(probs[b, idx_a], 0.95)
                elif m_str == "JUMP_TO" and idx_a >= 0:
                    # Clean jump taps when approaching target / ledge / painting / shoreline
                    if (self.tracker.elapsed[b] % 6) in (2, 3):
                        probs[b, idx_a] = max(probs[b, idx_a], 0.90)
                elif m_str == "INTERACT":
                    if bool(out_info["text_box"][b]) and idx_a >= 0:
                        probs[b, idx_a] = max(probs[b, idx_a], 0.95)
                    elif idx_b >= 0 and (xy_act[b, 1] > 0.50 or self.tracker.elapsed[b] >= 6):
                        if (self.tracker.elapsed[b] % 5) == 0:
                            probs[b, idx_b] = max(probs[b, idx_b], 0.90)

        btns = apply_button_hygiene(probs, self.allowed, self.buttons, self.hold_len, thr=0.5, max_hold=4)
        cells = steer_to_cells(
            self.R_np,
            vx,
            vy,
            gain_x=1.0,
            btn_any=btns.any(axis=1),
            fallback_x=self.escape_sign,
        )
        # On a brand-new SCENE_CHANGED while S2 inspects the new room (~0.7s), hold still so we never walk back out the entrance!
        if self.scene_wait_s2.any():
            cells = np.where(self.scene_wait_s2, STILL, cells)
        pad = np.concatenate([cells[:, None], btns], axis=1).astype(np.uint8)

        info = {
            "p": p,
            "dp": dp,
            "cls": cls,
            "depth_map": depth_map,
            "mem_maps": mem_maps,
            "m_scene": m_scene,
            "goal_hm": goal_hm_t.clone(),
            "has_goal": has_goal_t.clone(),
            "mode_idx": mode_idx_t.clone(),
            "xy_act": xy_act,
            "ptr_ent": ptr_ent,
            "prior_v": np.stack([vx_prior, vy_prior], axis=-1),
            "exec_v": np.stack([vx, vy], axis=-1),
            "exec_btn": btns.astype(np.float32),
            "value": net_out["value"].cpu().numpy(),
            "events": events,
            "out_info": out_info,
            "s2_events": s2_events,
            "escaped": esc.copy(),
            "scene_wait_s2": self.scene_wait_s2.copy(),
            "dialog_any": dialog_any.copy(),
        }
        return pad, info

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        pad, _ = self.step_full(frames, first)
        return pad

    def observe(self, executed_pad: np.ndarray):
        pass


class TriadSoloArm(TriadArm):
    """Autonomous solo System-1 + Working Memory arm (0 LLM, proves compiled weights under H3)."""

    def __init__(self, *args, **kwargs):
        kwargs["use_s2"] = False
        super().__init__(*args, **kwargs)
