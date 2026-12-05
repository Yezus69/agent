from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from couch.configs import load as load_cfg

ROOT = Path(__file__).resolve().parents[2]


def _decode_digits_vec(d_arr: np.ndarray) -> np.ndarray:
    n, s = d_arr.shape
    out = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        v, cnt, ok = 0, 0, True
        ended = False
        for j in range(s):
            c = int(d_arr[i, j])
            if c == 10:
                ended = True
            elif ended:
                ok = False
                break
            else:
                v = v * 10 + c
                cnt += 1
        if ok and cnt > 0:
            out[i] = v
    return out


class FastGpuHud:
    """Pure-pixel GPU HUD sense (<1.2 ms amortized, H1 & H6 strict)."""

    def __init__(self, game: str, n: int, device: torch.device, hud_stride: int = 2, meter_stride: int = 4):
        self.game = str(game)
        self.n = int(n)
        self.device = torch.device(device)
        self.hud_stride = max(1, int(hud_stride))
        self.meter_stride = max(1, int(meter_stride))
        self.t = 0
        self._pool = ThreadPoolExecutor(max_workers=4)

        if self.game == "doom":
            from couch.adapter.doom_senses import DoomEventTracker, DoomHudReader

            self.reader = DoomHudReader()
            self.trk = DoomEventTracker(self.n)
        else:
            from couch.agent.hud import Ledger, MeterReader, Pain, Reader, SCENES, SHOWN, split

            self._split = split
            self._scenes = SCENES
            self._shown = SHOWN
            cfg = load_cfg("sm64")["senses"]
            sdir = ROOT / cfg["dir"]
            self.counters = Reader(str(sdir / cfg["reader"]), self.device)
            self.lives_rd = Reader(str(sdir / cfg["lives"]), self.device)
            self.meter = MeterReader(str(ROOT / cfg["meter"])) if cfg.get("meter") else None
            self.ledger = Ledger(self.n, hold=3, star_hold=5, star_sure=30, calibrate=80)
            self.pain = Pain(self.n, hold=2, need=2)
            self.prev_lives = np.full(self.n, -1, dtype=np.int32)
            self.lives_run = np.zeros(self.n, dtype=np.int32)
            self.lives_cand = np.full(self.n, -1, dtype=np.int32)

            self._c_coins = np.full(self.n, -1, dtype=np.int32)
            self._c_stars = np.full(self.n, -1, dtype=np.int32)
            self._c_lives = np.full(self.n, -1, dtype=np.int32)
            self._c_text = np.zeros(self.n, dtype=bool)
            self._c_shown = np.zeros((self.n, 4), dtype=bool)
            self._c_health = np.full(self.n, -1.0, dtype=np.float32)

    def close(self):
        self._pool.shutdown(wait=False)

    def reset(self, mask: np.ndarray | None = None):
        m = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if self.game == "doom":
            self.trk.reset(m)
        else:
            self.ledger.reset(m)
            self.prev_lives[m] = -1
            self.lives_run[m] = 0
            self.lives_cand[m] = -1
            self._c_coins[m] = -1
            self._c_stars[m] = -1
            self._c_lives[m] = -1
            self._c_text[m] = False
            self._c_shown[m] = False
            self._c_health[m] = -1.0

    @torch.no_grad()
    def _eval_reader_gpu(self, head: nn.Module, frames_gpu: torch.Tensor) -> dict[str, np.ndarray]:
        amp_on = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            logits = head(frames_gpu)
        parts = self._split(logits.float())
        a = {k: v.argmax(-1).cpu().numpy() for k, v in parts.items()}
        out = {
            "coins": _decode_digits_vec(a["coins"]),
            "stars": _decode_digits_vec(a["stars"]),
            "lives": _decode_digits_vec(a["lives"]),
            "text": a["text"].astype(bool),
            "scene": a["scene"],
            "shown": a["shown"].astype(bool),
        }
        menu_i = self._scenes.index("menu")
        for field in ("coins", "stars"):
            vis = out["shown"][:, self._shown.index(field)] & (out["scene"] != menu_i)
            out[field] = np.where(vis, out[field], -1)
        return out

    def _eval_meter_parallel(self, frames_np: np.ndarray) -> np.ndarray:
        n = len(frames_np)
        if n <= 8:
            return np.asarray(self.meter(frames_np), dtype=np.float32)
        splits = np.array_split(np.arange(n), 4)
        futs = [self._pool.submit(self.meter, frames_np[idx]) for idx in splits if len(idx)]
        return np.concatenate([np.asarray(f.result(), dtype=np.float32) for f in futs], axis=0)

    def step(
        self,
        frames_np: np.ndarray,
        frames_gpu: torch.Tensor,
        first: np.ndarray,
        is_fade: np.ndarray,
    ) -> dict[str, np.ndarray]:
        self.t += 1
        first = np.asarray(first, dtype=bool)
        is_fade = np.asarray(is_fade, dtype=bool)

        obj_pos = np.zeros(self.n, dtype=np.float32)
        obj_neg = np.zeros(self.n, dtype=np.float32)
        prog_pos = np.zeros(self.n, dtype=np.float32)
        hurt = np.zeros(self.n, dtype=np.float32)
        dead = np.zeros(self.n, dtype=bool)
        text_box = np.zeros(self.n, dtype=bool)
        stage_hud = np.zeros(self.n, dtype=bool)
        health_vis = np.zeros(self.n, dtype=bool)
        health_val = np.full(self.n, -1.0, dtype=np.float32)

        if self.game == "doom":
            rd = self.reader(frames_np)
            stage_hud = ~is_fade
            h_arr = np.asarray(rd.get("health", np.full(self.n, -1.0)), dtype=np.float32)
            health_vis = (h_arr >= 0) & (~is_fade)
            health_val = h_arr
            res = self.trk.step(self.t, rd, first)
            for _, b in res["deaths"]:
                dead[b] = True
            for _, b, ev_i, amt in res["events"]:
                if ev_i == 0:
                    if amt > 0:
                        obj_pos[b] += amt
                    elif amt < 0:
                        obj_neg[b] += abs(amt)
                elif ev_i == 1:
                    prog_pos[b] += amt
                elif ev_i == 2:
                    hurt[b] += amt
            return {
                "obj_pos": obj_pos,
                "obj_neg": obj_neg,
                "prog_pos": prog_pos,
                "hurt": hurt,
                "dead": dead,
                "text_box": text_box,
                "stage_hud": stage_hud,
                "health_vis": health_vis,
                "health_val": health_val,
            }

        self.ledger.reset(first)
        if first.any():
            self.prev_lives[first] = -1
            self.lives_run[first] = 0
            self.lives_cand[first] = -1

        if (self.t % self.hud_stride == 1) or (self.hud_stride == 1) or first.any():
            rd = self._eval_reader_gpu(self.counters.head, frames_gpu)
            lrd = self._eval_reader_gpu(self.lives_rd.head, frames_gpu)
            self._c_coins = rd["coins"]
            self._c_stars = rd["stars"]
            self._c_text = rd["text"]
            self._c_shown = rd["shown"]
            self._c_lives = lrd["lives"]

        text_box = self._c_text.copy()
        visible = self._c_shown[:, 1] & (~is_fade)
        stage_hud = visible

        evs = self.ledger.step(self.t, self._c_coins, self._c_stars, visible, is_fade)
        for b, _, kind, amt in evs:
            if kind == "coin":
                prog_pos[b] += float(amt)
            else:
                obj_pos[b] += float(amt)

        if self.meter is not None and ((self.t % self.meter_stride == 1) or (self.meter_stride == 1) or first.any()):
            lv = self._eval_meter_parallel(frames_np)
            self._c_health = lv
            lost, _ = self.pain.step(lv, first, is_fade)
            for b in np.flatnonzero(lost > 0):
                hurt[b] += float(lost[b])
        elif self.meter is not None and first.any():
            self.pain.step(np.full(self.n, -1.0, dtype=np.float32), first, is_fade)

        health_val = self._c_health.copy()
        health_vis = (health_val >= 0.0) & (~is_fade)

        lvs = self._c_lives
        for b in range(self.n):
            if first[b]:
                continue
            v = int(lvs[b]) if (not is_fade[b]) else -1
            if v < 0:
                continue
            if v == self.lives_cand[b]:
                self.lives_run[b] += 1
            else:
                self.lives_cand[b] = v
                self.lives_run[b] = 1
            if self.lives_run[b] >= 5:
                if self.prev_lives[b] >= 0 and v == self.prev_lives[b] - 1:
                    dead[b] = True
                self.prev_lives[b] = v

        return {
            "obj_pos": obj_pos,
            "obj_neg": obj_neg,
            "prog_pos": prog_pos,
            "hurt": hurt,
            "dead": dead,
            "text_box": text_box,
            "stage_hud": stage_hud,
            "health_vis": health_vis,
            "health_val": health_val,
        }
