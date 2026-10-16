import multiprocessing as mp
import os
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import vizdoom as vzd

from couch.adapter.base import stick_dir
from couch.adapter.sm64_process import kill_children_with_parent
from couch.configs import load

B, V = vzd.Button, vzd.GameVariable
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
KEYS = [B.MOVE_FORWARD_BACKWARD_DELTA, B.TURN_LEFT_RIGHT_DELTA, B.MOVE_LEFT_RIGHT_DELTA, B.LOOK_UP_DOWN_DELTA, B.ATTACK, B.USE, B.SELECT_NEXT_WEAPON]
MOVE, TURN, STRAFE, LOOK = (0.0, 25.0, 50.0), (0.0, 1.758, 7.031), 40.0, 2.0
VARS = [V.POSITION_X, V.POSITION_Y, V.POSITION_Z, V.ANGLE, V.PITCH, V.VELOCITY_X, V.VELOCITY_Y, V.VELOCITY_Z, V.HEALTH, V.ARMOR, V.FRAGCOUNT, V.KILLCOUNT,
        V.DEATHCOUNT, V.HITCOUNT, V.HITS_TAKEN, V.DAMAGECOUNT, V.DAMAGE_TAKEN, V.SELECTED_WEAPON, V.SELECTED_WEAPON_AMMO, V.DEAD, V.ON_GROUND,
        *(getattr(V, f"AMMO{i}") for i in range(10)), *(getattr(V, f"WEAPON{i}") for i in range(10))]
FLAT = ("x", "y", "z", "angle", "pitch", "vx", "vy", "vz", "health", "armor", "frags", "kills", "deaths", "hits", "hits_taken", "damage", "damage_taken", "weapon", "ammo", "dead", "on_ground")
TELEM = np.dtype([("tick", "<u4"), ("match", "<u2"), ("life", "<u2"), *((k, "<f4") for k in FLAT[:8]), *((k, "<i4") for k in FLAT[8:]),
                  ("ammos", "<i4", 10), ("weapons", "u1", 10), ("foes", "u1")])
FOES = {"DoomPlayer", "Zombieman", "ShotgunGuy", "ChaingunGuy", "DoomImp", "Demon", "Spectre", "LostSoul", "Cacodemon", "HellKnight", "BaronOfHell",
        "Arachnotron", "PainElemental", "Revenant", "Fatso", "Archvile", "SpiderMastermind", "Cyberdemon", "WolfensteinSS", "MarineChainsawVzd"}
CTX = mp.get_context("spawn")


def action(pad, buttons=BUTTONS):
    ux, uy, ring = stick_dir(int(pad[0]))
    on = defaultdict(float, {k: float(v > 0) for k, v in zip(buttons, pad[1:], strict=True)})
    return [MOVE[ring] * uy, TURN[ring] * ux, STRAFE * (on["C_RIGHT"] - on["C_LEFT"]), LOOK * (on["C_UP"] - on["C_DOWN"]), on["A"], on["B"], on["Z"]]


class Doom:
    def __init__(self, seed, cfg, buttons=BUTTONS, ini=None):
        g = self.g = vzd.DoomGame()
        g.set_doom_scenario_path(os.path.join(vzd.scenarios_path, cfg["wad"]))
        g.set_doom_map(cfg["map"])
        g.set_doom_skill(cfg["skill"])
        g.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_render_hud(True)
        g.set_render_messages(True)
        g.set_window_visible(False)
        g.set_sound_enabled(False)
        g.set_mode(vzd.Mode.PLAYER)
        g.set_episode_timeout(round(cfg["minutes"] * 60 * 35))
        g.set_labels_buffer_enabled(True)
        g.set_available_buttons(KEYS)
        g.set_available_game_variables(VARS)
        g.add_game_args(cfg["args"])
        if ini is not None:
            Path(ini).parent.mkdir(parents=True, exist_ok=True)
            g.set_doom_config_path(str(ini))
        g.set_seed(seed % 2 ** 32)
        g.init()
        self.bots, self.buttons, self.k, self.match, self.life = cfg["bots"], tuple(buttons), 0, 0, 0
        self.add_bots()

    def add_bots(self):
        for _ in range(self.bots):
            self.g.send_game_command("addbot")
        self.state = self.g.get_state()

    def step(self, pad):
        dead = self.g.is_player_dead()
        self.g.make_action(action(pad, self.buttons), (self.k + 1) * 35 // 10 - self.k * 35 // 10)
        self.k += 1
        if self.g.is_episode_finished():
            self.g.new_episode()
            self.match, self.life = self.match + 1, self.life + 1
            self.add_bots()
            return True
        self.state = self.g.get_state() or self.state
        if dead and not self.g.is_player_dead():
            self.life += 1
            return True
        return False

    def frame(self):
        return self.state.screen_buffer

    def row(self):
        v, out = self.state.game_variables, np.zeros((), TELEM)
        out["tick"], out["match"], out["life"] = self.g.get_episode_time(), self.match, self.life
        for i, k in enumerate(FLAT):
            out[k] = np.clip(v[i], -2 ** 31, 2 ** 31 - 1)
        out["ammos"], out["weapons"] = np.clip(v[len(FLAT):len(FLAT) + 10], -2 ** 31, 2 ** 31 - 1), v[len(FLAT) + 10:] > 0
        out["foes"] = min(255, sum(lb.object_name in FOES and abs(lb.object_position_x - v[0]) + abs(lb.object_position_y - v[1]) > 1 for lb in self.state.labels))
        return out

    def close(self):
        self.g.close()


def _views(fb, tb, ab, db, n):
    return np.frombuffer(fb, np.uint8).reshape(n, 240, 320, 3), np.frombuffer(tb, TELEM), np.frombuffer(ab, np.int32).reshape(n, -1), np.frombuffer(db, np.bool_)


FAILS = (vzd.ViZDoomUnexpectedExitException, vzd.ViZDoomIsNotRunningException, vzd.ViZDoomErrorException, vzd.SharedMemoryException, vzd.MessageQueueException)


def _work(lo, hi, n, run_dir, seed, cfg, buttons, bufs, conn):
    kill_children_with_parent(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    frames, telem, acts, dones = _views(*bufs, n)
    t0, games = time.perf_counter(), []
    try:
        for i in range(lo, hi):
            games.append(Doom(seed + (i << 16), cfg, buttons, Path(run_dir) / f"sim{i}" / "_vizdoom.ini"))
        for i, g in zip(range(lo, hi), games):
            frames[i], telem[i] = g.frame(), g.row()
        first = True
        conn.send(time.perf_counter() - t0)
        restarts = 0
        while conn.recv() is not None:
            now = time.perf_counter()
            for j, i in enumerate(range(lo, hi)):
                try:
                    dones[i] = games[j].step(acts[i]) or first
                    frames[i], telem[i] = games[j].frame(), games[j].row()
                except FAILS as error:
                    print(f"doom game {i} failed ({error!r}); restarting in place", flush=True)
                    old = games[j]
                    try:
                        old.close()
                    except Exception:
                        pass
                    restarts += 1
                    games[j] = Doom(seed + (i << 16) + restarts, cfg, buttons, Path(run_dir) / f"sim{i}" / "_vizdoom.ini")
                    games[j].match, games[j].life = old.match + 1, old.life + 1
                    frames[i], telem[i], dones[i] = games[j].frame(), games[j].row(), True
            first = False
            conn.send(time.perf_counter() - now)
    finally:
        for g in games:
            g.close()


class DoomFleet:
    def __init__(self, n, run_dir, seed, shards, buttons=BUTTONS, gpus=None, framebuffer=(320, 240), **over):
        if tuple(framebuffer) != (320, 240):
            raise ValueError("the Doom adapter renders 320x240")
        cfg = load("doom")["adapter"] | over
        self.n, self.buttons, self.factors, self.frame_hw = n, tuple(buttons), [25] + [2] * len(buttons), (240, 320)
        bufs = (mp.RawArray("B", n * 240 * 320 * 3), mp.RawArray("B", n * TELEM.itemsize), mp.RawArray("i", n * (1 + len(buttons))), mp.RawArray("B", n))
        self.frames, self._telem, self._acts, self._dones = _views(*bufs, n)
        cuts = np.linspace(0, n, min(shards, n) + 1).astype(int)
        self.conns, self.procs = [], []
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            a, b = mp.Pipe()
            p = CTX.Process(target=_work, args=(lo, hi, n, str(run_dir), seed, cfg, self.buttons, bufs, b), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.boot_s = self._recv()

    def _recv(self):
        out = []
        for c in self.conns:
            if not c.poll(300):
                raise TimeoutError("Doom shard did not answer in 300 s")
            out.append(c.recv())
        return out

    def send(self, actions):
        self._acts[:] = actions
        for c in self.conns:
            c.send(-1)

    def recv(self):
        self.work_s = self._recv()
        return self.frames

    def step(self, actions):
        self.send(actions)
        return self.recv()

    def dones(self):
        return self._dones.copy()

    def live(self):
        return np.ones(self.n, bool)

    def telem(self):
        return self._telem.copy()

    def latency_ms(self):
        return None

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except OSError:
                pass
        for p in self.procs:
            p.join(30)
            if p.is_alive():
                p.kill()
                p.join()


def make(n, run_dir, seed, **kw):
    return DoomFleet(n, run_dir, seed, kw.pop("shards", min(8, n)), **kw)
