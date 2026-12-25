"""The eyes dropped cold into a game they have never seen. Same spots, same starts, same score and same rule as the eyes of before: run at where the eyes say the mark is, jump when hardly moving.
Only the examiner reads the game's memory: to point, as a finger would, and to score.
Runs in the folder of the old harness: PYTHONPATH=<old code>:<this repository>"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from couch.adapter.base import CELLS
from couch.adapter.fleet import ShardedFleet
from couch.adapter.sm64_unified import SM64_ACTION_BUTTONS, cont_to_stick_cells
from couch.brain.body_place import geometry, load_geometry
from scripts.body_exam import project
from scripts.body_play import stick_dir

from yard.sight import SINH, Sight

STICKS = np.array([[x * (r > 0), y * (r > 0)] for x, y, r in map(stick_dir, range(CELLS))], np.float32)


def still_in_sight(goal, tel, depth):
    """Where the marked spot is on the picture (0..1), None when it is off it or behind something: what a finger would answer."""
    P = np.array([[tel["x"], tel["y"], tel["z"]]], float)
    (uv,), (far,) = project(np.array([goal], float), tel)
    if far < 150 or not ((uv > [6, 6]) & (uv < [314, 234])).all():
        return None
    at = lambda q: depth[int(np.clip(q[1] * depth.shape[0] / 240, 0, depth.shape[0] - 1)), int(np.clip(q[0] * depth.shape[1] / 320, 0, depth.shape[1] - 1))]
    (me,), (mine,) = project(P, tel)
    return uv / [320, 240] if mine < 50 or at(uv) / at(me) / (far / mine) > 0.6 else None


def turn(tel, d):
    """A way in the game's axes, as the picture is turned: right, forward (body heights). For the notes only."""
    f = np.array([tel["focus"][0] - tel["cam"][0], tel["focus"][2] - tel["cam"][2]], float)
    f /= np.linalg.norm(f) + 1e-9
    return np.array([-f[1] * d[0] + f[0] * d[2], f[0] * d[0] + f[1] * d[2]]) / 160


def play(q):
    src, out, dev = q.cases, q.out, q.device
    out.mkdir(parents=True)
    torch.cuda.set_device(dev)
    acts, picked = np.load(src / "presses.npz")["acts"].astype(np.int64), [c for c in json.loads((src / q.pick).read_text()) if c["kind"] == "hard"]
    n, rounds, geo, tries, slow, took, behind = acts.shape[1], [], load_geometry(dev), [], [], [], 0.0
    for c in picked[q.part[0] :: q.part[1]]:  # one mark per body and round
        r = next((r for r in rounds if r[c["body"]] is None), None)
        if r is None:
            rounds.append(r := [None] * n)
        r[c["body"]] = dict(c)
    for r, cs in enumerate(rounds):
        on = [i for i in range(n) if cs[i]]
        at = {i: k for k, i in enumerate(on)}
        fleet = ShardedFleet(n, out / f"sims{r}", q.seed, max(1, n // 4), gpus=tuple(q.gpus), prefix=(15, 25), buttons=SM64_ACTION_BUTTONS, only=on)
        eyes = Sight(q.eyes, len(on), dev)
        films = {i: cv2.VideoWriter(str(out / f"film{r}_{i}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480)) for i in on[: q.film]}
        first, until, t0 = min(c["tick"] for c in cs if c), max(c["tick"] for c in cs if c) + q.limit, time.time()
        pads, old, waiting, rgb, clock = np.zeros((len(on), 5), np.float32), [], {}, fleet.initial_frames().copy(), None
        for t in range(until):
            start, tel = time.time(), fleet.telem()
            act = acts[min(t, len(acts) - 1)].copy()
            if t >= first - 165:
                pics = np.zeros_like(rgb[on]) if q.black else rgb[on]
                eyes.look(pics, pads)
                live = []
                for i in on:
                    c = cs[i]
                    if t < c["tick"] or c.get("over"):
                        continue
                    P = np.array([tel[i]["x"], tel[i]["y"], tel[i]["z"]], float)
                    c.setdefault("track", []).append([round(float(x)) for x in P])
                    d, code = P - c["goal"], int(tel[i]["action"])
                    c["closest"], c["secs"] = min(c.get("closest", 9e9), float(np.hypot(d[0], d[2])) + (0 if abs(d[1]) < 200 else 1000)), (t - c["tick"]) / 10
                    firm = (code & 0x800) == 0 and (code & 0x1C0) != 0xC0
                    c["stay"] = c.get("stay", 0) + 1 if float(np.hypot(d[0], d[2])) < 160 and abs(d[1]) <= 60 and firm else 0
                    c["hit"] = c["stay"] >= 2
                    c["over"] = c["hit"] or t - c["tick"] >= q.limit
                    if t == c["tick"]:
                        c["drift"] = float(np.linalg.norm(P - c["start"]))
                        eyes.point(at[i], c["uv"])
                    if not c["over"]:
                        live.append(i)
                again = [i for i in live if t > cs[i]["tick"] and (t - cs[i]["tick"]) % q.follow == 0] if q.follow and len(old) == 3 else []
                if again:  # the finger's answer is 0.3 s old
                    x = [torch.from_numpy(old[-1][0][i]).to(dev) for i in again]
                    depth = torch.cat([geometry(geo, torch.stack(x[k : k + 8])[:, None])[0][:, 0] for k in range(0, len(x), 8)]).cpu().numpy()
                    for i, d in zip(again, depth):
                        uv = still_in_sight(cs[i]["goal"], old[-1][1][i], d)
                        if uv is not None:
                            eyes.point(at[i], uv, ago=3, same=True)
                            cs[i]["pointed"] = cs[i].get("pointed", 0) + 1
                old.insert(0, (rgb.copy(), tel.copy()))
                del old[3:]
                b, feet = eyes.belief(), SINH(eyes.think()["feet"]).float().cpu().numpy()  # feet: where it feels its own body, seen from the camera (right, forward, up)
                for i in live:
                    k, c = at[i], cs[i]
                    m, speed = b["mark"][k, 0], float(np.hypot(*b["speed"][k, :2]))
                    P = np.array([tel[i]["x"], tel[i]["y"], tel[i]["z"]], float)
                    d = c["goal"] - P
                    c.setdefault("felt", []).append([t - c["tick"], *(round(float(x), 2) for x in (*turn(tel[i], d), d[1] / 160, *m, speed, b["ground"][k], b["sure"][k, 0], b["seen"][k, 0], *feet[k, :2], *turn(tel[i], P - np.array(tel[i]["cam"], float))))])
                    act[i] = 0
                    way, far = m[:2], float(np.hypot(*feet[k, :2]))
                    if q.through and far > 0.3:  # "forward" on the stick then leads from the camera through the body, not where the camera looks
                        f = feet[k, :2] / far
                        way = np.array([f[1] * m[0] - f[0] * m[1], f[0] * m[0] + f[1] * m[1]])
                    act[i, 0] = cont_to_stick_cells((way / max(np.linalg.norm(way), 1e-3))[None].astype(np.float32))[0]
                    j = c.setdefault("legs", [0, 0, 0])
                    if j[0] == 0 and j[1] == 0 and t - c["tick"] >= 6 and speed < 0.5 / 0.3 and np.linalg.norm(m[:2]) > 0.8:
                        j[0], j[2] = 3, j[2] + 1
                    if j[0]:
                        act[i, 1] = 1
                        j[0] -= 1
                        j[1] = 6 if j[0] == 0 else 0
                    elif j[1]:
                        j[1] -= 1
                    if i in films:
                        im = cv2.resize(rgb[i][..., ::-1], (640, 480), interpolation=cv2.INTER_CUBIC)
                        uv, z = project(np.array([c["goal"]]), tel[i])
                        if z[0] > 50:
                            cv2.circle(im, tuple((uv[0] * 2).astype(int).tolist()), 11, (0, 0, 255), 3)
                        x = eyes.think()["uv"][k, 0].cpu().numpy()
                        if np.isfinite(x).all():
                            cv2.circle(im, tuple(np.clip(x * [640, 480], -99, 900).astype(int).tolist()), 6, (255, 255, 255), 2)
                        cv2.putText(im, f"{c['secs']:.1f}s", (10, 470), 0, 0.7, (255, 255, 255), 2)
                        films[i].write(im)
                if q.late and live:  # what was decided on this picture is pressed one tick later
                    mine = {i: act[i].copy() for i in live}
                    for i in live:  # on the first tick nothing has been decided yet: what was pressed before goes on
                        act[i] = waiting.get(i, acts[min(t, len(acts) - 1), i])
                    waiting = mine
                pads = np.concatenate([STICKS[act[on, 0]], act[on, 1:4]], 1).astype(np.float32)
                took.append(time.time() - start)
            if q.pace:  # the game goes on by the clock; when we are not ready it waits, and that counts as a miss
                now = time.time()
                clock = now if clock is None else clock + 0.1
                if t >= first - 165 and live:  # only while somebody is on the way
                    slow.append(now > clock + 0.002)
                    behind = max(behind, now - clock)
                clock = max(clock, now)
                time.sleep(max(0, clock - time.time()))
            rgb = fleet.step(act).copy()
        fleet.close()
        [f.release() for f in films.values()]
        tries += [{k: v for k, v in c.items() if k != "over"} for c in cs if c]
        (out / "tries.json").write_text(json.dumps(tries))
        print(f"round {r + 1}/{len(rounds)} in {time.time() - t0:.0f}s: {sum(c['hit'] for c in tries)}/{len(tries)} spots stood on; start drift {max(c.get('drift', 0) for c in tries):.0f}; {1000 * np.median(took):.0f} ms a tick for {len(on)} bodies (99%: {1000 * np.quantile(took, 0.99):.0f})" + (f"; clock missed on {100 * np.mean(slow):.1f}% of {len(slow)} ticks, at worst by {1000 * behind:.0f} ms" if slow else ""), flush=True)
    (out / "ended").touch()  # every round was played to its end


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--pick", default="picked.json")
    p.add_argument("--eyes", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--limit", type=int, default=120)
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--gpus", type=int, nargs="+", default=[2])
    p.add_argument("--part", type=int, nargs=2, default=(0, 1))
    p.add_argument("--film", type=int, default=0)
    p.add_argument("--follow", type=int, default=4)
    p.add_argument("--late", action="store_true")
    p.add_argument("--pace", action="store_true")
    p.add_argument("--black", action="store_true")
    p.add_argument("--through", action="store_true", help="read the push along the line from the camera through the body")
    play(p.parse_args())
