import json
import sys
from pathlib import Path

import cv2
import numpy as np

ACT = {0x0C400201: "idle", 0x04000440: "walk", 0x0100088C: "freefall", 0x0C400209: "wall", 0x0800023C: "pound_land",
       0x08000207: "hold_idle", 0x08000208: "hold_heavy_idle", 0x00000447: "hold_heavy_walk", 0x80000589: "heavy_throw", 0x00000383: "picking_up",
       0x00020370: "grabbed", 0x010208BD: "thrown_fwd", 0x010208BE: "thrown_back", 0x00020460: "hard_kb_back", 0x00020461: "hard_kb_fwd",
       0x00020462: "kb_back", 0x00020463: "kb_fwd", 0x00020464: "soft_kb_back", 0x00020465: "soft_kb_fwd", 0x010208B0: "air_kb_back", 0x010208B1: "air_kb_fwd",
       0x00001302: "star_dance_exit", 0x00001307: "star_dance_no_exit", 0x00001904: "fall_after_star", 0x00001303: "star_dance_water",
       0x00021311: "standing_death", 0x00021316: "death_on_back", 0x00021315: "death_on_stomach", 0x00001928: "death_exit", 0x0000192A: "falling_death_exit",
       0x00001926: "exit_airborne", 0x00001327: "exit_land_save_dialog", 0x00001924: "spawn_spin_air", 0x00001325: "spawn_spin_land",
       0x20001305: "reading_auto_dialog", 0x00001306: "waiting_for_dialog", 0x30001303: "reading_npc_dialog", 0x00001320: "disappeared", 0x00001308: "star_grab_cutscene",
       0x00000443: "turning", 0x00000444: "turn_done", 0x0C00023D: "brake_stop", 0x03000880: "jump", 0x03000881: "double_jump", 0x01000882: "triple_jump", 0x01000883: "backflip",
       0x01000887: "side_flip", 0x03000889: "long_jump", 0x0188088A: "dive", 0x00840452: "dive_slide", 0x00020462: "kb_back", 0x0C008220: "crouch", 0x0C008221: "start_crouch",
       0x0C008222: "stop_crouch", 0x00000446: "hold_walk", 0x00000442: "run_stop?", 0x0000054C: "butt_slide_air?", 0x00020339: "squished?", 0x0C400205: "panting", 0x04000440: "walk",
       0x0C400202: "start_sleep", 0x0C000203: "sleep", 0x00000386: "unknown_386", 0x0C000232: "freefall_land_stop", 0x04000471: "jump_land", 0x0400044A: "slide_kick_slide?", 0x00000445: "sidestep_l"}
STAR_DANCE = {0x00001302, 0x00001307, 0x00001904, 0x00001303, 0x00001926, 0x00001327}
DEATH = {0x00021311, 0x00021316, 0x00021315, 0x00001928, 0x0000192A, 0x0000192C, 0x00020467, 0x00021313, 0x00001929}
HOLD = {0x08000208, 0x00000447, 0x80000589, 0x00000383}


def name(a):
    return ACT.get(int(a), f"{int(a):08x}")


def summary(run):
    z = np.load(run / "telem.npz")
    tel, has = z["tel"], z["has"]
    T, n = tel.shape
    out = {"ticks": int(T), "envs": int(n), "env": []}
    for i in range(n):
        t = tel[:, i]
        y, lv, act, fl, hp = t["y"].astype(float), t["level"].astype(int), t["action"].astype(np.int64), t["flags"].astype(int), t["health"].astype(int)
        inbob = lv == 9
        top = np.flatnonzero(inbob & (y >= 4280))
        holds = np.flatnonzero((fl & 4) > 0)
        throws = np.flatnonzero((act[1:] == 0x80000589) & (act[:-1] != 0x80000589)) + 1
        grabbed = np.flatnonzero((act[1:] == 0x00020370) & (act[:-1] != 0x00020370)) + 1
        kb = np.flatnonzero(np.isin(act[1:], [0x00020460, 0x00020461, 0x00020462, 0x00020463, 0x00020464, 0x00020465, 0x010208B0, 0x010208B1]) & ~np.isin(act[:-1], [0x00020460, 0x00020461, 0x00020462, 0x00020463, 0x00020464, 0x00020465, 0x010208B0, 0x010208B1])) + 1
        deaths = np.flatnonzero(np.isin(act[1:], list(DEATH)) & ~np.isin(act[:-1], list(DEATH))) + 1
        dance = np.flatnonzero(np.isin(act, list(STAR_DANCE)))
        levels = [(int(k), int(lv[k])) for k in np.flatnonzero(lv[1:] != lv[:-1]) + 1]
        falls = []
        for k in range(0, T - 30, 10):
            if inbob[k] and inbob[k + 30] and y[k] - y[k + 30] > 400 and act[k + 30] not in DEATH:
                falls.append(int(k))
        falls = [f for j, f in enumerate(falls) if j == 0 or f - falls[j - 1] > 60]
        counts = {}
        for a_ in act:
            counts[name(a_)] = counts.get(name(a_), 0) + 1
        out["env"].append({"env": i, "max_y": float(y[inbob].max()) if inbob.any() else None, "first_top_tick": int(top[0]) if len(top) else None, "top_ticks": int(len(top)),
                           "hold_boss_ticks": int(len(holds)), "first_hold_tick": int(holds[0]) if len(holds) else None, "throws": throws.tolist(), "grabbed_by_boss": grabbed.tolist(), "knockbacks": kb.tolist(),
                           "deaths": deaths.tolist(), "falls": falls, "star_dance_ticks": int(len(dance)), "first_dance_tick": int(dance[0]) if len(dance) else None, "level_changes": levels,
                           "stars_max": int(t["stars"].max()), "paused_ticks": int(((fl & 1) > 0).sum()), "goal_held_ticks": int(has[:, i].sum()), "min_health": int(hp[hp > 0].min()) if (hp > 0).any() else None,
                           "actions": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:12])})
    return out


def answers(run):
    rows = [json.loads(l) for l in open(run / "s2_raw.jsonl")]
    lines = []
    for r in rows:
        k = r.get("key") or ""
        a = r.get("answer")
        if k.startswith("reflect"):
            lines.append(f"[{k}] {r['secs']} s {r['status']}: " + (a.get("notebook", "")[:3000] if isinstance(a, dict) else str(a)[:300]))
            continue
        parts = k.split(":")
        env, t = (parts[1], parts[2]) if len(parts) > 2 else ("?", "?")
        if not isinstance(a, dict):
            lines.append(f"[body {env} t={t}] {r['secs']} s {r['status']}: NO ANSWER")
            continue
        act = a.get("action") or {}
        if act.get("kind") == "program":
            what = "PROGRAM " + "; ".join(f"{s.get('stick')}{'/half' if s.get('tilt') == 'half' else ''}{'+' + '+'.join(s.get('buttons') or []) if s.get('buttons') else ''} x{s.get('ticks')}" for s in act.get("program") or []) + (" repeat" if act.get("repeat") else "")
        elif act.get("kind") == "edge":
            what = f"EDGE {act.get('edge')}"
        else:
            what = f"GO ({act.get('x')},{act.get('y')})" + (f" use {'+'.join(act.get('use') or [])}" if act.get("use") else "") + (" then " + "; ".join(f"{s.get('stick')}{'+' + '+'.join(s.get('buttons') or []) if s.get('buttons') else ''} x{s.get('ticks')}" for s in act.get("then") or []) if act.get("then") else "")
        lines.append(f"[body {env} t={t} ({int(t) // 10 if t.isdigit() else '?'} s)] {r['secs']} s\n  saw: {a.get('saw', '')}\n  where: {a.get('where', '')}\n  do: {what}\n  expect: {a.get('expect', '')}" + (f"\n  NOTE: {a.get('note')}" + (" [frame kept]" if a.get("keep_frame") else "") if a.get("note") else ""))
    secs = np.array([r["secs"] for r in rows if (r.get("key") or "").startswith("play")]) if rows else np.zeros(1)
    head = f"{len(rows)} calls, {sum(1 for r in rows if r.get('answer') is None)} without answer, play latency p50 {np.median(secs):.1f} s p90 {np.percentile(secs, 90):.1f} s\n\n"
    return head + "\n".join(lines)


def frames_of(path):
    z = np.load(path)
    off, jpg, ticks = z["film_off"], z["film_jpg"], z["film_tick"]
    return ticks, [jpg[off[k]:off[k + 1]] for k in range(len(ticks))]


def sheet(run, i, stride=50, cols=10, size=(192, 144), label=None):
    tiles = []
    for p in sorted((run / "episodes").glob(f"e{i:02d}_?????.npz")):
        ticks, jp = frames_of(p)
        for k in range(0, len(ticks), stride):
            im = cv2.resize(cv2.imdecode(np.frombuffer(jp[k], np.uint8), cv2.IMREAD_COLOR), size)
            txt = f"{int(ticks[k]) / 10:.0f}s" + (f" {label(i, int(ticks[k]))}" if label else "")
            cv2.putText(im, txt, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
            cv2.putText(im, txt, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(im)
    if not tiles:
        return None
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)]
    return np.concatenate(rows, 0)


def window(run, i, tick, before=40, after=80, step=5, size=(192, 144), label=None):
    tiles = []
    for p in sorted((run / "episodes").glob(f"e{i:02d}_?????.npz")):
        ticks, jp = frames_of(p)
        for k in range(len(ticks)):
            if tick - before <= ticks[k] <= tick + after and (int(ticks[k]) - tick) % step == 0:
                im = cv2.resize(cv2.imdecode(np.frombuffer(jp[k], np.uint8), cv2.IMREAD_COLOR), size)
                txt = f"{int(ticks[k]) / 10:.1f}s" + (f" {label(i, int(ticks[k]))}" if label else "")
                cv2.putText(im, txt, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
                cv2.putText(im, txt, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                tiles.append(im)
    if not tiles:
        return None
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.concatenate([np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)], 0)


def main():
    run = Path(sys.argv[1])
    out = run / "sheets"
    out.mkdir(exist_ok=True)
    s = summary(run)
    json.dump(s, open(run / "summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))
    (run / "answers.txt").write_text(answers(run))
    z = np.load(run / "telem.npz")
    tel = z["tel"]

    def label(i, t):
        if t >= len(tel):
            return ""
        r = tel[t, i]
        return f"y{int(r['y'])} {name(r['action'])[:10]}" + (" HOLD" if int(r["flags"]) & 4 else "") + (f" S{int(r['stars'])}" if int(r["stars"]) else "") + (f" L{int(r['level'])}" if int(r["level"]) != 9 else "")

    for e in s["env"]:
        i = e["env"]
        im = sheet(run, i, label=label)
        if im is not None:
            cv2.imwrite(str(out / f"body{i}_every5s.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 80])
        events = [("hold", e["first_hold_tick"])] + [("throw", t) for t in e["throws"][:3]] + [("grabbed", t) for t in e["grabbed_by_boss"][:2]] + [("death", t) for t in e["deaths"][:2]] + [("fall", t) for t in e["falls"][:2]] + [("dance", e["first_dance_tick"])] + [("level", t) for t, _ in e["level_changes"][:2]]
        for what, t in events:
            if t is None:
                continue
            im = window(run, i, int(t), label=label)
            if im is not None:
                cv2.imwrite(str(out / f"body{i}_{what}_{int(t)}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
