import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("eval3d", Path(__file__).resolve().parents[1] / "eval3d.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

GAP, START, ARRIVE = 300, 100, 150


def sim(yaw, s, t):
    c, n = np.cos(yaw), np.sin(yaw)
    G = np.eye(4)
    G[:3, :3] = s * np.array([[c, 0, -n], [0, 1, 0], [n, 0, c]])
    G[:3, 3] = t
    return G


def apply(G, p):
    return G[:3, :3] @ np.asarray(p, float) + G[:3, 3]


def write_telem(run, pos, health, cam=None, level=9):
    T, n = pos.shape[:2]
    (run / "telem").mkdir(parents=True, exist_ok=True)
    cam = pos + np.array([0.0, 200.0, -600.0]) if cam is None else cam
    for t0 in range(0, T, 600):
        s = slice(t0, t0 + 600)
        np.savez(run / "telem" / f"t{t0:08d}.npz", level=np.full(pos[s].shape[:2], level, np.int16), pos=pos[s].astype(np.float32), health=health[s].astype(np.int16),
                 action=np.ones(pos[s].shape[:2], np.uint32), cam=cam[s].astype(np.float32), focus=pos[s].astype(np.float32))


def trial_world(tmp_path, plan):
    n, J = len(plan), max(len(p[1]) for p in plan)
    T = GAP * J + GAP
    pos, health, rows = np.zeros((T, n, 3)), np.full((T, n), 0x880), []
    for b, (arm, outs) in enumerate(plan):
        for j, o in enumerate(outs):
            t, g = GAP * j, np.array([5000.0 * j, 0.0, 3000.0 * b])
            pos[t:t + START, b] = g
            pos[t + START:t + GAP, b] = g + [1000.0, 0.0, 0.0]
            if o in ("arrive", "death"):
                pos[t + ARRIVE:t + GAP, b] = g + [50.0, 0.0, 0.0]
            if o == "death":
                health[t + START + 30:t + START + 40, b] = 0
            rows.append({"kind": "goal3d", "trial": f"r/{arm}/{b}/{t}", "arm": arm, "body": b, "tick": t + START, "identity": f"r/{arm}/i{b}/b{b}/{t + 10}", "ref": {"body": b, "tick": t + 10},
                         "goal": {"anchor": {"kid": f"r/{arm}/i{b}/b{b}/{t + 10}", "offset": [0, 0, 1]}}, "source": "schedule", "thinker": j % 2 == 0})
    run = tmp_path / "run"
    write_telem(run, pos, health)
    with open(run / "goal3d.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    return run


def outs(k_arrive, k_death=0, k=16):
    return ["arrive"] * k_arrive + ["death"] * k_death + ["timeout"] * (k - k_arrive - k_death)


def test_trials_known_rates_cis_and_exposure(tmp_path):
    plan = [("A", outs(12, 1)) for _ in range(13)] + [("J", outs(4)) for _ in range(13)] + [("S", outs(8)) for _ in range(13)]
    run = trial_world(tmp_path, plan)
    r = ev.main(["trials", "--run", str(run)])
    rate = {m["name"].split()[2]: m for m in r["metrics"] if m["name"].startswith("arrival rate") and "thinker" not in m["name"]}
    assert {k: rate[k]["value"] for k in "AJS"} == {"A": 0.75, "J": 0.25, "S": 0.5}
    assert all(rate[k]["ci90"] == [rate[k]["value"]] * 2 and rate[k]["n"] == 208 and rate[k]["bodies"] == 13 for k in "AJS")
    assert r["outcomes"]["A"]["death"] == 13 and r["outcomes"]["A"]["arrived"] == 156 and r["outcomes"]["A"]["timeout"] == 39
    diff = {m["name"]: m for m in r["metrics"] if " - " in m["name"]}
    assert diff["A - J"]["value"] == 0.5 and diff["A - S"]["value"] == 0.25 and diff["A - J"]["pass"] and diff["A - S"]["pass"]
    assert r["verdict"] == "pass"
    mixed = [("A", outs(16) if b % 2 else outs(0)) for b in range(14)] + [("J", outs(8)) for _ in range(14)] + [("S", outs(8)) for _ in range(14)]
    r = ev.main(["trials", "--run", str(trial_world(tmp_path / "m", mixed))])
    a = next(m for m in r["metrics"] if m["name"].startswith("arrival rate A ("))
    sd = 0.5 / np.sqrt(14)
    assert a["value"] == 0.5 and abs((a["ci90"][1] - a["ci90"][0]) / 2 - 1.645 * sd) < 0.04
    assert r["comparisons"] == {"J": "fail", "S": "fail"} and r["verdict"] == "fail"
    small = [("A", outs(12)) for _ in range(5)] + [("J", outs(4)) for _ in range(5)] + [("S", outs(4)) for _ in range(5)]
    r = ev.main(["trials", "--run", str(trial_world(tmp_path / "s", small))])
    assert r["verdict"] == "inconclusive" and set(r["comparisons"].values()) == {"inconclusive"}
    assert not next(m for m in r["metrics"] if m["name"].startswith("arrival rate A ("))["pass"]


def test_merges_count_by_transform_error_not_candidate_distance(tmp_path):
    n, T = 3, 200
    pos = np.zeros((T, n, 3))
    for b, base in enumerate(([0.0, 0, 0], [5000.0, 0, 0], [0.0, 0, 9000])):
        k = np.arange(T)[:, None]
        pos[:, b] = np.asarray(base) + np.concatenate([k * 10.0, np.sin(k / 7.0) * 120.0, np.cos(k / 5.0) * 150.0], 1)
    cam = pos + np.array([0.0, 200.0, -600.0])
    run = tmp_path / "run"
    write_telem(run, pos, np.full((T, n), 0x880), cam)
    frames = {"a": (0, range(0, 20), sim(0.3, 2.0, [10, 0, 5])), "b": (1, range(0, 20), sim(-1.0, 0.5, [0, 7, 0])), "c": (2, range(0, 20), sim(0.7, 1.3, [3, 3, 3])),
              "d": (2, range(22, 42), sim(2.0, 0.8, [-5, 0, 1])), "e": (0, range(100, 120), sim(1.1, 1.7, [0, 0, 0])), "f": (0, range(122, 142), sim(-0.4, 0.9, [1, 1, 1]))}
    log, G = [], {}
    for s, (b, ticks, Gs) in frames.items():
        G[s] = Gs
        for t in ticks:
            Tk = np.eye(4)
            Tk[:3, 3] = apply(np.linalg.inv(Gs), cam[t, b])
            log.append({"kind": "keyframe", "kid": f"r/A/i{b}/b{b}/{t}", "instance": f"r/A/i{b}", "body": f"r/A/i{b}/b{b}", "tick": t, "submap": f"r/A/{s}", "T": Tk.tolist(), "unc": 0.1, "version": 0, "digest": "x"})

    def link(i, a, b, err=0.0):
        S = np.linalg.inv(G[a]) @ G[b]
        S[:3, 3] += np.linalg.inv(G[a])[:3, :3] @ np.array([err, 0.0, 0.0])
        return {"kind": "constraint_add", "id": f"r/A/c{i}", "submap_a": f"r/A/{a}", "submap_b": f"r/A/{b}", "S_ab": S.tolist(), "unc": 0.1, "evidence": {"kids": [], "residual": 0.0, "n_views": 3}, "tick": 150}
    log += [link(0, "a", "b"), link(1, "c", "d", 800.0), link(2, "e", "f", 50.0)]
    log.append({"kind": "constraint_retract", "id": "r/A/c1", "reason": "contradicted", "tick": 190})
    (tmp_path / "map").mkdir()
    (tmp_path / "map" / "log.json").write_text(json.dumps(log))
    r = ev.main(["merges", "--run", str(run), "--map", str(tmp_path / "map")])
    by = {c["id"]: c for c in r["constraints"]}
    assert by["r/A/c0"]["cand_d"] > 4000 and by["r/A/c0"]["err"] < 1 and not by["r/A/c0"]["false"]
    assert by["r/A/c1"]["cand_d"] < 600 and abs(by["r/A/c1"]["err"] - 800) < 1 and by["r/A/c1"]["false"] and by["r/A/c1"]["retracted"] == 190
    assert by["r/A/c2"]["cand_d"] < 600 and abs(by["r/A/c2"]["err"] - 50) < 1 and not by["r/A/c2"]["false"]
    M = {m["name"]: m for m in r["metrics"]}
    fm = M[f"false merges by transform error > {ev.MERGE_ERR:g} u, all constraints"]
    assert fm["value"] == 1 and fm["n"] == 3 and fm["bodies"] == 3 and 0 < fm["ci90"][0] < 1 / 3 < fm["ci90"][1]
    assert M["false merges later retracted"]["value"] == 1
    assert M[f"false merges a candidate-distance rule (<= {ev.MERGE_ERR * 2:g} u) would call true"]["value"] == 1
    assert ev.cp90(0, 100)[1] == pytest.approx(1 - 0.05 ** (1 / 100), abs=1e-6)


def test_local3d_scores_offsets_after_prefix_fit(tmp_path):
    T, n = 60, 1
    k = np.arange(T)[:, None]
    pos = np.concatenate([k * 20.0, 50.0 * np.sin(k / 4.0), 30.0 * np.cos(k / 3.0)], 1)[:, None]
    cam = pos + np.concatenate([np.zeros((T, 1)), 200.0 + 40 * np.sin(k / 6.0), -600.0 + 80 * np.cos(k / 2.0)], 1)[:, None]
    run = tmp_path / "run"
    write_telem(run, pos, np.full((T, n), 0x880), cam)
    rows, Gs = [], {"w0": sim(0.4, 2.0, [5, 1, 0]), "w1": sim(-0.8, 0.5, [0, 3, 2])}
    for w, ticks in (("w0", range(0, 20)), ("w1", range(15, 35))):
        Gi = np.linalg.inv(Gs[w])
        for t in ticks:
            err = np.array([0.0, 0.0, 200.0]) if w == "w1" else np.zeros(3)
            rows.append({"kind": "local3d", "body": 0, "tick": t, "window": w, "status": "measurement", "cam": apply(Gi, cam[t, 0]).tolist(), "self": apply(Gi, pos[t, 0] + err).tolist(), "ents": {},
                         "goal": None, "times": {"capture": t / 10, "publish": t / 10 + 0.3}})
    S = np.linalg.inv(Gs["w0"]) @ Gs["w1"]
    rows.append({"kind": "link3d", "body": 0, "tick": 20, "window": "w1", "prev": "w0", "S": S.tolist(), "unc": 0.1})
    with open(run / "local3d.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    M = {m["name"]: m for m in ev.main(["local3d", "--run", str(run)])["metrics"]}
    assert M["avatar_rel p95"]["value"] == pytest.approx(200.0, abs=1e-3) and M["avatar_rel p95"]["pass"]
    assert M["avatar_rel median"]["n"] == 40 and M["avatar_rel median"]["bodies"] == 1
    assert M["link median"]["value"] == pytest.approx(0.0, abs=1e-3) and M["queue_s p95"]["value"] == pytest.approx(0.3)
    assert M["|log scale ratio| across links, median"]["value"] == pytest.approx(0.0, abs=1e-6)
    assert M["coverage (live ticks with a self estimate)"]["value"] == 1.0 and M["windows spanning a cut"]["value"] == 0


def test_leak_audit_catches_a_planted_telemetry_read(tmp_path):
    for d in ("couch/agent", "couch/configs", "scripts"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "couch/agent/clean.py").write_text("def act(frame):\n    return frame.mean()\n")
    (tmp_path / "scripts/drive.py").write_text("import clean_helper\n")
    r = ev.main(["leaks", "--root", str(tmp_path)])
    assert r["verdict"] == "pass" and not r["hits"]
    (tmp_path / "couch/agent/sneaky.py").write_text("import numpy as np\n\n\ndef where(run, t, b):\n    return np.load(run / 'telem' / 't00000000.npz')['pos'][t, b]\n")
    (tmp_path / "scripts/helper.py").write_text("def look(T, t):\n    return T['cam'][t]\n")
    with pytest.raises(SystemExit):
        ev.main(["leaks", "--root", str(tmp_path)])
    r = ev.cmd_leaks(argparse.Namespace(root=str(tmp_path), allow=[], artifacts=[], print_pins=False, out=""))[0]
    assert {(h["file"], h["line"], h["where"]) for h in r["hits"]} == {("couch/agent/sneaky.py", 5, "in-loop"), ("scripts/helper.py", 2, "off-loop script")}
    (tmp_path / "couch/agent/sneaky.py").unlink()
    (tmp_path / "scripts/helper.py").unlink()
    (tmp_path / "ckpt.json").write_text(json.dumps({"labels": "runs/s5/loop/run45/run/telem/t*.npz", "note": "trained on telemetry-free sensing"}))
    (tmp_path / "ok.json").write_text(json.dumps({"note": "no telemetry was used"}))
    r = ev.cmd_leaks(argparse.Namespace(root=str(tmp_path), allow=[], artifacts=[str(tmp_path / "ckpt.json"), str(tmp_path / "ok.json")], print_pins=False, out=""))[0]
    assert r["verdict"] == "FAIL" and len(r["artifacts"]) == 1 and "ckpt.json" in r["artifacts"][0] and any("ok.json" in x for x in r["mentions"])
