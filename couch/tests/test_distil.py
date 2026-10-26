import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import distil


def test_labels_cells_and_edges():
    assert distil.label({"x": 17, "y": 33, "reach": "walk"})[0] == 2 * 20 + 1
    assert distil.label({"x": 5, "y": 100, "reach": "offscreen", "edge": "none"})[0] == 300
    assert distil.label({"x": 160, "y": 239, "reach": "offscreen", "edge": "none"})[0] == 303
    assert distil.label({"x": 999, "y": -5, "reach": "jump"})[0] == 19


def test_names_flag_courses_stars_and_star_objects():
    cs = distil.courses()
    assert "bob omb battlefield" in cs and len(cs) >= 15
    assert distil.names("Bob-omb Battlefield painting", cs)["course"]
    assert distil.names("the star door", cs)["star"] and not distil.names("start", cs)["star"]
    assert distil.names("Chain Chomp's stake", cs)["object"] and not distil.names("wooden door ahead", cs)["object"]
    assert not any(distil.names("grassy slope toward castle entrance", cs).values())


def test_main_aligns_answers_with_store_rows_and_writes_heads(tmp_path):
    n, rows = 4, 260
    store = tmp_path / "run" / "store"
    store.mkdir(parents=True)
    rng = np.random.default_rng(0)
    tok = rng.integers(-60, 60, (rows, n, 15, 20, 64), dtype=np.int8)
    tick = np.repeat(np.arange(100, 100 + rows, dtype=np.int64)[:, None], n, 1)
    tok.tofile(store / "tok.bin")
    tick.tofile(store / "tick.bin")
    json.dump({"n": n}, open(store / "meta.json", "w"))
    (tmp_path / "run" / "sol").mkdir()
    with open(tmp_path / "run" / "sol" / "answers.jsonl", "w") as fh:
        for t in range(105, 355, 3):
            for e in range(n):
                r = t - 100
                x = int(tok[r, e, 0, 0, 0]) % 320
                fh.write(json.dumps({"env": e, "asked": t, "t": t + 7, "live": True, "weekly": 0, "tok": hashlib.sha1(tok[r, e].tobytes()).hexdigest()[:16] if e else "bad",
                                     "answer": {"x": x, "y": 120, "reach": "walk", "edge": "none", "target": "a post" if e == 1 else "a door", "where": "w"}}) + "\n")
    sys.argv = ["distil", str(tmp_path / "run"), "--out", str(tmp_path), "--folds", "2", "--device", "cpu"]
    distil.main()
    s = json.load(open(tmp_path / "distil.json"))["summary"]
    assert s["used"] == 4 * len(range(105, 355, 3)) and s["token_aligned"] == 3 * len(range(105, 355, 3))
    assert s["names"]["object"] == 0.25 and (tmp_path / "head_final.pt").exists() and (tmp_path / "distil_sheet.jpg").exists()
