import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SPEC = importlib.util.spec_from_file_location("senses", Path(__file__).resolve().parents[1] / "senses.py")
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


def counts(spec, n=1):
    rows = []
    for k, (lives, m) in enumerate(spec):
        rows += [[-1, -1, -1, -1] if lives == "dark" else [0, 5, lives, 8]] * m
    return np.repeat(np.array(rows, np.int16)[:, None], n, 1)


def toks(scenes, n=1):
    rng = np.random.default_rng(0)
    base = {k: rng.normal(0, 40, 64) for k in set(scenes)}
    return np.stack([np.repeat(np.clip(base[s] + rng.normal(0, 2, (300, 64)), -127, 127).astype(np.int8).reshape(1, 15, 20, 64), n, 0) for s in scenes])


def test_a_lives_drop_after_the_fade_ends_is_a_death():
    c = counts([(4, 100), ("dark", 8), (4, 12), (3, 50)])
    assert S.kind(c[:, 0, 2], 100, 108) == "death"


def test_a_drop_after_the_next_fade_belongs_to_that_fade():
    lives = np.r_[np.full(100, 4), np.full(8, -1), np.full(20, 4), np.full(8, -1), np.full(40, 3)]
    assert S.kind(lives, 100, 108, 128) == "arrival" and S.kind(lives, 128, 136) == "death"
    assert S.kind(lives, 100, 108) == "death"


def test_a_drop_up_to_five_seconds_after_the_fade_is_a_death():
    lives = np.r_[np.full(100, 4), np.full(8, -1), np.full(50, 4), np.full(20, 3)]
    assert S.kind(lives, 100, 108) == "death"


def test_one_misread_digit_is_not_a_death():
    c = counts([(4, 100), ("dark", 8), (4, 5), (3, 1), (4, 50)])
    assert S.kind(c[:, 0, 2], 100, 108) == "arrival"


def test_the_reference_is_the_latest_reading_so_one_drop_is_one_death():
    lives = np.r_[np.full(100, 4), np.full(8, -1), np.full(300, 3), np.full(8, -1), np.full(40, 3)]
    assert S.kind(lives, 100, 108) == "death" and S.kind(lives, 408, 416) == "arrival"


def test_two_dark_rows_are_not_a_fade_three_are():
    dark = np.zeros(50, bool)
    dark[10:12], dark[20:23] = True, True
    assert S.fades(dark) == [(20, 23)]


def test_no_lives_digit_after_the_fade_is_unread_and_the_reference_skips_unread_rows():
    lives = np.r_[np.full(50, 4), np.full(8, -1), np.full(30, -1)]
    assert S.kind(lives, 50, 58) == "unread"
    lives = np.r_[np.full(50, 4), np.full(200, -1), np.full(8, -1), np.full(40, 4)]
    assert S.kind(lives, 250, 258) == "arrival"
    lives = np.r_[np.full(50, 4), np.full(200, -1), np.full(8, -1), np.full(40, 3)]
    assert S.kind(lives, 250, 258) == "death"


def test_a_scene_pays_once_per_life_and_the_start_scene_counts_as_visited():
    spec = [(4, 50), ("dark", 5), (4, 50), ("dark", 5), (4, 50), ("dark", 5), (4, 50), ("dark", 5), (3, 50), ("dark", 5), (3, 50)]
    scenes = ["A"] * 50 + ["-"] * 5 + ["B"] * 50 + ["-"] * 5 + ["A"] * 50 + ["-"] * 5 + ["B"] * 50 + ["-"] * 5 + ["A"] * 50 + ["-"] * 5 + ["B"] * 50
    c, t, f = counts(spec), toks(scenes), np.zeros((len(scenes), 1), np.uint8)
    ev, lives, _ = S.own(c, f, t, 0, 0.3)
    assert [x["kind"] for x in ev] == ["arrival", "arrival", "arrival", "death", "arrival"]
    assert [bool(x.get("paid")) for x in ev] == [True, False, False, False, True]
    assert len(lives) == 2 and lives[1][0] == ev[3]["end"]


def test_the_cap_limits_paid_arrivals_per_life_and_a_reset_starts_a_life():
    spec = [(4, 40), ("dark", 5), (4, 40), ("dark", 5), (4, 40), ("dark", 5), (4, 40), ("dark", 5), (4, 40)]
    scenes = ["A"] * 40 + ["-"] * 5 + ["B"] * 40 + ["-"] * 5 + ["C"] * 40 + ["-"] * 5 + ["D"] * 40 + ["-"] * 5 + ["E"] * 40
    c, t, f = counts(spec), toks(scenes), np.zeros((len(scenes), 1), np.uint8)
    ev, _, _ = S.own(c, f, t, 0, 0.3, cap=2)
    assert [bool(x.get("paid")) for x in ev] == [True, True, False, False]
    f[100] = 1
    ev, lives, _ = S.own(c, f, t, 0, 0.3, cap=2)
    assert [bool(x.get("paid")) for x in ev] == [True, True, True, True] and len(lives) == 2


def test_a_star_rise_must_hold_and_the_first_reading_is_not_a_rise():
    col = np.r_[np.full(20, 5), np.full(3, 6), np.full(20, 5), np.full(2, -1), np.full(20, 6)]
    assert S.stars(col) == [45]


def test_otsu_splits_two_modes():
    rng = np.random.default_rng(0)
    d = np.r_[rng.normal(0.05, 0.02, 5000), rng.normal(0.6, 0.1, 5000)].clip(0, 2)
    assert 0.15 < S.otsu(d) < 0.45


def test_three_class_otsu_puts_its_lower_threshold_between_the_first_two_modes():
    rng = np.random.default_rng(0)
    d = np.r_[rng.normal(0.03, 0.02, 4000), rng.normal(0.2, 0.03, 4000), rng.normal(0.6, 0.1, 1500)].clip(0, 2)
    lo, hi = S.otsu3(d)
    assert 0.07 < lo < 0.15 and 0.28 < hi < 0.5 and S.otsu(d) > 0.15


def test_truth_counts_a_course_exit_as_a_death_once_and_not_after_a_star():
    T = 3000
    D = {"level": np.full((T, 1), 9, np.int16), "health": np.full((T, 1), 0x880, np.int16), "action": np.full((T, 1), 0x0C400201, np.uint32),
         "stars": np.zeros((T, 1), np.int16), "pos": np.zeros((T, 1, 3), np.float32)}
    D["level"][500:1000], D["level"][1600:2000], D["level"][2500:] = 6, 6, 6
    D["level"][1000:1600] = 9
    D["stars"][1500:] = 1
    D["health"][2200:2400] = 0xFF
    t = S.truth(D, 0)
    assert t["exits"] == [500] and t["health"] == [2200]
    assert [c[0] for c in t["changes"]] == [500, 1000, 1600, 2000, 2500]


def write_run(root, count, tok, level, health, stars):
    st = root / "store"
    st.mkdir(parents=True)
    R, n = count.shape[:2]
    (st / "meta.json").write_text(json.dumps({"n": n}))
    count.astype(np.int16).tofile(st / "count.bin")
    np.repeat(np.arange(R, dtype=np.int64)[:, None], n, 1).tofile(st / "tick.bin")
    f = np.zeros((R, n), np.uint8)
    f[0] = 1
    f.tofile(st / "flag.bin")
    tok.astype(np.int8).tofile(st / "tok.bin")
    (root / "telem").mkdir()
    np.savez(root / "telem" / "t00000000.npz", level=level, pos=np.zeros((R, n, 3), np.float32), health=health,
             action=np.full((R, n), 0x0C400201, np.uint32), stars=stars)


def test_score_reads_leak_miss_and_a_death_paid_as_an_arrival(tmp_path):
    spec = [(4, 60), ("dark", 6), (4, 60), ("dark", 6), (4, 60), ("dark", 6), (4, 60)]
    scenes = ["A"] * 60 + ["-"] * 6 + ["B"] * 60 + ["-"] * 6 + ["C"] * 60 + ["-"] * 6 + ["B"] * 60
    R = len(scenes)
    level = np.full((R, 1), 16, np.int16)
    level[63:] = 6
    level[129:195] = 9
    level[195:] = 6
    health = np.full((R, 1), 0x880, np.int16)
    health[100] = 0xFF
    health[101:] = 0x880
    write_run(tmp_path / "r", counts(spec), toks(scenes), level, health, np.zeros((R, 1), np.int16))
    out, sheets = S.score([tmp_path / "r"], 0.3)
    assert out["level_changes_faded"] == 1.0
    assert out["counts"]["deaths_health"] == 1 and out["counts"]["deaths_health_paid_as_arrival"] == 1
    assert out["counts"]["paid"] == 2 and out["counts"]["fresh"] == 2 and out["leak"] == 0.0 and out["miss"] == 0.0
    assert len(sheets["deaths"]) == 1


def test_the_sheet_takes_the_exact_film_frame_or_the_nearest_ten_tick_frame(tmp_path):
    import io as _io
    from PIL import Image
    def jpgs(vals):
        out = []
        for v in vals:
            b = _io.BytesIO()
            Image.new("RGB", (32, 24), (v, 0, 0)).save(b, "JPEG", quality=95)
            out.append(b.getvalue())
        return np.frombuffer(b"".join(out), np.uint8), np.cumsum([0] + [len(x) for x in out])
    fj, fo = jpgs(range(0, 200, 20))
    j, o = jpgs([250, 100])
    (tmp_path / "episodes").mkdir()
    np.savez(tmp_path / "episodes" / "e00_00001.npz", film_tick=np.arange(10, dtype=np.int32), film_jpg=fj, film_off=fo, tick=np.array([0, 20], np.int32), jpg=j, off=o)
    im, shown = S.frame(tmp_path, 0, 5, {})
    assert shown == 5 and abs(im.getpixel((5, 5))[0] - 100) < 8
    im, shown = S.frame(tmp_path, 0, 23, {})
    assert shown == 20 and abs(im.getpixel((5, 5))[0] - 100) < 8
    assert S.frame(tmp_path, 0, 40, {}) == (None, None)
