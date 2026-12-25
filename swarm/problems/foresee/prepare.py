"""Put the moments that cut.py made into lessons, an open exam and a sealed one, by game: no exam game is in the lessons, no game in both exams.
python prepare.py OUT CUT.pt...   -> OUT/public/lessons.pt, OUT/private/{open,sealed}.pt. In memory (/dev/shm), because the disk is full."""
import hashlib
import os
import random
import sys

import torch

# drawn by lot on 24 December 2026, but for the first two and the first three: those five games nobody ever practised
EXAMS = {
    "open": ["errand_town", "sunken_crypts", "deep_blue", "ring_of_beasts", "sky_garden", "star_observatory", "last_one", "beast_valley"],
    "sealed": ["drowned_keys", "grand_workshop", "red_ridge", "night_house", "toy_planets", "frost_sled", "ashen_keep", "tidy_up", "say_and_do"],
}
EACH = 600  # moments of one game in an exam
FAR = 40  # body heights: a gate or a rocket, 3 ways in 1000, all in a few games; nothing lies between 35 and 190
ODD = {"cup_of_dust"}  # its stick was recorded further out than a stick can go: turned, the pushes run over their byte and point the wrong way


def swing(v, a):
    c, s = a.cos()[..., None], a.sin()[..., None]
    x, y = v[..., :1], v[..., 1:2]
    return torch.cat([c * x + s * y, -s * x + c * y, v[..., 2:]], -1)


def round_(a):
    return (a + torch.pi) % (2 * torch.pi) - torch.pi


def stamp(d, i):
    """Which moment this is, wherever it was cut."""
    return hashlib.md5(d["pads"][i].numpy().tobytes() + d["way"][i].numpy().tobytes()).hexdigest()


def asked(d, rows):
    """Which ways count: the player's own kind, wholly recorded, not carried off by a gate or a rocket."""
    came = d["way"][rows][..., :3]
    return d["mine"][rows] & came.isfinite().all(-1).all(-1) & (came[:, :, -1, :2].norm(dim=-1) < FAR)


def lives(d, rows):
    """Which playthrough each moment belongs to. One seed of a game was played from several beginnings: two moments are of one life if what they remember of the same beats is the same."""
    out, groups = {}, {}
    for i in sorted(rows, key=lambda i: int(d["tick"][i])):
        groups.setdefault((d["games"][i], d["seeds"][i], d["whence"][i]), []).append(i)
    for name, some in groups.items():
        known = []  # the latest moment of each life
        for i in some:
            home = None
            for n, j in enumerate(known):
                gap = int(d["tick"][i] - d["tick"][j])
                both = d["t_ok"][j][gap:600] & d["t_ok"][i][: 600 - gap] if gap < 600 else torch.zeros(0, dtype=torch.bool)
                alike = (d["t_pads"][j][gap:600] == d["t_pads"][i][: 600 - gap]).all(-1)[both].float().mean() if both.any() else 0.5  # too far apart to say: the same, unless another one fits
                if alike >= 0.5 and (home is None or alike > home[0]):
                    home = float(alike), n
            n = home[1] if home else len(known)
            known[n:n + 1] = [i]
            out[i] = " ".join(map(str, (*name, n)))
    return out


def tidy(d, rows):
    """The fields under plain names, everything as seen from the body as it stands and looks now, lengths in body heights."""
    g = lambda k: d[k][rows]
    way, yaw, came = g("t_way"), g("t_yaw"), g("way")[..., :3]
    # the recorder marked a button as used from the beginning of the stretch in which the game first spoke of it: nobody may know it before that moment
    return {k: g(k) for k in ("pads", "seen", "seen_at", "seen_ok", "been_at", "been_ok", "told", "does", "before_pads", "before_at", "before_felt", "before_have", "before_age", "before_alike")} | dict(
        trail=swing(way - way[:, -1:], yaw[:, -1:].expand_as(yaw)).nan_to_num(), trail_turn=round_(yaw - yaw[:, -1:]), trail_pads=g("t_pads"), trail_ok=g("t_ok"),
        way=came.nan_to_num().clone(), events=g("events").clamp(0, 1).ceil(), worth=g("worth"), mine=asked(d, rows), before_turn=round_(g("before_turn")), used=g("used") * g("does").bool().any(-1),
    )


def main(out, cuts):
    torch.set_num_threads(16)
    files, seen, rows = [torch.load(f, map_location="cpu", mmap=True, weights_only=False) for f in cuts], set(), []
    many = [asked(d, slice(None)).sum(1).tolist() for d in files]
    for n, d in enumerate(files):  # a stretch may lie on the shelves of two rounds: every moment counts once
        for i, g in enumerate(d["games"]):
            key = stamp(d, i)
            if key not in seen and many[n][i] and g not in ODD:
                seen.add(key), rows.append((g, n, i))
    print(sum(len(d["games"]) for d in files), "moments,", len(rows), "different ones")
    whose = [lives(d, [i for _, m, i in rows if m == n]) for n, d in enumerate(files)]
    lot = random.Random(20261224)
    os.makedirs(out + "/public", exist_ok=True), os.makedirs(out + "/private", mode=0o700, exist_ok=True)

    def gather(some):
        parts = [tidy(d, torch.tensor([i for g, m, i in some if m == n])) for n, d in enumerate(files) if any(m == n for _, m, _ in some)]
        order = [(n, files[n], i) for n in range(len(files)) for _, m, i in some if m == n]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]} | dict(games=[d["games"][i] for _, d, i in order], life=[whose[n][i] for n, _, i in order], key=[stamp(d, i) for _, d, i in order])

    for name, games in EXAMS.items():
        some = []
        for g in games:
            here = [r for r in rows if r[0] == g and many[r[1]][r[2]] >= 8]  # ways that ended at once were not kept as its own: a question with hardly any left would say so
            some += sorted(lot.sample(here, min(EACH, len(here))))
        x = gather(some)
        x["pads"] = x["pads"] * x["mine"][..., None, None]  # the others were picked by a helper who knew how they end, and partly rewritten after that: they must not be seen in a question
        torch.save(x, f"{out}/private/{name}.pt")
        print(name, len(x["games"]), "moments of", {g: (x["games"].count(g), len({l for l in x["life"] if l.split()[0] == g})) for g in games}, "(moments, lives)")
    lessons = gather([r for r in rows if r[0] not in sum(EXAMS.values(), [])])
    torch.save(lessons, out + "/public/lessons.pt")
    print("lessons", len(lessons["games"]), "moments of", len(set(lessons["games"])), "games", round(os.path.getsize(out + "/public/lessons.pt") / 2**30, 1), "GB")


def prove(out):
    """What was wrong once must not be wrong again: reviewers found two meanings of the stick mixed in the first version, and what came next lying in the past."""
    x = {k: torch.load(f"{out}/{d}/{k}.pt", map_location="cpu", mmap=True, weights_only=False) for d, k in (("public", "lessons"), ("private", "open"), ("private", "sealed"))}
    names = {k: set(v["games"]) for k, v in x.items()}
    assert not (names["lessons"] & names["open"] or names["lessons"] & names["sealed"] or names["open"] & names["sealed"]), "a game lies in two parts"
    for k, d in x.items():
        some = torch.randperm(len(d["games"]), generator=torch.Generator().manual_seed(0))[:3000]
        g = lambda f: d[f][some].float()
        push, end, cam, mine = (g("pads")[..., :2] / 100).cumsum(2)[:, :, -1], g("way")[:, :, -1, :2], (g("pads")[..., 2].abs() / 100).mean(2) > 0.3, d["mine"][some]
        far = mine & (push.norm(dim=-1) > 3) & (end.norm(dim=-1) > 1)
        same = torch.cosine_similarity(push, end, dim=-1)
        have, at = d["before_have"][some], g("before_at")
        old = (g("before_pads")[..., :2] / 100).unflatten(2, (8, 3)).sum(3)  # what was pushed in each stretch, and where it went
        go = at.diff(dim=2)[..., :2]
        moved = have & (old.norm(dim=-1) > 1.5) & (go.norm(dim=-1) > 0.4)
        then = torch.cosine_similarity(old, go, dim=-1)
        turned = (g("before_turn").abs() > 0.5)[..., None].expand_as(moved)
        print(f"{k:8} the way leads where it is pushed: {same[far & cam].mean():.2f} with the camera stick held, {same[far & ~cam].mean():.2f} without | earlier ways: {then[moved & turned].mean():.2f} seen from another side, {then[moved & ~turned].mean():.2f} from the same")
        assert abs(same[far & cam].mean() - same[far & ~cam].mean()) < 0.1 and abs(then[moved & turned].mean() - then[moved & ~turned].mean()) < 0.15, "the sticks do not mean one thing"
        gone = ~have
        assert k == "lessons" or not d["pads"][~d["mine"]].any(), "a question shows ways that were picked by how they end"
        assert not go[gone].any() and not g("before_felt")[gone].any() and not g("before_pads").unflatten(2, (8, 3))[gone].any(), "unknown stretches hold something"
        assert not g("trail")[:, -1].any() and not g("trail_pads")[:, -1].any(), "the trail knows what comes now"
    print("proved")


if __name__ == "__main__":
    if sys.argv[1] != "prove":
        main(sys.argv[1], sys.argv[2:])
    prove(sys.argv[2] if sys.argv[1] == "prove" else sys.argv[1])
