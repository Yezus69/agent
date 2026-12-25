"""The words in which a game's things are written down, and the reader. A page of the notebook = how a thing looks x what I do = what comes of it.
python words.py FILE...   counts what is in order and shows every line that is not"""
import re
import sys
import unicodedata

LOOK = """tiny small big huge
round flat long spiky boxy pointed ring hollow
wood stone metal glass plant flesh fire water ice cloth paper bone slime electric dirt lava
red green blue yellow white black gold purple brown grey pink
person animal insect bird fish monster ghost skeleton robot vehicle door gate chest crate barrel jar lever button wheel key coin gem star heart bottle food mushroom flower egg weapon shield book sign picture statue flag lamp torch bed rope ladder stairs platform bridge pipe hole wall fence cannon bomb balloon mirror machine tree grass rock pool corpse bag
glows blinks spins floats flies walks runs still sleeps chases-me looks-at-me shoots smokes makes-noise cracked moves-up-down moves-sideways marked closed open
on-ground on-wall on-ceiling high-up in-water at-edge on-path behind-bars on-top alone in-row in-group""".split()
ACT = "touch hit jump_on use shoot stay push".split()
END = "nothing hurts kills heals collects wins opens refuses breaks moves carries talks changes wakes".split()


def read(text):
    """-> [(game, [(looks, act, end), ...]), ...], [bad lines]"""
    games, bad = [], []
    for l in text.split("\n"):
        l = l.strip().strip("`")
        if l.startswith("## "):
            games.append((l[3:].split("|")[0].strip(), []))
        elif "|" in l and games:
            looks, _, rest = l.lstrip("- ").partition("|")
            L, P = looks.split(), [p.partition("=")[::2] for p in rest.replace("|", " ").split()]
            wrong = [w for w in L if w not in LOOK] + [f"{a}={e}" for a, e in P if a not in ACT or e not in END]
            if wrong or not L or not P:
                bad.append(f"{games[-1][0]}: {l[:90]}   <- {' '.join(wrong) or 'empty'}")
            L = [w for w in L if w in LOOK]
            if L:
                games[-1][1].extend((tuple(sorted(set(L), key=LOOK.index)), a, e) for a, e in P if a in ACT and e in END)
    return [g for g in games if g[1]], bad


def plain(name):
    """so that two authors' names for one game are the same"""
    n = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))   # Okami with and without its bar
    n = re.sub(r"\(.*?\)", "", n.lower()).replace("&", "and")
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"^the ", "", n)).strip()


COMMON = """super world adventure adventures legend legends tale tales dark final star stars wars space dead life city game games king kings dragon quest last black blue white red green gold golden
silver ninja ghost ghosts island islands story stories fantasy hero heroes battle edition part episode return rise revenge warriors warrior street shadow shadows night nights house time deep land lands
little knight knights lost secret secrets magic master monster monsters power planet machine blood stone fire water moon light rain with from into over under after before beyond without inside
turbo deluxe remake remastered origins zero ultimate classic special forever chronicles saga kingdom kingdoms empire castle tower dungeon hunter hunters fighter fighters force forces combat attack
strike racing rally driver road river ocean forest garden farm valley mountain hill dream dreams heart mind iron steel wild cold crystal curse evil fall fallen escape journey""".split()


def series(name):
    """the words that make two titles one series: metroid prime and super metroid, fallout and fallout 3"""
    w = plain(name).split()
    return {x for x in w if len(x) >= 4 and x not in COMMON and not x.isdigit()} or {" ".join(w)}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        G, bad = read(open(f).read())
        print(f"{f}: {len(G)} games, {sum(len(g[1]) for g in G)} pages, {len(bad)} lines not in order")
        print("\n".join(bad[:15]))
