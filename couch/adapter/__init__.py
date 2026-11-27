import importlib

GAMES = {"sm64": "couch.adapter.fleet", "doom": "couch.adapter.doom"}
PLAY = {"sm64": "couch.adapter.sm64_senses", "doom": "couch.adapter.doom_senses"}


def make(game, n, run_dir, seed, **kw):
    return importlib.import_module(GAMES[game]).make(n, run_dir, seed, **kw)


def game(name):
    if name not in PLAY:
        raise SystemExit(f"{name} has no senses for One yet: it needs BUTTONS, fleet, Senses, Saves and Judge as in couch/adapter/sm64_senses.py")
    return importlib.import_module(PLAY[name])
