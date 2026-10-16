import importlib

GAMES = {"sm64": "couch.adapter.fleet", "doom": "couch.adapter.doom"}


def make(game, n, run_dir, seed, **kw):
    return importlib.import_module(GAMES[game]).make(n, run_dir, seed, **kw)
