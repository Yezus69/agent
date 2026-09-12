from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def _merge(a, b):
    for k, v in b.items():
        a[k] = _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def load(game=None):
    cfg = yaml.safe_load((HERE / "default.yaml").read_text())
    return _merge(cfg, yaml.safe_load((HERE / f"{game}.yaml").read_text())) if game else cfg
