from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def _merge(a, b):
    for k, v in b.items():
        a[k] = _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def load(game=None, run=None):
    cfg = yaml.safe_load((HERE / "default.yaml").read_text())
    if game:
        _merge(cfg, yaml.safe_load((HERE / f"{game}.yaml").read_text()))
    if run is not None and (Path(run) / "config.yaml").exists():
        _merge(cfg, yaml.safe_load((Path(run) / "config.yaml").read_text()))
    return cfg
