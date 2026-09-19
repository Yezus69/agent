from pathlib import Path

import yaml


def load(game):
    return yaml.safe_load((Path(__file__).resolve().parent / f"{game}.yaml").read_text())
