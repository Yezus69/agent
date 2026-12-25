"""Pretrained nets from the local cache."""
import glob
import json
import logging
import sys
import types
from pathlib import Path


def load_da3(dev, name="DA3-SMALL"):
    e = types.ModuleType("depth_anything_3.utils.export")  # its exporters need packages this machine lacks
    e.export = None
    sys.modules["depth_anything_3.utils.export"] = e
    from depth_anything_3.cfg import create_object
    from depth_anything_3.utils.logger import logger
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    logger.info = lambda *a, **k: None
    logging.disable(logging.INFO)
    snap = glob.glob(str(Path.home() / f".cache/huggingface/hub/models--depth-anything--{name}/snapshots/*"))[0] + "/"
    net = create_object(OmegaConf.create(json.load(open(snap + "config.json"))["config"]))
    net.load_state_dict({k.removeprefix("model."): v for k, v in load_file(snap + "model.safetensors").items()}, strict=False)
    return net.to(dev).eval()
