import hashlib

import torch

NSC = 8
EVENTS = ("objective", "progress", "hurt")


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def weights_hash(state, parts=("",)):
    m = hashlib.sha1()
    for k, v in sorted(state.items()):
        if k.startswith(parts):
            m.update(k.encode())
            m.update(v.detach().float().cpu().numpy().tobytes())
    return m.hexdigest()
