import copy

import torch


def host_copy(x, pin=False):
    if torch.is_tensor(x):
        out = x.detach().to("cpu", copy=True)
        return out.pin_memory() if pin and torch.cuda.is_available() else out
    if isinstance(x, dict):
        return {k: host_copy(v, pin) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(host_copy(v, pin) for v in x)
    return copy.deepcopy(x)


class Approved:
    def __init__(self):
        self.state, self.sidecar, self.blob = None, None, None
        self.blocked, self.restores, self.checks, self.kl = True, 0, 0, None

    def accept(self, trainer, kl):
        self.state = host_copy(trainer.state_dict(), trainer.device.type == "cuda")
        self.sidecar = copy.deepcopy(trainer.sidecar())
        ps = [
            torch.cat([self.state[k][n].reshape(-1) for n, _ in m.named_parameters()])
            for k, m in (("student", trainer.student), ("assessor", trainer.assessor))
        ]
        self.blob = torch.cat(ps).to(torch.bfloat16)
        self.blocked, self.kl = False, float(kl)
        self.checks += 1

    def reject(self, trainer):
        if self.state is not None:
            trainer.load_state_dict(self.state)
            self.restores += 1
        self.blocked = True
        self.checks += 1

    def publish(self):
        if self.blocked or self.blob is None:
            return None
        return self.blob, copy.deepcopy(self.sidecar)
