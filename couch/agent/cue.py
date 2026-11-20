import torch
from torch import nn
from torch.nn import functional as F


class Access(nn.Module):
    def __init__(self, d, sticks, width, modes=2):
        super().__init__()
        self.sticks, self.modes = sticks, modes
        self.reader = nn.Linear(d, modes + 1)
        self.transition = nn.Parameter(torch.zeros(modes, width))
        self.steer = nn.Linear(d + sticks, modes * 3)
        self.register_buffer("axes", torch.zeros(sticks, 3))
        nn.init.zeros_(self.reader.weight)
        nn.init.zeros_(self.reader.bias)
        nn.init.zeros_(self.steer.weight)
        nn.init.zeros_(self.steer.bias)

    def forward(self, e, previous_pad):
        x = F.layer_norm(e.float(), (e.shape[-1],))
        activation = (2 * self.reader(x).softmax(-1)[..., 1:] - 1).clamp_min(0)
        w = activation @ self.transition
        old = F.one_hot(previous_pad[..., 0].long().clamp(0, self.sticks - 1), self.sticks).float()
        motion = self.steer(torch.cat((x, old), -1)).unflatten(-1, (self.modes, 3))
        stick = (activation[..., None] * motion).sum(-2) @ self.axes.T
        return torch.cat((w[..., :self.sticks] + stick, w[..., self.sticks:]), -1)


class Cue(nn.Module):
    width = 16

    def __init__(self, d, sticks=25, buttons=9):
        super().__init__()
        self.sticks, self.buttons = sticks, buttons
        self.reader = nn.Linear(d, 2)
        self.projection = nn.Linear(d, self.width)
        self.ack = nn.Linear(d, 1)
        self.register_buffer("accept_lag", torch.zeros((), dtype=torch.long))
        self.register_buffer("ack_ticks", torch.ones((), dtype=torch.long))
        self.transition = nn.Parameter(torch.zeros(sticks + 3 * buttons + 1))
        self.access = None
        nn.init.zeros_(self.reader.weight)
        nn.init.zeros_(self.reader.bias)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        nn.init.zeros_(self.ack.weight)
        nn.init.zeros_(self.ack.bias)

    def read(self, e):
        with torch.autocast(e.device.type, enabled=False):
            return self.reader(F.layer_norm(e.float(), (e.shape[-1],))).sigmoid()

    def key(self, e):
        with torch.autocast(e.device.type, enabled=False):
            return self.projection(F.layer_norm(e.float(), (e.shape[-1],)))

    def enable_access(self):
        if self.access is None:
            self.access = Access(self.reader.in_features, self.sticks, self.transition.numel()).to(self.transition.device)
        return self.access

    def tilt(self, logits, previous_pad, status, e=None):
        with torch.autocast(logits.device.type, enabled=False):
            logits = logits.float()
            gain = (2 * status[..., :1] - 1).clamp(0, 1) * (1 - 2 * status[..., 1:2]).clamp(0, 1)
            if previous_pad.shape[-1] != 1 + self.buttons:
                return logits
            known = (previous_pad[..., :1] >= 0) & (previous_pad[..., :1] < self.sticks) & (previous_pad[..., 1:] != 255).all(-1, keepdim=True)
            gain = torch.where(known & gain.isfinite(), gain, 0.)
            w = gain * self.transition.float()
            active = gain > 0
            if self.access is not None and e is not None:
                extra = self.access(e, previous_pad)
                w = w + torch.where(known, extra, 0.)
                active = active | (known & extra.ne(0).any(-1, keepdim=True))
            s, edge, hold, release, fresh = w.split((self.sticks, self.buttons, self.buttons, self.buttons, 1), dim=-1)
            bits = (previous_pad[..., 1:] > 0).float()
            on, off = edge * (1 - bits) + hold * bits, release * bits
            stick, button, switch = logits.split((self.sticks, self.buttons, 1), dim=-1)
            log_mass = (stick.log_softmax(-1) + s).logsumexp(-1, keepdim=True)
            log_mass = log_mass + torch.logaddexp(F.logsigmoid(button) + on, F.logsigmoid(-button) + off).sum(-1, keepdim=True)
            old_score = s.gather(-1, previous_pad[..., :1].long().clamp(0, self.sticks - 1)) + (hold * bits).sum(-1, keepdim=True)
            out = torch.cat((stick + s, button + on - off, switch + fresh + log_mass - old_score), dim=-1)
            return torch.where(active, out, logits)

    def forward(self, e, logits, previous_pad):
        return self.tilt(logits, previous_pad, self.read(e), e)


class CueState:
    def __init__(self, n, device):
        self.pending = torch.zeros(n, Cue.width, device=device)
        self.last_done = torch.zeros(n, device=device)
        self.known = torch.zeros(n, dtype=torch.bool, device=device)
        self.length = torch.zeros(n, dtype=torch.long, device=device)
        self.wait = torch.full_like(self.length, -1)
        self.candidate = torch.zeros(n, Cue.width + 1, device=device)
        self.rows = torch.arange(n, device=device)
        self.history = None
        self.slot = 0

    @torch.no_grad()
    def tick(self, cue, e, reset):
        if self.history is None:
            self.span = int(cue.accept_lag) + 1
            self.timeout = int(cue.ack_ticks)
            self.history = e.new_zeros((len(e), self.span, Cue.width + 1), dtype=torch.float32)
        reset = torch.as_tensor(reset, device=e.device, dtype=torch.bool)
        self.pending = self.pending.masked_fill(reset[:, None], 0.)
        self.known &= ~reset
        self.last_done = self.last_done.masked_fill(reset, 0.)
        self.length = self.length.masked_fill(reset, 0)
        with torch.autocast(e.device.type, enabled=False):
            x = F.layer_norm(e.float(), (e.shape[-1],))
            status = cue.reader(x).sigmoid()
            key = cue.projection(x)
            arrived = cue.ack(x).squeeze(-1) > 0
        offered = status[:, 0] > .5
        ended = (self.length > 0) & ~offered
        at = (self.slot - self.length.clamp(max=self.span)) % self.span
        self.candidate = torch.where(ended[:, None], self.history[self.rows, at], self.candidate)
        self.wait = torch.where(self.wait >= 0, self.wait + 1, self.wait)
        self.wait = torch.where(ended, 0, self.wait).masked_fill(reset | offered, -1)
        self.accepted = (self.wait >= 0) & (self.wait < self.timeout) & arrived
        self.unfinished = self.accepted & (self.candidate[:, -1] < .5)
        self.first_unfinished = self.unfinished & ~self.known
        self.pending = torch.where(self.unfinished[:, None], self.candidate[:, :-1], self.pending)
        self.known |= self.unfinished
        self.last_done = torch.where(self.accepted, self.candidate[:, -1], self.last_done)
        self.wait = self.wait.masked_fill(self.accepted | (self.wait >= self.timeout), -1)
        self.history[:, self.slot] = torch.cat((key, status[:, 1:]), -1)
        self.slot = (self.slot + 1) % self.span
        self.length = torch.where(offered, self.length + 1, 0)
        done = torch.where(offered, status[:, 1], self.last_done)
        return torch.cat((self.pending, status, done[:, None], self.known.float()[:, None]), -1)
