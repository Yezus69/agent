"""The one brain of the whole team: what everybody works on. It sees, remembers, points at where it wants to go, lays out ways of going on, weighs them and moves the thumbs, ten times a second, for n bodies at once.
It is this core and PARTS, one file each with a class Part(Base), hung in at the places named in Base. Several parts at one place add up or the surest one wins, so that parts of different makers live side by side.
In every life the judge tosses for each part whether it is on. A part that breaks is taken out and the game goes on without it."""
import io
import os
import sys
import threading
import time
import traceback
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from yard.player import AHEAD, BUTTONS, NB, Brain, Player, swing, turned_by
from yard.reader import Signs
from yard.words import booklet

PLAY = os.environ["PLAY"]  # there: yard/ (the player's code), eyes.pt, brain.pt, kept/ (weights learned by the team)
PARTS = globals().get("PARTS", {})  # {name: its code}, in the order in which they are asked
KEY = globals().get("KEY", "")  # stands before what the brain itself reports about its parts
FEW, STRETCH, NEAR = 4, 3, 4.0  # on the way: so many moves the hands draw anew every so many beats, and the one foreseen to be worth most is gone on with, among them the one it is about. Nearer than NEAR body heights to where it wants to go: the best of all 128, at every beat
OWN = 32  # milliseconds the brain itself takes for eleven bodies on a card of its own
FREE = 40  # of the 128 ways the last so many may be taken by parts with ideas of their own


LOADS = []  # the nets that are being loaded at this moment, whichever thread does it


def nets_aside():
    """transformers changes the number format of the whole program while it builds a net. A part that loads one in a thread of its own would spoil what all others compute meanwhile: from here on only the thread that loads sees the change"""
    from contextlib import contextmanager

    from torch.overrides import TorchFunctionMode
    from transformers import modeling_utils

    plain, by_value = {torch.empty, torch.zeros, torch.ones, torch.rand, torch.randn}, {torch.full, torch.tensor, torch.arange, torch.linspace}

    class Format(TorchFunctionMode):
        def __init__(self, dtype):
            super().__init__()
            self.dtype = dtype

        def __torch_function__(self, f, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if kwargs.get("dtype") is None and (f in plain or f in by_value and any(isinstance(x, float) for a in (*args, *kwargs.values()) for x in (a if isinstance(a, (list, tuple)) else [a]))):
                kwargs["dtype"] = self.dtype
            return f(*args, **kwargs)

    @contextmanager
    def here(dtype, name=None):
        with Format(dtype):
            yield

    load = modeling_utils.PreTrainedModel.from_pretrained.__func__

    def counted(cls, *a, **k):
        LOADS.append(cls)
        try:
            net, want = load(cls, *a, **k), k.get("dtype")
            if isinstance(want, torch.dtype) and isinstance(net, torch.nn.Module) and not getattr(cls, "_keep_in_fp32_modules", None):
                for p in net.parameters():
                    if p.is_floating_point() and p.dtype != want:  # one made in a way the thread's own format does not reach
                        p.data = p.data.to(want)
            return net
        finally:
            LOADS.pop()

    modeling_utils.local_torch_dtype, modeling_utils.PreTrainedModel.from_pretrained = here, classmethod(counted)


class Base:
    """What a part is made from. n bodies at once, tensors on self.dev; self.on (n, bool): in which bodies it is switched on just now. Whatever a hook gives back is used in those bodies only; if you change the player yourself
    (self.P.lead, .order_press, .hints ..), do it for them only, and never write into `now`: who is caught at it is taken out of the run. All hooks may be left out. Places are in body heights in the frame of the life (now.way is where the body stands), unless it says otherwise."""

    MOVES = 0  # how many ways ideas() gives, at most 16
    NEEDS = ()  # names of parts it cannot do without, as ("signs",): self.brain.parts["signs"]. It is on only where they are on, and they are asked before it

    def __init__(self, brain):
        self.brain, self.P, self.n, self.dev, self.on = brain, brain.P, brain.n, brain.dev, None

    def begin(self, i, book):
        """Body i begins a life, in a new game or at another point of one it was in. book: title, manual, buttons {name: what it does}. What was learned in earlier lives may be kept"""

    def read(self, i, page):
        """What stands on the screen of body i, once a second: page["lines"] [(text, (x, y, w, h) in shares of the picture)], page["hints"] {button: what it does now, as numbers}. -> the page, changed, or None"""

    def notice(self, now):
        """After it has seen and before it decides. The place to remember things"""

    def want(self, now):
        """-> (place (n, 3), how sure (n) from 0 to 1): go there next. The surest part wins if it is surer than the mind itself is of its next step (now.sure[:, 1]); 0 says nothing"""

    def ideas(self, now):
        """-> (n, MOVES, 24, 18): ways of going on nobody has thought of; 24 beats of the pads, the stick over the ground as the picture looks now"""

    def weigh(self, now, ways, path, bad, worth):
        """-> (n, 128): what it adds to the worth of each way. path (n, 128, 8, 3) where it leads, bad (n, 128) how bad, worth (n, 128) as foreseen. worth.std(1) is a good measure"""

    def keep(self, now):
        """-> (n, bool): go through with now.plan, take nothing else in this beat"""

    def thumbs(self, now, do):
        """-> (n, 18): the last word on what is pressed in this beat"""


class Parts(dict):
    """All parts in this run, by name; the plain name finds the version that is in"""

    def __missing__(self, key):
        return next(p for n, p in self.items() if n.split("~")[0] == key)


class Agent:
    def __init__(self, n, dev, seed):
        self.n, self.dev, self.beat, self.life, self.new = n, torch.device(dev), 0, [0] * n, [False] * n
        self.P = Player(PLAY + "/eyes.pt", Brain(), n, dev, fast=self.dev.type == "cuda")
        self.P.take(PLAY + "/brain.pt")
        self.signs, self.dice = Signs(dev), torch.Generator(device=dev).manual_seed(seed)
        self.pages, self.film, self.cost, self.led = [None] * n, [], {}, torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.parts, self.on, self.lot, self.slots, free = Parts(), {}, {}, {}, 128
        sys.modules["brain"] = sys.modules.get(__name__)  # so that a part can say: from brain import Base
        if any("transformers" in code for code in PARTS.values()):
            nets_aside()
        for name, code in PARTS.items():
            try:
                m = ModuleType(name)
                m.__file__ = name + ".py"
                exec(compile(code, name + ".py", "exec"), m.__dict__)
                self.on[name], self.lot[name] = torch.ones(n, dtype=torch.bool, device=self.dev), [True] * n
                self.parts[name] = m.Part(self)
                k = min(16, self.parts[name].MOVES)
                if k and free - k >= 128 - FREE:
                    self.slots[name], free = (free - k, free), free - k
            except Exception:
                self.broke(name, "waking up")
        for i in range(n):  # what is compiled is compiled now, not in the first game
            self.begin(i, dict(title="A game", manual="Run and jump.", buttons=dict(a="jump")))
        beats, woke = [], time.perf_counter()
        for k in range(21 if self.dev.type == "cuda" else 3):
            quiet = 0
            while k == 9 and LOADS + [0] * (quiet < 20) and time.perf_counter() - woke < 150:  # nobody plays before the nets of all parts are there
                quiet = 0 if LOADS else quiet + 1
                time.sleep(0.1)
            self.timing, t = max(0, k - 8) if self.dev.type == "cuda" else k + 1, time.perf_counter()  # what every part takes of the tenth of a second, over twelve of them
            self.act(np.random.default_rng(0).integers(0, 255, (n, 480, 640, 3), np.uint8), np.ones(n, bool))
            beats += [time.perf_counter() - t] if self.timing else []
        self.timing, self.film = 0, []
        own = 1000 * min(b - sum(c[:, j].sum() for c in self.cost.values()) for j, b in enumerate(beats))  # what the brain takes without them: when something else runs on the card, all of it is slower alike
        for name, c in self.cost.items():  # not the worst beat, which may be chance, but the second worst: work that is done every so many beats has to fit too; and what it takes when it reads
            print(f"{KEY}PART {name} TAKES {1000 * (np.sort(c[0, : len(beats)])[-2] + min(c[1][c[1] > 0], default=0)) * min(1, OWN / max(own, 1)):.1f} ms a beat", flush=True)

    # ---- the parts

    def broke(self, name, where):
        """It is out for the rest of this run, in every body; its maker gets this from the log"""
        print(f"{KEY}PART {name} BROKE while {where}, beat {self.beat}: " + traceback.format_exc(limit=-3).strip().replace("\n", " | ")[-900:], flush=True)
        self.parts.pop(name, None)
        for other in [k for k, p in self.parts.items() if name.split("~")[0] in p.NEEDS]:
            print(f"{KEY}PART {other} STOPS: it needs {name}", flush=True)
            self.parts.pop(other, None)

    def fit(self, hook, name, x):
        """What a part gave back, in the shape in which it is used"""
        n, d = self.n, self.dev
        if hook == "read":
            return dict(x, lines=list(x["lines"]), hints=dict(x["hints"]), vec=x["vec"], at=x["at"])
        if hook == "notice":
            return x
        if hook == "want":
            place, sure = x
            return torch.as_tensor(place, device=d).float().reshape(n, 3), torch.nan_to_num(torch.as_tensor(sure, device=d).float().reshape(n)).clamp(0, 1)
        shape = dict(ideas=(n, self.parts[name].MOVES, AHEAD, 4 + NB), weigh=(n, 128), keep=(n,), thumbs=(n, 4 + NB))[hook]
        return torch.nan_to_num(torch.as_tensor(x, device=d).float().reshape(shape)) if hook != "keep" else torch.as_tensor(x, device=d).bool().reshape(shape)

    def ask(self, hook, *a, on_with=None):
        """Every part that has something to say at this place -> [(name, where it is on, what it says)]. on_with: the argument that goes from part to part, each changing what the one before has left (in the bodies where it is on) -> what it is in the end"""
        a, out = list(a), []
        for name, p in list(self.parts.items()):
            if getattr(type(p), hook) is getattr(Base, hook):
                continue
            if self.timing and self.dev.type == "cuda":
                torch.cuda.synchronize()  # what the brain itself has begun is not this part's time
            p.on, t = self.on[name].clone(), time.perf_counter()
            try:
                x = getattr(p, hook)(*[y.clone() if torch.is_tensor(y) else {k: dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v for k, v in y.items()} if isinstance(y, dict) else y for y in a])  # copies: what it does to them in place is its own affair
                x = None if x is None else self.fit(hook, name, x)
                if x is None:
                    pass
                elif on_with is None:
                    out.append((name, self.on[name], x))
                elif hook == "read":
                    a[on_with] = x if self.lot[name][a[0]] else a[on_with]
                else:
                    a[on_with] = torch.where(self.on[name][:, None], x.to(a[on_with]), a[on_with])
            except Exception:
                self.broke(name, hook)
                continue
            if self.timing:
                if self.dev.type == "cuda":
                    torch.cuda.synchronize()
                self.cost.setdefault(name, np.zeros((2, 12)))[int(hook == "read"), self.timing - 1] += time.perf_counter() - t
        return out if on_with is None else a[on_with]

    # ---- life

    @torch.inference_mode()
    def begin(self, i, book):
        """Body i is put into a game: book = dict(title, manual, buttons={name: what it does}, on=[parts that are on in this life; left out: all])."""
        on = book.pop("on", None) if isinstance(book, dict) else None
        self.life[i], self.new[i], self.pages[i] = self.life[i] + 1, True, None
        for name in self.parts:
            self.on[name][i] = self.lot[name][i] = on is None or name in on
        self.P.begin(i, *booklet(book, self.signs.read))
        self.led[i] = False
        for name, p in list(self.parts.items()):
            p.on = self.on[name].clone()
            try:
                p.begin(i, dict(book) if isinstance(book, dict) else book)
            except Exception:
                self.broke(name, "begin")

    @torch.inference_mode()
    def act(self, pictures, alive):
        """pictures (n, 480, 640, 3) uint8, what every body sees now; alive (n): which of them play. -> (n, 18), each from -1 to 1, pressed for the next tenth of a second:
        left stick right/forward, right stick right/up, then a b x y l r zl zr start select up down left right (above 0.5: down)"""
        P, dev = self.P, self.dev
        rgb = torch.from_numpy(np.array(pictures)).to(dev, non_blocking=True)
        for (i, life), page in self.signs.got(wait=self.beat % 10 == 0):  # the words on the screen are read aside, once a second, and known a second later at the latest
            if life == self.life[i] and page:
                page = self.ask("read", i, page, on_with=1)
                self.pages[i] = page
                P.signs(i, page)
        who = [i for i in range(self.n) if alive[i] and (self.beat % 10 == 0 or self.new[i])]
        if who:
            self.signs.look(rgb[who], [(i, self.life[i]) for i in who])
            for i in who:
                self.new[i] = False
        P.act(F.avg_pool2d(rgb.permute(0, 3, 1, 2).float(), 2).permute(0, 2, 3, 1).round().clamp(0, 255).to(torch.uint8).contiguous())  # sees, remembers, points at where it wants to go
        if P.plan is None:
            P.plan, P.looked = torch.zeros(self.n, AHEAD, 4 + NB, device=dev), P.memo["yaw"].clone()
            P.fresh_plan[:] = True
        way, heeds = P.memo["way"].float(), P.heeds.float()
        now = self.now = SimpleNamespace(beat=self.beat, alive=torch.as_tensor(alive, device=dev), rgb=rgb, pages=self.pages, life=self.life,  # what the parts get to know
            way=way, yaw=P.memo["yaw"].float(), goal=P.picked[:, 0].float(), next=P.picked[:, 1].float(), sure=P.sure.float(), to=heeds[:, 1, :3], far=heeds[:, 1, :2].norm(dim=-1),
            gained=P.out["felt"][:, 0] > 0, hurt=P.out["felt"][:, 1] > 0, died=P.out["felt"][:, 2] > 0, dull=P.dull, named=P.hints.abs().sum(-1) > 0, used=P.used > 0, plan=P.plan)  # fmt: skip
        self.ask("notice", now)
        self.lead(now)
        do = self.go_on(now)
        do = self.ask("thumbs", now, do, on_with=1)
        self.note(now, do)
        self.beat += 1
        do = do.float().clamp(-1, 1).cpu().numpy() * np.asarray(alive)[:, None]
        P.pressed(do, alive)
        return do

    def lead(self, now):
        """The surest part says where to go next, if it is surer than the mind"""
        P, best, to = self.P, now.sure[:, 1].clone(), now.next.clone()
        won = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for _, on, (place, sure) in self.ask("want", now):
            better = on & (sure > best)
            best, to, won = torch.where(better, sure.float(), best), torch.where(better[:, None], place.float(), to), won | better
        P.wanted[:, 1] = torch.where(won[:, None], to, P.wanted[:, 1].float()).to(P.wanted)
        P.near[:, 1] = torch.where(won, (0.2 * (to - now.way)[:, :2].norm(dim=-1)).clamp_min(1), P.near[:, 1].float()).to(P.near)
        P.shown[:, 1] = torch.where(won, torch.full_like(P.shown[:, 1], P.t), P.shown[:, 1])
        P.wants[:, 1] = torch.where(won, torch.ones_like(P.wants[:, 1]), torch.where(self.led, torch.zeros_like(P.wants[:, 1]), P.wants[:, 1]))
        self.led = won

    def go_on(self, now):
        """What the thumbs do now -> (n, 18). A way is 24 beats of stick (over the ground, as the picture looks when it is laid) and buttons."""
        P, n, each = self.P, self.n, torch.arange(self.n, device=self.dev)
        ways = P.lay()  # (n, 128, 24, 18): the first 84 as the hands have them in mind, the rest plain ones: one button held, tapped or pressed once; a look round
        ways[..., 4:] *= (~P.quiet[:, None] | (P.wished > 0))[:, None, None]
        plan = torch.cat([P.plan[:, 1:], P.plan[:, -1:]], 1)  # the one it is about, one beat on; seen from another side it reads otherwise
        plan = torch.cat([swing(plan[..., :3], (P.memo["yaw"] - P.looked)[:, None])[..., :2], plan[..., 2:]], -1)
        ways[:, 0] = torch.where(P.fresh_plan[:, None, None], ways[:, 0], plan)
        open_ = torch.zeros(n, 128, dtype=torch.bool, device=self.dev)
        open_[:, : FEW + 1] = True
        now.plan = ways[:, 0]
        for name, on, new in self.ask("ideas", now):
            if name in self.slots:
                a, z = self.slots[name]
                ways[:, a:z] = torch.where(on[:, None, None, None], new.to(ways), ways[:, a:z])
                open_[:, a:z] |= on[:, None]
        path, bad, worth = P.foresee(ways)  # where each leads (n,128,8,3), how bad it would be, what it would be worth; always all of them, for that is what is compiled
        near = (now.far < NEAR) & (P.heeds[:, 1, 3] > 0.05)
        more = torch.zeros_like(worth)
        for _, on, new in self.ask("weigh", now, ways, path, bad, worth):
            more += torch.where(on[:, None], new.to(worth), 0.0)
        pick = (worth + more).masked_fill(~(open_ | near[:, None]), -torch.inf).argmax(1)
        new = P.fresh_plan | near | (self.beat % STRETCH == 0)
        for _, on, stay in self.ask("keep", now):
            new &= ~(on & stay.bool())
        P.mull, P.plan, P.looked = (ways, path, bad, worth), torch.where(new[:, None, None], ways[each, pick], plan), P.memo["yaw"].clone()
        P.fresh_plan[:] = False
        now.near, now.pick = near, torch.where(new, pick, 0)
        return turned_by(P.plan[:, 0], P.soon)

    def note(self, now, do):
        """The diary of all bodies, for the makers to look into afterwards (runs/NUMBER/trace.pt): numbers of every beat, words and a small picture every second"""
        P = self.P
        self.film.append((torch.cat([do.float(), now.way, now.yaw[:, None], now.goal, now.next, now.sure, now.to, now.far[:, None], now.near[:, None], now.pick[:, None], now.gained[:, None], now.hurt[:, None], now.died[:, None], now.dull[:, None].float(), now.named.float(), torch.tensor(self.life, device=self.dev)[:, None], now.alive[:, None].float()], 1).half(),
            [l["lines"] if l else [] for l in self.pages] if self.beat % 10 == 0 else None, F.avg_pool2d(now.rgb.permute(0, 3, 1, 2).float(), 5).to(torch.uint8) if self.beat % 10 == 0 else None))  # fmt: skip
        if self.beat % 600 == 599:
            film = list(self.film)
            threading.Thread(target=self.save, args=(film,), daemon=True).start()

    FIELDS = "pads:18 way:3 yaw:1 goal:3 next:3 sure:2 to:3 far:1 near:1 pick:1 gained:1 hurt:1 died:1 dull:1 named:14 life:1 alive:1"

    def save(self, film):
        try:
            import cv2

            pics = [[cv2.imencode(".jpg", im[[2, 1, 0]].permute(1, 2, 0).cpu().numpy())[1] for im in p] for _, _, p in film if p is not None]
            out = io.BytesIO()
            torch.save(dict(fields=self.FIELDS, beats=torch.stack([x for x, _, _ in film]).cpu(), words=[w for _, w, _ in film if w is not None], pictures=pics, parts=list(PARTS)), out)
            with open("trace.part", "wb") as f:
                f.write(out.getvalue())
            os.replace("trace.part", "trace.pt")
        except Exception:
            print("the diary could not be written: " + traceback.format_exc(limit=-2).strip().replace("\n", " | "), flush=True)
