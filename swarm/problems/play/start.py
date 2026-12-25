"""Where everybody starts: the player as it is, 94 hours of practice in other games, its weights frozen while it plays.
An agent is one file with a class Agent. It gets pictures and the booklet and gives back what the thumbs do, ten times a second; what happens in between is up to it."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from yard.player import Brain, Player, swing, turned_by
from yard.reader import Signs
from yard.words import booklet

PLAY = os.environ["PLAY"]  # there: yard/ (the player's code), eyes.pt, brain.pt, kept/ (what earlier tries have learned and put into kept.pt)
REAL_TIME = False  # True: the games run by the clock even when the answers come sooner. Say so if anything in here thinks aside, or it would be thinking in slow motion
BIG = False  # True: it needs the card with 72 GB; the others have 24, and the games take 6 of them
FEW, STRETCH, NEAR = 4, 3, 4.0  # on the way: so many moves the hands draw anew every so many beats; the one foreseen to be worth most is gone on with, among them the one it is about. Nearer than NEAR body heights to where it wants to go: the best of all 128, anew at every beat. FEW 127, STRETCH 1: always so, as it was until today

# def learn(seconds, seed): called once before the games begin, for whatever is to be learned first (from LESSONS, see the brief). torch.save(.., "kept.pt") keeps it for later tries.


class Agent:
    def __init__(self, n, dev, seed):
        self.n, self.dev, self.beat, self.life, self.new = n, torch.device(dev), 0, [0] * n, [False] * n
        self.P = Player(PLAY + "/eyes.pt", Brain(), n, dev, fast=True)
        self.P.take(PLAY + "/brain.pt")
        self.signs, self.dice = Signs(dev), torch.Generator(device=dev).manual_seed(seed)
        for i in range(n):  # what is compiled is compiled now, not in the first game
            self.begin(i, dict(title="A game", manual="Run and jump.", buttons=dict(a="jump")))
        for _ in range(12):
            self.act(np.random.default_rng(0).integers(0, 255, (n, 480, 640, 3), np.uint8), np.ones(n, bool))

    @torch.inference_mode()
    def begin(self, i, book):
        """Body i is put into a game: book = dict(title, manual, buttons={name: what it does}). It may be a game it was in before, at another point."""
        self.life[i], self.new[i] = self.life[i] + 1, True
        self.P.begin(i, *booklet(book, self.signs.read))

    @torch.inference_mode()
    def act(self, pictures, alive):
        """pictures (n, 480, 640, 3) uint8, what every body sees now; alive (n): which of them play. -> (n, 18), each from -1 to 1, pressed for the next tenth of a second:
        left stick right/forward, right stick right/up, then a b x y l r zl zr start select up down left right (above 0.5: down)"""
        P = self.P
        rgb = torch.from_numpy(np.array(pictures)).to(self.dev, non_blocking=True)
        for (i, life), page in self.signs.got(wait=self.beat % 10 == 0):  # the words on the screen are read aside, once a second, and known a second later at the latest, by the clock of the game
            if life == self.life[i] and page:
                P.signs(i, page)
        who = [i for i in range(self.n) if alive[i] and (self.beat % 10 == 0 or self.new[i])]
        if who:
            self.signs.look(rgb[who], [(i, self.life[i]) for i in who])
            for i in who:
                self.new[i] = False
        self.beat += 1
        P.act(F.avg_pool2d(rgb.permute(0, 3, 1, 2).float(), 2).permute(0, 2, 3, 1).round().clamp(0, 255).to(torch.uint8).contiguous())  # sees, remembers, points at where it wants to go
        do = self.go_on().float().cpu().numpy() * alive[:, None]
        P.pressed(do, alive)
        return do

    def go_on(self):
        """What the thumbs do now -> (n, 18). A way is 24 beats of stick (over the ground, as the picture looks when it is laid) and buttons."""
        P, n, each = self.P, self.n, torch.arange(self.n, device=self.dev)
        if P.plan is None:
            return P.decide(self.dice, 0.0)
        ways = P.lay()  # (n, 128, 24, 18): the first 84 as the hands have them in mind, the rest plain ones: one button held, tapped or pressed once; a look round
        ways[..., 4:] *= (~P.quiet[:, None] | (P.wished > 0))[:, None, None]
        plan = torch.cat([P.plan[:, 1:], P.plan[:, -1:]], 1)  # the one it is about, one beat on; seen from another side it reads otherwise
        plan = torch.cat([swing(plan[..., :3], (P.memo["yaw"] - P.looked)[:, None])[..., :2], plan[..., 2:]], -1)
        ways[:, 0] = torch.where(P.fresh_plan[:, None, None], ways[:, 0], plan)
        path, bad, worth = P.foresee(ways)  # where each leads (n,128,8,3), how bad it would be, what it would be worth; always all of them, for that is what is compiled
        far = (P.picked[:, 1] - P.memo["way"]).float()[:, :2].norm(dim=-1)  # to the next place it wants to go to
        near = (far < NEAR) & (P.sure[:, 1] > 0.05)
        pick = torch.where(near, worth.argmax(1), worth[:, : FEW + 1].argmax(1))
        new = P.fresh_plan | near | (self.beat % STRETCH == 0)
        P.mull, P.plan, P.looked = (ways, path, bad, worth), torch.where(new[:, None, None], ways[each, pick], plan), P.memo["yaw"].clone()
        P.fresh_plan[:] = False
        return turned_by(P.plan[:, 0], P.soon)
