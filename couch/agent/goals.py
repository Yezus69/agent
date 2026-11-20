import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Goals(nn.Module):
    span, choices, width = 6, 8, 64
    far_span = 24

    def __init__(self, d, actions):
        super().__init__()
        self.key = nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, self.width))
        self.state = nn.Linear(d, self.width)
        self.pad = nn.Linear(self.width, actions, bias=False)
        self.plan = nn.Sequential(nn.Linear(d + self.width, 128), nn.GELU(), nn.Linear(128, self.choices * self.width))
        self.pick = nn.Linear(d, self.choices)
        self.value = nn.Linear(self.width, d, bias=False)
        self.far = self.far_pick = None
        self.skills = self.skill_value = None
        self.dynamics = None
        self.aim = self.avatar = self.landmarks = None
        self.revision = None
        self.cue = self.task_in = None
        self.patch_query = self.affordance = None
        self.best_proposal = False
        nn.init.zeros_(self.pad.weight)
        nn.init.zeros_(self.value.weight)

    def extend(self):
        if self.far is not None:
            return
        self.far, self.far_pick = copy.deepcopy(self.plan[-1]), copy.deepcopy(self.pick)
        with torch.no_grad():
            self.far_pick.bias.sub_(math.log(self.far_span / self.span))
        self.choices = 2 * self.pick.out_features

    def enable_skills(self, d, actions):
        if self.skills is None:
            from couch.agent.skills import Skills
            from couch.agent.skill_value import SkillValue
            self.skills = Skills(d, actions)
            self.skill_value = SkillValue(d)
            self.to(self.pick.weight.device)

    def enable_aim(self, d):
        if self.aim is None:
            from couch.agent.aim import Aim
            from couch.agent.avatar import Avatar
            from couch.agent.one import GRID
            self.aim, self.avatar, self.landmarks = Aim(), Avatar(), nn.Linear(d, 10)
            self.register_buffer("overlay", torch.zeros(GRID, dtype=torch.bool))
            self.register_buffer("patch_prior", torch.zeros(10))
            nn.init.zeros_(self.landmarks.weight)
            nn.init.zeros_(self.landmarks.bias)
            self.to(self.pick.weight.device)

    def choose_patch(self, h, pair):
        score = (self.landmarks(h.float()).unsqueeze(-2) * pair.float()).sum(-1)
        if self.affordance is not None:
            score = score + F.logsigmoid(self.affordance(h, pair).detach())
        return .99 * score.softmax(-1) + .005

    def patch_policy(self, h, pair, task=None, comparison=None):
        p = self.choose_patch(h, pair)
        if self.patch_query is not None and comparison is not None:
            key = None if task is None else task[..., :16]
            p = (p.log() + self.patch_query.pair_logits(h, key, comparison[..., :-1])).softmax(-1)
        return p

    def propose_patch(self, h, features):
        return ((self.patch_prior + self.landmarks(h.float())).unsqueeze(-2) * features).sum(-1)

    def aimed(self, logits, features, presence):
        width = len(self.aim.actions)
        source = logits[..., :width]
        destination = self.aim.from_features(features)
        weight = (presence * features[..., 0]).clamp(0, 1).unsqueeze(-1)
        stick = torch.lerp(source.softmax(-1), destination.softmax(-1), weight).clamp_min(1e-12).log()
        return torch.cat((torch.where(weight > 0, stick, source), logits[..., width:]), -1)

    def goal(self, e):
        return self.key(F.layer_norm(e.float(), (e.shape[-1],)))

    def effect(self, h, current, desired):
        return self.pad(F.gelu(self.state(h.float())) * (desired - current))

    def candidates(self, h, current):
        x = self.plan[1](self.plan[0](torch.cat((h.float(), current), -1)))
        delta = self.plan[2](x)
        if self.far is not None:
            delta = torch.cat((delta, self.far(x)), -1)
        return current[..., None, :] + delta.unflatten(-1, (self.choices, self.width))

    def choose(self, h):
        logits = self.pick(h.float())
        if self.far is not None:
            logits = torch.cat((logits, self.far_pick(h.float())), -1)
        return .99 * logits.float().softmax(-1) + .01 / self.choices

    def target(self, h, current, choice):
        possible = self.candidates(h, current)
        return possible.gather(-2, choice[..., None, None].expand(*choice.shape, 1, self.width)).squeeze(-2)

    def practice(self, h, e, future, logits, score_pad, valid, far=None):
        current, reached = self.goal(e), self.goal(future)
        imitation = -score_pad(logits.detach() + self.effect(h.detach(), current, reached))
        candidates = self.candidates(h.detach(), current.detach())
        err = (candidates - reached.detach().unsqueeze(-2)).square().mean(-1)
        local = valid
        if far is None:
            p = self.choose(h.detach())
        else:
            offset = far.long().unsqueeze(-1) * self.pick.out_features
            idx = offset + torch.arange(self.pick.out_features, device=h.device)
            err = err.gather(-1, idx)
            state = h.detach().float()
            logits = torch.where(far[..., None], self.far_pick(state), self.pick(state))
            p = .99 * logits.softmax(-1) + .01 / self.pick.out_features
            local = valid & ~far
        best, which = err.min(-1)
        likelihood = p.gather(-1, which[..., None]).squeeze(-1).log()
        denom = valid.sum().clamp_min(1)
        return (imitation * local).sum() / local.sum().clamp_min(1) + ((best - .1 * likelihood) * valid).sum() / denom


TASK_WIDTH = 20


class GoalState:
    def __init__(self, goals, n, device, explore=False, coach=None):
        self.net = goals
        self.age = np.full(n, goals.span - 1, np.uint8)
        self.hold = np.full(n, goals.span, np.uint8)
        self.intent = torch.zeros(n, dtype=torch.long, device=device)
        self.desired = torch.zeros(n, goals.width, device=device)
        self.logp = torch.zeros(n, device=device)
        self.explore = explore
        self.hypothesis = torch.zeros_like(self.intent)
        self.history = None
        self.contiguous = np.zeros(n, np.int32)
        self.tick_number = 0
        self.visual = None
        self.revision = None
        self.coach, self.comparison = coach, None

    @torch.no_grad()
    def tick(self, h, e, reset, generator, record=False, base=None, new_life=None, previous_pad=None, lit=None, tokens=None, frame_hw=None, task=None):
        self.age = np.where(reset | (self.age + 1 >= self.hold), 0, self.age + 1).astype(np.uint8)
        if self.net.skills is not None:
            self.trace = None
            model = self.net.dynamics if self.net.patch_query is None else None
            if model is not None:
                if self.history is None:
                    self.history = torch.zeros(len(h), 2 * model.span + 1, model.width, device=h.device)
                slot = self.tick_number % self.history.shape[1]
                self.history[:, slot] = model.encode(e)
                self.contiguous = np.where(reset, 1, self.contiguous + 1)
                if lit is not None:
                    self.contiguous[~lit] = 0
                self.tick_number += 1
                if record:
                    self.trace = torch.zeros(len(h), self.net.width + 1, device=h.device, dtype=torch.float16)
            self.logp.zero_()
            idx = np.flatnonzero(self.age == 0)
            if len(idx):
                head = None
                if self.explore:
                    changed = np.flatnonzero(new_life if new_life is not None else reset)
                    if len(changed):
                        self.hypothesis[changed] = torch.randint(self.net.skill_value.hypotheses, (len(changed),), generator=generator, device=h.device)
                    head = self.hypothesis[idx]
                p = self.net.skill_value.choose(h[idx], self.net.skills, head)
                if model is not None:
                    from couch.agent.planning import plan_scores
                    ready = np.flatnonzero(self.contiguous[idx] >= self.history.shape[1])
                    if len(ready):
                        i = idx[ready]
                        times = (slot + torch.arange(-2, 1, device=h.device) * model.span) % self.history.shape[1]
                        past = self.history[i][:, times]
                        bonus = plan_scores(model, self.net.skills, h[i], base[i], previous_pad[i], past,
                                            None if head is None else head[ready], generator)
                        bonus = (bonus / self.net.skill_value.prices[1].clamp_min(.1)).clamp(-12, 12)
                        p[ready] = (p[ready].clamp_min(1e-12).log() + bonus).softmax(-1)
                        if record:
                            self.trace[i, :bonus.shape[-1]] = bonus.half()
                k = torch.multinomial(p, 1, generator=generator)
                self.intent[idx] = self.net.choices + 1 + k[:, 0]
                self.hold[idx] = np.where(k[:, 0].cpu().numpy() >= self.net.skills.choices, self.net.far_span, self.net.span)
                self.logp[idx] = p.gather(1, k)[:, 0].float().log()
            choice = (self.intent - self.net.choices - 1) % self.net.skills.choices
            effect = self.net.skills.effect(h, choice, torch.as_tensor(self.age, device=h.device), base)
            if self.net.aim is None:
                return effect
            if self.visual is None:
                from couch.agent.visual_goal import VisualGoal
                self.visual = VisualGoal(len(h), h.device, self.net.overlay)
            avatar, presence, posterior = self.net.avatar(tokens)
            long = self.hold == self.net.far_span
            ground = None
            if self.net.patch_query is not None:
                def ground(b, features):
                    key = None if task is None else task[b, :16]
                    score = self.net.patch_query(h[b], key, features)
                    hint = self.coach.scores(e[b], task[b], tokens[b]) if self.coach is not None else torch.zeros_like(score)
                    return score, hint
            alternative = None
            if self.net.revision is not None and self.net.revision.version == 2:
                def alternative(b, xy):
                    size = h.new_tensor(frame_hw[::-1], dtype=torch.float32)
                    phi = self.net.aim.features(xy[None] * size, avatar[b, None] * size, frame_hw=frame_hw)
                    return self.net.aim.from_features(phi).softmax(-1) @ self.net.aim.actions
            nominate = None
            if self.net.best_proposal or self.coach is not None and self.coach.query is not None:
                def nominate(b, x, ok, score):
                    top, cell = score.masked_fill(~ok, -torch.inf).max(-1)
                    low = score.masked_fill(~ok, torch.inf).amin(-1)
                    use = self.net.best_proposal & (task[b, 19] > .5) & (task[b, 16] < .5) & (top > low) if task is not None else torch.zeros_like(cell, dtype=torch.bool)
                    choice = torch.where(use, cell, -1)
                    if self.coach is not None and self.coach.query is not None:
                        guided, shift = self.coach.nominate(h[b], task[b], x, ok)
                        return torch.where(guided >= 0, guided, choice), shift
                    return choice, torch.zeros_like(score)
            target = self.visual.tick(tokens, avatar, presence > .5, long & (self.age == 0), long, reset, lit, h,
                                      self.net.choose_patch, generator, proposal=self.net.propose_patch, ground=ground, alternative=alternative, nominate=nominate)
            self.comparison = target["comparison"]
            wh = h.new_tensor(frame_hw[::-1], dtype=torch.float32)
            destination = target["goal"]
            self.logp += target["logp"]
            gate = None
            strength = presence
            if self.net.revision is not None:
                if self.revision is None:
                    from couch.agent.revision import RevisionState
                    self.revision = RevisionState(len(h), h.device)
                gate = self.revision.tick(self.net.revision, h, self.age, long, reset, lit, target, avatar, presence, generator, self.explore)
                strength = presence * ~gate["native"]
                destination = torch.where((gate["detour"] & target["other_valid"])[:, None], target["other"], destination)
            phi = self.net.aim.features(destination[:, None] * wh, self.visual.xy[None] * wh, frame_hw=frame_hw)
            phi = (phi * posterior[..., None]).sum(1) * target["active"][:, None]
            if record:
                if self.trace is None:
                    self.trace = torch.zeros(len(h), self.net.width + 1, device=h.device, dtype=torch.float16)
                self.trace[:, 16:25] = phi
                self.trace[:, 25] = presence
                self.trace[:, 26] = target["picked"]
                self.trace[:, 27] = target["index"]
                self.trace[:, 28:48] = target["pair"].flatten(1)
                self.trace[:, 48:54] = torch.cat((target["goal"], target["other"], avatar), -1)
                self.trace[:, 54] = target["started"]
                self.trace[:, 55] = target["other_valid"]
                self.trace[:, 56] = target["logp"]
                if gate is not None:
                    self.trace[:, 57] = gate["marker"]
                    self.trace[:, 58] = gate["mode"]
                    self.trace[:, 59] = gate["logp"]
                    self.trace[:, 60:65] = gate["evidence"]
            return self.net.aimed(base + effect, phi, strength) - base
        current = self.net.goal(e)
        if record:
            end_distance = (self.desired - current).norm(dim=-1).masked_fill(torch.as_tensor(reset, device=e.device), torch.nan)
        self.logp.zero_()
        idx = np.flatnonzero(self.age == 0)
        if len(idx):
            p = self.net.choose(h[idx])
            k = torch.multinomial(p, 1, generator=generator)
            self.intent[idx] = k[:, 0] + 1
            if self.net.far is not None:
                self.hold[idx] = np.where(k[:, 0].cpu().numpy() >= self.net.pick.out_features, self.net.far_span, self.net.span)
            self.logp[idx] = p.gather(1, k)[:, 0].float().log()
            self.desired[idx] = self.net.target(h[idx], current[idx], k[:, 0]).float()
        if record:
            self.trace = torch.cat((self.desired - current, end_distance[:, None]), -1).half()
        return self.net.effect(h, current, self.desired)
