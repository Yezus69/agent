import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from couch.agent.one import GRID, K, NA, NB, STICK


def basis(net, span):
    from couch.agent.steer_goal import screen_basis
    digest = hashlib.sha256(f"{span}:{screen_basis(net)}".encode())
    for name, tensor in net.named_buffers():
        if name.startswith("steer_grid_"):
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def policy_basis(net):
    digest = hashlib.sha256()
    for name, v in net.state_dict().items():
        if name.startswith("verbs.") and not len(net.verbs.ids):
            continue
        if not name.startswith("retry."):
            digest.update(name.encode())
            digest.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


ARMS = ("hold_original_stick", "hold_alternative_stick", "invert_one_button", "ordinary")


def verify_opportunity(z, span):
    ordinary, issued = z["ordinary_pad"], z["issued_pad"]
    arm, setting = z["arm"], z["assigned_control"]
    steps, completed = z["received_steps"], z["completed"]
    if (ordinary.shape != (len(arm), 2*span, NB+1) or issued.shape != ordinary.shape or
            not np.isin(arm, np.arange(len(ARMS))).all() or np.any((steps < 0) | (steps > 2*span)) or
            np.any(completed & (steps != 2*span)) or np.any(z["net_response"][~completed] != 0) or
            np.any(z["path_response"][~completed] != 0)):
        raise ValueError("invalid continuation trial or endpoint receipt")
    expected = ordinary.copy()
    analog, button, free = arm < 2, arm == 2, arm == 3
    if (np.any((setting[analog] < 0) | (setting[analog] >= STICK)) or
            np.any((setting[button] < 0) | (setting[button] >= NB)) or np.any(setting[free] != -1) or
            np.any((setting[analog] == z["original_pad"][analog, 0]) != (arm[analog] == 0))):
        raise ValueError("continuation trial has an invalid assigned controller setting")
    expected[analog, :span, 0] = setting[analog, None]
    expected[np.flatnonzero(button), :span, 1+setting[button]] ^= 1
    valid = np.arange(2*span)[None, :] < steps[:, None]
    if (not np.array_equal(expected[valid], issued[valid]) or (ordinary[valid, 0] >= STICK).any()
            or (ordinary[valid, 1:] > 1).any()):
        raise ValueError("continuation receipt changed an unassigned input or overrode the ordinary followup")


def load_trials(paths, net, span, *, opportunity=False):
    key = basis(net, span)
    rows, recordings = [], []
    fields = ("h", "original_pad", "detour_pad", "before", "after", "body", "randomized", "delivered", "completed")
    policy = policy_basis(net) if opportunity else None
    if opportunity:
        fields = (*fields, "arm", "path_response", "pre_response")
    receipt = hashlib.sha256()
    groups = {}
    for path in dict.fromkeys(p.resolve() for p in paths):
        meta = json.loads((path / "source.json").read_text())
        if meta.get("version", 1) != (2 if opportunity else 1):
            raise ValueError("legacy retry fit requires three-arm receipts; opportunity fit requires four arms")
        if opportunity and (meta.get("policy") != policy or meta.get("arms") != list(ARMS) or
                            meta.get("probabilities") != [.25]*4 or meta.get("intervention_ticks") != span or
                            meta.get("ordinary_followup_ticks") != span):
            raise ValueError("receipts do not describe this ordinary policy and intervention")
        if meta["basis"] != key:
            raise ValueError("retry receipts use a different visual encoder, response or horizon")
        files = {}
        for file in sorted(path.glob("rows_*.npz")):
            with file.open("rb") as raw:
                digest = hashlib.file_digest(raw, "sha256").digest()
            files[digest] = file
        overlap = [i for i, (_, old) in enumerate(recordings) if old.keys() & files.keys()]
        for i in reversed(overlap):
            seed, old = recordings.pop(i)
            if seed != meta["seed"]:
                raise ValueError("duplicate retry receipts disagree on their random seed")
            files = old | files
        recordings.insert(min(overlap, default=len(recordings)), (meta["seed"], files))
    for stream, (seed, files) in enumerate(sorted(recordings, key=lambda r: (r[0], min(r[1], default=b"")))):
        source = []
        for digest, file in sorted(files.items(), key=lambda item: (item[1].name, item[0])):
            receipt.update(digest)
            with np.load(file, allow_pickle=False) as z:
                if opportunity:
                    verify_opportunity(z, span)
                source.append({k: z[k] for k in (*fields, "start") if k in z.files})
        if source:
            columns = (*fields, "start") if all("start" in r for r in source) else fields
            source = {k: np.concatenate([r[k] for r in source]) for k in columns}
            values, ids = np.unique(source["body"], return_inverse=True)
            source["body"] = np.array([groups.setdefault((seed, int(b)), len(groups)) for b in values])[ids]
            source["stream"] = np.full(len(ids), stream)
            rows.append(source)
    if not rows:
        raise ValueError("no randomized retry receipts")
    columns = (*fields, "stream", "start") if all("start" in r for r in rows) else fields
    data = {k: np.concatenate([r[k] for r in rows]) for k in columns}
    if any(data[k].dtype != np.bool_ for k in ("delivered", "completed", "randomized")):
        raise ValueError("retry receipt flags must be boolean")
    if (data["completed"] & ~data["delivered"]).any() or (data["after"][~data["completed"]] != 0).any():
        raise ValueError("incomplete or undelivered retry cannot carry a measured outcome")
    if opportunity:
        if "start" not in data:
            raise ValueError("continuation receipts require the assignment tick")
        result = {k: data[k] for k in ("h", "original_pad", "pre_response", "arm", "body", "start", "stream", "randomized")}
        result.update(outcome=data["path_response"], delivered=data["delivered"], span=span)
        counts = {name: {k: int(np.count_nonzero(data[k] & (data["arm"] == arm))) for k in ("randomized", "delivered", "completed")}
                  for arm, name in enumerate(ARMS)}
        return result, receipt.hexdigest(), counts
    result = {k: data[k] for k in ("h", "original_pad", "detour_pad", "before", "after", "body")}
    result["randomized"] = data["randomized"] & data["delivered"]
    if "start" in data:
        result.update(start=data["start"], stream=data["stream"], span=span, assigned=data["randomized"])
    change = (data["original_pad"] != data["detour_pad"]).any(1)
    counts = {name: {k: int(data[k][take].sum()) for k in ("delivered", "completed")} | {"assigned": int(take.sum())}
              for name, take in (("repeat", ~change), ("detour", change))}
    return result, receipt.hexdigest(), counts


class RetryHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("armed", torch.tensor(False))
        self.register_buffer("family_gain", torch.zeros(2))
        self.register_buffer("op_projection", torch.zeros(d + 2, 4))
        self.register_buffer("op_value", torch.zeros(4, 5 + STICK))
        self.register_buffer("op_cov", torch.zeros(3, 5 + STICK, 5 + STICK))
        self.register_buffer("op_support", torch.zeros(3, STICK, dtype=torch.bool))
        self.register_buffer("projection", torch.zeros(d + NA + 1, 6))
        self.register_buffer("weights", torch.zeros(7, NA))
        self.register_buffer("covariance", torch.zeros(7, NA, 7, NA))
        self.register_buffer("stick_support", torch.zeros(STICK, STICK, dtype=torch.bool))
        self.register_buffer("button_support", torch.zeros(NB, 2, 2, dtype=torch.bool))
        self.register_buffer("control_support", torch.zeros(STICK, dtype=torch.bool))
        self.register_buffer("noise", torch.zeros(()))

    def install(self, learned):
        if not learned:
            return
        own = self.state_dict()
        opportunity = {k for k in own if k.startswith("op_")}
        forms = ({"family_gain"}, opportunity, own.keys() - opportunity - {"armed", "family_gain"})
        if learned.keys() not in forms or any(own[k].shape != v.shape or not v.isfinite().all() for k, v in learned.items()):
            raise ValueError("invalid learned retry controller")
        self.load_state_dict({**own, "family_gain": torch.zeros_like(self.family_gain),
                              "op_support": torch.zeros_like(self.op_support), **learned, "armed": self.armed.new_tensor(True)})

    def forward(self, h, original):
        from couch.agent.control_retry import retry_bias
        return retry_bias(h, original, dict(self.named_buffers()) if self.armed else None)


def scene_motion(images):
    total = np.zeros((6, 8, 2), np.float32)
    for left, right in zip(images, images[1:]):
        flow = cv2.calcOpticalFlowFarneback(left, right, None, .5, 3, 11, 3, 5, 1.1, 0)
        cells = flow.reshape(6, 12, 8, 12, 2).transpose(0, 2, 1, 3, 4).reshape(6, 8, 144, 2)
        total += np.median(cells, axis=2)
    return np.linalg.norm(total, axis=-1).mean() / (len(images) - 1)


def _midrank(net, start, end, original_pad):
    from couch.agent.steer_goal import token_goal_scores
    scores = token_goal_scores(net, start, end)
    original = torch.as_tensor(original_pad, device=scores.device)
    wanted = scores.gather(-1, original[..., :1].long())
    return ((scores < wanted).float() + .5 * (scores == wanted)).mean(-1)


def _signed_change(rank, start, end):
    rms = (end.float() - start.float()).square().mean(dim=(-3, -2, -1)).sqrt()
    return (2 * rank - 1) * (rms / 32)


def endpoint_response(net, start_tokens, end_tokens, original_pad):
    return _signed_change(_midrank(net, start_tokens, end_tokens, original_pad), start_tokens, end_tokens)


def path_response(net, start, middle, end, original_pad):
    from couch.agent.steer_goal import token_goal_scores
    left = torch.cat((start, middle))
    right = torch.cat((middle, end))
    with torch.autocast(device_type=start.device.type, enabled=False):
        basis = net.steer_grid_actions.float()
        delta = .5 * (token_goal_scores(net, left, right) - token_goal_scores(net, right, left))
        xy = (delta @ torch.linalg.pinv(basis.T))[:, :2]
        direction = torch.nn.functional.normalize(basis[torch.as_tensor(original_pad, device=start.device)[:, 0].long(), :2], dim=1)
        first, second = xy.chunk(2)
        return ((first + second) * direction).sum(1)


class Retry:
    def __init__(self, net, n, span, seed, run, collect, *, continuation=False, verb_slots=None):
        if not net.steer_grid_count.item() or span < 2:
            raise ValueError("retry control needs a calibrated native visual action read and its horizon")
        if continuation and not collect:
            raise ValueError("ordinary-policy retry trials require collection")
        self.continuation = continuation
        self.op = not collect and bool(net.retry.op_support.any())
        self.verb_slots = np.full(n, -1) if collect or verb_slots is None else np.asarray(verb_slots, dtype=int)
        self.has_verb = self.verb_slots >= 0
        self.can_act = self.has_verb | bool(collect or getattr(net.retry, "armed", True))
        self.partial = self.has_verb | bool(continuation or self.op)
        self.trace = (Path(run) / "verb_trials.jsonl").open("x", buffering=1) if self.has_verb.any() else None
        self.n, self.span, self.collect = n, span, collect
        self.rng = np.random.default_rng(seed + 601)
        gain = None if collect else net.retry.family_gain
        self.family = 1 + int(gain.argmax()) if gain is not None and (gain > 0).any() else 0
        self.rest = int(net.steer_grid_actions[:, -1].argmin())
        self.screens = torch.empty(span + 1, n, *GRID, K, dtype=torch.int8, device=net.words.device)
        self.images = np.empty((span + 1, n, 72, 96), np.uint8) if collect else None
        self.repeats = np.zeros(n, int)
        self.last = np.full((n, NB + 1), -1)
        self.life = np.full(n, -1)
        self.previously_eligible = np.zeros(n, bool)
        self.last_tick = None
        self.next = np.zeros(n, int)
        self.trials, self.rows = {}, []
        self.path = Path(run) / ("retry_continuation" if continuation else "retry")
        if collect:
            self.path.mkdir(exist_ok=False)
            source = {"basis": basis(net, span), "horizon": span, "seed": seed}
            if continuation:
                source.update(version=2, policy=policy_basis(net), arms=list(ARMS),
                              probabilities=[.25]*4, eligibility="stable_executed_nonrest_stick",
                              intervention_ticks=span, ordinary_followup_ticks=span)
            (self.path / "source.json").write_text(json.dumps(source) + "\n")

    def ranks(self, net, t, bodies, original):
        span = self.span
        idx = np.asarray(bodies)
        start, end = (t - span) % (span + 1), t % (span + 1)
        return _midrank(net, self.screens[start, idx], self.screens[end, idx], original).cpu().numpy()

    def effects(self, t, bodies, ranks):
        span = self.span
        clock = (t - span + np.linspace(0, span, min(10, span + 1)).round().astype(int)) % (span + 1)
        distance = np.array([scene_motion(self.images[clock, i]) for i in bodies])
        return ranks * np.log1p(distance)

    def finish(self, i, after, delivered, completed):
        q = self.trials.pop(i)
        if self.collect:
            self.rows.append({**q, "body": i, "after": after, "delivered": delivered, "completed": completed})
            if len(self.rows) >= 64:
                self.flush()

    def flush(self):
        if self.rows:
            first = self.rows[0]
            name = self.path / f"rows_{first['start']:09}_{first['body']:04}.npz"
            tmp = name.with_name("." + name.name)
            np.savez(tmp, **{k: np.stack([r[k] for r in self.rows]) for k in first})
            tmp.replace(name)
            self.rows.clear()

    def close(self):
        for i in list(self.trials):
            if self.has_verb[i]:
                self.end_verb(i, self.last_tick, "stopped")
            else:
                self.finish(i, 0., False, False)
        self.flush()
        if self.trace is not None:
            self.trace.close()

    def end_verb(self, i, tick, reason):
        q = self.trials.pop(i)
        self.trace.write(json.dumps(dict(event="end", body=int(i), life=q["life"], start=q["start"],
                                         tick=tick, reason=reason)) + "\n")

    @torch.no_grad()
    def step(self, t, net, tokens, frames, h, incoming, received, lit, lids, hp, held, fresh, kind, available, endpoint=None,
             verb_context=None):
        k, n = self.span, self.n
        if self.last_tick is not None and t != self.last_tick + 1:
            received = np.zeros(n, bool)
            endpoint = None
        self.last_tick = t
        eligible_screen = lit & available
        same = received & eligible_screen & self.previously_eligible & (lids == self.life)
        self.previously_eligible[:] = eligible_screen
        repeated = np.where(self.partial, incoming[:, 0] == self.last[:, 0], (incoming == self.last).all(1))
        self.repeats = np.where(same, np.where(repeated, self.repeats + 1, 1), 0)
        self.last[:] = incoming
        self.life[:] = lids
        self.screens[t % (k + 1)].copy_(tokens)
        if self.collect:
            for i, frame in enumerate(frames):
                small = cv2.resize(frame, (96, 72), interpolation=cv2.INTER_AREA)
                self.images[t % (k + 1), i] = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        done = []
        for i, q in list(self.trials.items()):
            age = t - q["start"]
            if q.get("partial"):
                receipt = (received[i] or (endpoint is not None and endpoint[i])) and np.array_equal(q["issued"], incoming[i])
                reason = ("receipt" if not receipt else "life" if lids[i] != q["life"] else "dark" if not lit[i]
                          else "complete" if age >= k else "unavailable" if not available[i] else "")
                if reason:
                    if self.has_verb[i]:
                        self.end_verb(i, t, reason)
                    else:
                        self.trials.pop(i)
                continue
            expected = q["issued_pad"][age-1] if self.continuation and 1 <= age <= 2*k else (
                q["detour_pad"] if age <= k else q["original_pad"])
            boundary = not self.collect and age in (1, k + 1) and endpoint is not None and endpoint[i]
            if not (received[i] or boundary) or not np.array_equal(expected, incoming[i]):
                self.finish(i, 0., False, False)
                continue
            if self.continuation:
                q["received_steps"] += 1
            if not lit[i] or lids[i] != q["life"]:
                self.finish(i, 0., True, False)
            elif not available[i]:
                self.finish(i, 0., False, False)
            elif age == 2*k:
                done.append(i)
        if done:
            effects = np.zeros(len(done))
            if self.collect:
                original = np.stack([self.trials[i]["original_pad"] for i in done])
                ranks = self.ranks(net, t, done, original)
                effects = self.effects(t, done, ranks)
                if self.continuation:
                    before = torch.as_tensor(np.stack([self.trials[i]["start_tokens"] for i in done]), device=tokens.device)
                    end = tokens[done]
                    response = endpoint_response(net, before, end, original).cpu().numpy()
                    middle = self.screens[(t-k) % (k+1), done]
                    path = path_response(net, before, middle, end, original).cpu().numpy()
                    for i, mid, grid, outcome, travel in zip(done, middle.cpu().numpy(), end.cpu().numpy(), response, path):
                        self.trials[i].update(mid_tokens=mid.copy(), end_tokens=grid.copy(), net_response=float(outcome),
                                              path_response=float(travel))
            for i, effect in zip(done, effects):
                self.finish(i, float(effect), True, True)
        eligible = np.flatnonzero(self.can_act & available & (self.repeats >= k) & (incoming[:, 0] != self.rest) & (self.next <= t)
                                  & ((t + np.arange(n)) % k == 0)) if t >= k else []
        if len(eligible):
            ranks = self.ranks(net, t, eligible, incoming[eligible])
            take = ranks <= .5
            eligible = eligible[take]
            before = self.effects(t, eligible, ranks[take]) if self.collect else np.zeros(len(eligible))
            vi = eligible[self.has_verb[eligible]]
            if len(vi):
                state = h if verb_context is None else verb_context
                scores = net.verbs.scores(state[vi], torch.as_tensor(hp[vi], device=h.device),
                                          torch.as_tensor(self.verb_slots[vi], device=h.device)).cpu().numpy()
                for i, score in zip(vi, scores):
                    slot = int(self.verb_slots[i])
                    self.trace.write(json.dumps(dict(event="eligible", tick=t, body=int(i), life=int(lids[i]), slot=slot,
                                                     previous_pad=incoming[i].tolist(), ordinary_pad=hp[i].tolist())) + "\n")
                    pair = self.rng.integers(NB, size=2)
                    bit = int(pair[score[pair].argmax()])
                    self.trials[i] = dict(start=t, life=int(lids[i]), partial=True, arm=2, assigned_control=bit)
                    self.next[i] = t + 4*k
                    self.trace.write(json.dumps(dict(event="start", tick=t, body=int(i), life=int(lids[i]), slot=slot,
                                                     pair=pair.tolist(), bit=bit)) + "\n")
            if self.continuation or self.op:
                pre = self.screens[(t-k) % (k+1), eligible]
                current = tokens[eligible]
                signed = _signed_change(torch.as_tensor(ranks[take], device=tokens.device), pre, current)
                if self.op:
                    from couch.agent.control_retry import opportunity_arm
                    proposals = opportunity_arm(h[eligible], torch.as_tensor(incoming[eligible], device=h.device), signed,
                                                dict(net.retry.named_buffers())).cpu().numpy()
                else:
                    signed, pre, current = signed.cpu().numpy(), pre.cpu().numpy(), current.cpu().numpy()
            for row, (i, initial) in enumerate(zip(eligible, before)):
                if self.has_verb[i]:
                    continue
                original = incoming[i].copy()
                detour = original.copy()
                if self.continuation or self.op:
                    arm = int(proposals[row]) if self.op else int(self.rng.integers(4))
                    self.next[i] = t + 4*k
                    if self.op and arm == 3:
                        continue
                    control = int(original[0]) if arm == 0 else -1
                    if arm == 1:
                        other = self.rng.integers(STICK - 1)
                        control = int(other + (other >= original[0]))
                    elif arm == 2:
                        control = int(self.rng.integers(NB))
                    if self.op:
                        self.trials[i] = dict(start=t, life=int(lids[i]), partial=True, arm=arm, assigned_control=control)
                        continue
                elif self.collect or self.family:
                    arm = self.rng.integers(3) if self.collect else self.family
                    if arm == 1:
                        other = self.rng.integers(STICK - 1)
                        detour[0] = other + int(other >= original[0])
                    elif arm == 2:
                        detour[1 + self.rng.integers(NB)] ^= 1
                else:
                    from couch.agent.control_retry import best_retry
                    p = torch.as_tensor(original[None], device=h.device)
                    detour = best_retry(net.retry(h[i:i+1].float(), p), p)[0].cpu().numpy().astype(original.dtype)
                    if np.array_equal(detour, original):
                        continue
                self.trials[i] = dict(start=t, life=int(lids[i]), original_pad=original, detour_pad=detour,
                                      before=float(initial), h=h[i].detach().half().cpu().numpy() if self.collect else None,
                                      randomized=self.collect)
                if self.continuation:
                    self.trials[i].update(arm=arm, assigned_control=control, pre_response=float(signed[row]), net_response=0., path_response=0.,
                                          raw_h=(h if verb_context is None else verb_context)[i].detach().half().cpu().numpy(),
                                          pre_tokens=pre[row].copy(), start_tokens=current[row].copy(),
                                          mid_tokens=np.zeros_like(current[row]), end_tokens=np.zeros_like(current[row]),
                                          ordinary_pad=np.full((2*k, NB+1), 255, np.uint8),
                                          issued_pad=np.full((2*k, NB+1), 255, np.uint8), received_steps=0)
                self.next[i] = t + 4*k
        active = np.zeros(n, bool)
        for i, q in self.trials.items():
            age = t - q["start"]
            if self.continuation or q.get("partial"):
                if self.collect:
                    q["ordinary_pad"][age] = hp[i]
                if age < k and q["arm"] != 3:
                    active[i] = True
                    if q["arm"] == 2:
                        hp[i, 1+q["assigned_control"]] ^= 1
                    else:
                        hp[i, 0] = q["assigned_control"]
                if self.collect:
                    q["issued_pad"][age] = hp[i]
                    if not age:
                        q["detour_pad"] = hp[i].copy()
                else:
                    q["issued"] = hp[i].copy()
            else:
                active[i] = True
                hp[i] = q["detour_pad"] if age < k else q["original_pad"]
        held[active] = (hp[active] == incoming[active]).all(1)
        fresh[active], kind[active] = False, 6
        return active
