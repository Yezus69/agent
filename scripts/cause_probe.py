import argparse
import copy
import functools
import json
import math
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import onehot
from scripts.continuous_probe import dataset
from scripts.motor_sense import view


class Probe(nn.Module):
    def __init__(self, features, actions):
        super().__init__()
        self.obs = nn.Sequential(nn.Linear(features, 512), nn.SiLU(), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 128))
        self.action = nn.Sequential(nn.Linear(actions, 128), nn.SiLU(), nn.Linear(128, 128))

    def forward(self, observation, actions):
        return torch.einsum("bd,bkd->bk", self.obs(observation), self.action(actions)) / math.sqrt(128)


def features(rows, candidates, picks, factors, device):
    observations, actions, equivalent = [], [], []
    for begin in range(0, len(rows), 64):
        rr = rows[begin:begin + 64]
        t = torch.as_tensor(np.stack([r["tok3"] for r in rr]), device=device).float() / 64
        y = torch.as_tensor(np.stack([r["target"] for r in rr]), device=device).float() / 64
        maps = torch.stack([t[:, -1], t[:, -1] - t[:, -2], t[:, -2] - t[:, -3], y - t[:, -1]], 1)
        pooled = F.adaptive_avg_pool2d(maps.permute(0, 1, 4, 2, 3).flatten(0, 1), (3, 4)).reshape(len(rr), 4, -1)
        known = torch.as_tensor(np.stack([np.concatenate([r["prev"], r["pads"][:1]]) for r in rr]), device=device)
        observations.append(torch.cat([pooled.flatten(1), onehot(known, factors).flatten(1), torch.tensor([r["horizon"] for r in rr], device=device)[:, None]], 1))
        for j, r in enumerate(rr):
            c = torch.as_tensor(candidates[begin + j], device=device)
            p = onehot(c[:, 1:], factors)
            weights = torch.linspace(-1, 1, p.shape[1], device=device)
            actions.append(torch.cat([p.mean(1), (p * weights[None, :, None]).mean(1)], 1))
            equivalent.append((c[:, None] == c[None]).all((-1, -2)))
    equivalent = torch.stack(equivalent)
    positive = equivalent[torch.arange(len(rows), device=device), torch.as_tensor(picks, device=device)]
    return torch.cat(observations), torch.stack(actions), positive, ~positive, equivalent


def loss(scores, positive):
    return (scores.logsumexp(1) - scores.masked_fill(~positive, -torch.inf).logsumexp(1)).mean()


def motion_features(run, rows, factors, device, cache):
    identity = np.asarray([[r["body"], r["t"], round(r["horizon"] * 10)] for r in rows], np.int64)
    if cache.exists():
        with np.load(cache) as z:
            if not np.array_equal(z["identity"], identity):
                raise ValueError("motion replay identity changed")
            motion = z["motion"].copy()
    else:
        n = json.loads((run / "store/meta.json").read_text())["n"]
        index = view(run / "store", "thumb", np.int64, (2,), n)
        motion = []
        with (run / "store/thumb.dat").open("rb") as stream:
            @functools.lru_cache(maxsize=512)
            def frame(body, tick):
                offset, length = map(int, index[tick, body])
                if offset < 0 or length <= 0:
                    raise ValueError("missing raw observed image")
                stream.seek(offset)
                out = cv2.imdecode(np.frombuffer(stream.read(length), np.uint8), cv2.IMREAD_GRAYSCALE)
                if out is None:
                    raise ValueError("unreadable raw observed image")
                return out

            @functools.lru_cache(maxsize=512)
            def flow(body, start, end):
                a, b = frame(body, start), frame(body, end)
                field = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
                pooled = cv2.resize(field, (7, 5), interpolation=cv2.INTER_AREA)
                return (pooled / np.asarray([a.shape[1], a.shape[0]]) / ((end - start) / 10)).astype(np.float32).flatten()

            for r in rows:
                b, t, h = r["body"], r["t"], round(r["horizon"] * 10)
                old, recent, future = flow(b, t - 2, t - 1), flow(b, t - 1, t), flow(b, t, t + h)
                motion.append(np.concatenate([old, recent, future, future - recent]))
        motion = np.stack(motion)
        if not np.isfinite(motion).all():
            raise ValueError("nonfinite motion sense")
        np.savez(cache, identity=identity, motion=motion)
    known = torch.as_tensor(np.stack([np.concatenate([r["prev"], r["pads"][:1]]) for r in rows]), device=device)
    x = torch.cat([torch.as_tensor(motion, device=device), onehot(known, factors).flatten(1),
                   torch.tensor([r["horizon"] for r in rows], device=device)[:, None]], 1)
    before = x.clone()
    before[:, 140:280] = 0
    return x, before


@torch.no_grad()
def evaluate(net, x, actions, positive, different, picks, ids, rows):
    scores = torch.cat([net(x[at], actions[at]) for at in ids.split(128)])
    target = torch.as_tensor(picks, device=x.device)[ids]
    correct = scores.gather(1, target[:, None])
    ranks = (((correct > scores).float() + .5 * (correct == scores).float()) * different[ids]).sum(1) / different[ids].sum(1).clamp_min(1)
    result = {"rows": len(ids), "rank": float(ranks.mean()), "loss": float(loss(scores, positive[ids])),
              "top1": float(positive[ids].gather(1, scores.argmax(1)[:, None]).float().mean())}
    result["by_horizon"] = {str(h): float(ranks[torch.tensor([rows[int(i)]["horizon"] == h for i in ids.cpu()], device=x.device)].mean()) for h in (0.3, 1.0)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=641200)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sense", choices=("tokens", "motion"), default="tokens")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, candidates, picks, factors, supply = dataset(a.run, 256)
    x, actions, positive, different, equivalent = features(rows, candidates, picks, factors, a.device)
    before = x.clone()
    before[:, 3 * 768:4 * 768] = 0
    if a.sense == "motion":
        x, before = motion_features(a.run, rows, factors, a.device, a.out.parent / "motion_features.npz")
    train = torch.tensor([i for i, r in enumerate(rows) if r["body"] % 4 != 3], device=a.device)
    held = torch.tensor([i for i, r in enumerate(rows) if r["body"] % 4 == 3], device=a.device)
    torch.manual_seed(a.seed)
    base = Probe(x.shape[1], actions.shape[-1]).to(a.device)
    nets = {k: copy.deepcopy(base) for k in ("future", "before", "shuffled")}
    opts = {k: torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01) for k, net in nets.items()}
    curves, traces = {k: [] for k in nets}, {}
    rng, shuffle = np.random.default_rng(a.seed), np.random.default_rng(a.seed + 1)
    for step in range(1025):
        if step in (0, 256, 1024):
            for name, net in nets.items():
                xx = before if name == "before" else x
                point = {"updates": step, "train": evaluate(net, xx, actions, positive, different, picks, train, rows),
                         "held": evaluate(net, xx, actions, positive, different, picks, held, rows)}
                curves[name].append(point)
                print(json.dumps({"arm": name, **point}), flush=True)
            torch.save({"diagnostic_only": True, "models": {k: n.state_dict() for k, n in nets.items()},
                        "optimizers": {k: o.state_dict() for k, o in opts.items()}, "rng": rng.bit_generator.state,
                        "shuffle_rng": shuffle.bit_generator.state, "steps": step, "source": supply}, a.out / f"ckpt_{step}.pt")
        if step == 1024:
            break
        at = train[torch.as_tensor(rng.integers(len(train), size=64), device=a.device)]
        wrong_pick = torch.as_tensor(picks, device=a.device)[at][torch.as_tensor(shuffle.permutation(len(at)), device=a.device)]
        wrong = equivalent[at, wrong_pick]
        for name, net in nets.items():
            scores = net((before if name == "before" else x)[at], actions[at])
            value = loss(scores, wrong if name == "shuffled" else positive[at])
            opts[name].zero_grad(set_to_none=True)
            value.backward()
            gradient = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1))
            opts[name].step()
            if step == 0:
                with torch.no_grad():
                    changed = net((before if name == "before" else x)[at], actions[at])
                traces[name] = {"dataset_indexes": at.cpu().tolist(), "rows": [{k: rows[int(i)][k] for k in ("source", "body", "t", "horizon")} for i in at.cpu()],
                                "real_picks": np.asarray(picks)[at.cpu()].tolist(), "target_picks": wrong_pick.cpu().tolist() if name == "shuffled" else np.asarray(picks)[at.cpu()].tolist(),
                                "loss": float(value.detach()), "gradient": gradient, "choices_before": scores.argmax(1).cpu().tolist(),
                                "choices_after": changed.argmax(1).cpu().tolist()}
    (a.out / "report.json").write_text(json.dumps({"seed": a.seed, "sense": a.sense, "supply": supply, "curves": curves, "traces": traces,
        "limits": ["Inverse observability diagnostic: actual future is an explicit input, unavailable to a forward controller.",
                   "R114 split reused for diagnosis; no fresh validation or gameplay claim.", "New diagnostic probe weights never replace the continuing controller."]}, indent=2))


if __name__ == "__main__":
    main()
