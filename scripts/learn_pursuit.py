"""Learn a new visual goal, precise contact points and a response from the player's own trials."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
from sklearn.mixture import GaussianMixture
import torch

from couch.brain.control import patches
from couch.brain.pursuit import color_code, coordinates
from couch.brain.terrain import classify, image_code
from couch.brain.tri_eye import TriEye
from scripts.ground_control import features, fit
from scripts.learn_terrain import visual


def calibrate(trials, memory):
    """Bound false alarms on control episodes where the proposed interaction was withheld."""
    maxima = []
    for episode in trials:
        score, actor, item, active = episode.numpy().T
        joint = expit(item) * expit(-actor) * score
        history = uniform_filter1d(joint, memory, origin=(memory-1)//2, mode="constant")
        maxima.append(np.stack([score, joint, history], 1)[active > 0].max(0))
    return torch.as_tensor(np.max(maxima, 0), dtype=torch.float32)


def appearance(images, marks):
    rgb = torch.as_tensor(images)
    xy, codes = coordinates(rgb), color_code(rgb)
    total = torch.bincount(codes.flatten(), minlength=4096).float()
    marked = [i for i, row in enumerate(marks) if row]
    if not marked:
        raise ValueError("no repeatable visual referent")
    boxes = torch.tensor([marks[i][0] for i in marked], dtype=torch.float32)
    region = ((xy >= boxes[:, None, None, :2]) & (xy < boxes[:, None, None, 2:4])).all(-1)
    colors = codes[marked]
    inside = torch.bincount(colors[region], minlength=4096).float()
    prior = inside.sum() / total.sum()
    table = ((inside+prior)/(total+1) - prior).clamp_min(0).square()
    score = table[colors] * region
    mass = score.sum((1, 2))
    norm = mass[:, None].clamp_min(1e-8)
    point = (score[..., None] * xy).sum((1, 2)) / norm
    var = (score[..., None] * (xy-point[:, None, None]).square()).sum((1, 2)) / norm
    size = (var + 1/(12*images.shape[1]**2)).sqrt()
    offset = (boxes[:, 4:] - point) / size
    reliable = mass > mass.median()
    if not reliable.any():
        raise ValueError("appearance is indistinguishable from the background")
    return dict(code=table, offset=offset[reliable].median(0).values)


def augment(images, marks, seed=8511):
    rng = np.random.default_rng(seed)
    height, width = images.shape[1:3]
    frames, labels = list(images), list(marks)
    for image, row in zip(images, marks, strict=True):
        if not row:
            continue
        center = np.array([row[0][:2], row[0][2:4]]).mean(0)
        for _ in range(3):
            ratio = np.exp(rng.uniform(0, np.log(2)))
            shift = np.clip(center*ratio - rng.random(2), 0, ratio-1)
            matrix = np.c_[ratio*np.eye(2), -shift*[width, height]]
            boxes = np.asarray(row)*ratio - np.tile(shift, 3)
            keep = [b.tolist() for b in boxes if b.min() >= 0 and b.max() <= 1]
            if keep:
                frames.append(cv2.warpAffine(image, matrix, (width, height)))
                labels.append(keep)
    return np.asarray(frames), labels


@torch.no_grad()
def change(eye, images, outcomes, *, require_support=False):
    codes = []
    for batch in torch.cat([images, images.flip(2)]).split(eye.bs):
        view = eye.encode_static(batch.numpy())
        codes.append(image_code(view, patches(view)))
    x = torch.cat(codes)
    y = outcomes.repeat(2).to(x.device).bool()
    if y.all() or not y.any():
        raise ValueError("need examples of both old and new states")
    model = visual(x, y)
    value = classify(x, model)
    high, low = value[y].min().item(), value[~y].max().item()
    if high <= low:
        raise ValueError("change of objective is ambiguous")
    model["threshold"] = high if require_support else (high+low)/2
    return {k: v.cpu() if torch.is_tensor(v) else v for k, v in model.items()}


def fit_contacts(eye, data, *, exclude_previous=False):
    references, colors = {}, []
    for name in ("self", "item"):
        rgb, marks = data[name]
        frames = rgb.numpy()
        colors.append(appearance(frames, marks))
        net, _ = fit(eye, *augment(frames, marks), calibrate=False)
        with torch.no_grad():
            _, value = net.locate(features(eye, frames))
            hit = torch.tensor([bool(row) for row in marks], device=value.device)
            threshold = value.min()
            if not hit.all():
                negative = value[~hit].max() if exclude_previous else value[~hit].median()
                threshold = (value[hit].median()+negative)*.5
        references[name] = dict(net=net.cpu().state_dict(), threshold=float(threshold))
    return dict(references=references, colors=colors)


def learn(eye, data, memory):
    notice = change(eye, *data["cue"])
    carry = calibrate(data["controls"], memory)
    contacts = fit_contacts(eye, data)
    distance = data["distances"].numpy()
    mixture = GaussianMixture(n_components=2, random_state=331).fit(np.log1p(distance[:, None]))
    return dict(notice=notice, carry=carry, **contacts,
                radius=float(np.expm1(mixture.means_.mean())), **data["action"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=Path)
    parser.add_argument("--practice", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    cv2.setNumThreads(1)
    bundle, data = [torch.load(p, map_location="cpu", weights_only=True) for p in (args.start, args.practice)]
    eye = TriEye(args.device, 32, use_vjepa=False)
    bundle["navigation"]["pursue"] = learn(eye, data, bundle["motion"]["memory"])
    with args.out.open("xb") as f:
        torch.save(bundle, f)
