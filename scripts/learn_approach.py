"""Compile spatial observations and retrospective progress on real interventions into an action value."""

import hashlib
import json
import re

import torch

from couch.brain.approach import Approach, object_query
from scripts.teacher_request import check_citations, packets


def read_traces(folder, provider):
    paths, index, _ = packets(folder)
    pages = json.loads((folder / "manifest.json").read_text())["pages"]
    for i, page in enumerate(pages):
        if page["clip"] != chr(65 + i // 2) or len(page["frames"]) != 12 or page["first"] != 12 * (i % 2):
            raise ValueError("outcome review requires 24 consecutive observations per attempt")
    if len(paths) % 2:
        raise ValueError("incomplete outcome window")
    root = folder / provider
    request = json.loads((root / "request.json").read_text())
    receipt = json.loads((root / "receipt.json").read_text())

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if provider == "helium":
        answer = root / "response.txt"
        valid = (
            receipt["model"] == "gemini-helium-xhigh"
            and receipt["credit_fallback"] is False
            and receipt["images_read"] == len(paths)
            and receipt["request"] == request
        )
    elif provider == "sonnet":
        answer = root / "answer.txt"
        valid = (
            receipt["model"] == "claude-sonnet-5-5"
            and receipt["isUsingOverage"] is False
            and receipt["tools"] == {}
            and receipt["billing_model_matches"] is True
            and all(receipt[k] == v for k, v in request.items())
        )
    else:
        raise ValueError("unknown training provider")
    if not (
        valid
        and receipt["verified"] is True
        and receipt["model"] == request["model"]
        and receipt["output_tokens"] > 0
        and request["training_only"] is True
        and receipt["answer_sha256"] == sha(answer)
        and request["image_sha256"] == [sha(p) for p in paths]
        and request["prompt_sha256"] == sha(folder / (provider + ".txt"))
    ):
        raise ValueError("mismatched training batch")
    text = answer.read_text()
    check_citations(text, index)
    return parse(text, len(paths) // 2)


def parse(text, count):
    rows = {}
    for line in text.splitlines():
        if not line.strip().startswith("TRACE "):
            continue
        _, key, x, y, *values = line.strip().split()
        if key in rows or len(values) != 6 or not all(re.fullmatch(r"[+-]?[0-3]|\?", v) for v in values):
            raise ValueError("invalid outcome sequence")
        if (x, y) == ("-1", "-1"):
            pt = [float("nan")] * 2
        elif 0 <= int(x) < 320 and 0 <= int(y) < 240:
            pt = [(int(x) + 0.5) / 160 - 1, (int(y) + 0.5) / 120 - 1]
        else:
            raise ValueError("object outside frame")
        rows[key] = (pt, [float(v) if v != "?" else float("nan") for v in values])
    if list(rows) != list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:count]):
        raise ValueError("incomplete or unordered feedback")
    points, values = zip(*rows.values(), strict=True)
    return torch.tensor(points), torch.tensor(values)


def train(patches, depth, actions, vectors, points, outcomes, *, shuffle=None):
    if actions.shape != outcomes.shape or patches.shape[:2] != actions.shape or depth.shape[:2] != actions.shape:
        raise ValueError("the graded intervals must match the issued actions and observations")
    if (actions < 0).any() or (actions >= len(vectors)).any():
        raise ValueError("unknown intervention")
    query = object_query(patches[:, 0], points)
    model = Approach(query, vectors)
    if shuffle is not None:
        outcomes = outcomes.clone()
        known = outcomes.isfinite()
        values = outcomes[known]
        outcomes[known] = values[torch.randperm(len(values), generator=torch.Generator().manual_seed(shuffle))]
    model.learn(patches.flatten(0, 1), depth.flatten(0, 1), actions.flatten(), outcomes.flatten())
    return model.eval()
