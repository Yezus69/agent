import hashlib
import io
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoImageProcessor, SiglipVisionModel


class Observer:
    def __init__(self, path, device):
        path = Path(path)
        self.meta = json.loads((path / "observer.json").read_text())
        self.captions = self.meta["captions"]
        assert len(self.meta["frame_roles"]) == len(self.captions["frame"])
        assert (
            hashlib.sha256(json.dumps(self.captions, sort_keys=True).encode()).hexdigest()
            == self.meta["caption_sha256"]
        )
        for name, record in self.meta["files"].items():
            digest = hashlib.sha256()
            with (path / name).open("rb") as stream:
                while block := stream.read(8 * 1024**2):
                    digest.update(block)
            assert digest.hexdigest() == record["sha256"]
        self.device = torch.device(device)
        self.model = (
            SiglipVisionModel.from_pretrained(
                path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.refs = load_file(path / "references.safetensors", device=str(self.device))
        assert sum(p.numel() * p.element_size() for p in self.model.parameters()) == self.meta["vision_parameter_bytes"]

    def observe(self, jpeg, t, targets=()):
        started = time.perf_counter()
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        crops, boxes = [image], [None]
        width, height = image.size
        for target in list(targets)[:3]:
            if not isinstance(target, dict):
                continue
            box = target.get("box_2d")
            if (
                not isinstance(box, list)
                or len(box) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
            ):
                continue
            y0, x0, y1, x1 = box
            pixel = (
                max(0, math.floor(x0 * width / 1000)),
                max(0, math.floor(y0 * height / 1000)),
                min(width, math.ceil(x1 * width / 1000)),
                min(height, math.ceil(y1 * height / 1000)),
            )
            if pixel[0] >= pixel[2] or pixel[1] >= pixel[3]:
                continue
            crops.append(image.crop(pixel))
            boxes.append(dict(box_2d=box, pixel_box=pixel, label=target.get("label")))
        inputs = self.processor(images=crops, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            values = self.model(**inputs).pooler_output.float()
            values = values / values.norm(p=2, dim=-1, keepdim=True)
            frame = (values[:1] @ self.refs["frame"].T * self.refs["logit_scale"].exp() + self.refs["logit_bias"])[
                0
            ].tolist()
            crop = (
                values[1:] @ self.refs["crop"].T * self.refs["logit_scale"].exp() + self.refs["logit_bias"]
            ).tolist()
        return dict(
            source_t=int(t),
            source_sha256=hashlib.sha256(jpeg).hexdigest(),
            model=self.meta["model"],
            revision=self.meta["revision"],
            caption_sha256=self.meta["caption_sha256"],
            seconds=time.perf_counter() - started,
            frame=dict(captions=self.captions["frame"], roles=self.meta["frame_roles"], logits=frame),
            crops=[
                dict(**box, captions=self.captions["crop"], logits=logits)
                for box, logits in zip(boxes[1:], crop, strict=True)
            ],
        )


def advisory(record, jpeg):
    if not record or record.get("source_sha256") != hashlib.sha256(jpeg).hexdigest():
        return None
    frame = record["frame"]
    indices = sorted(range(len(frame["logits"])), key=frame["logits"].__getitem__, reverse=True)[:3]
    return dict(
        source_t=record["source_t"],
        source_sha256=record["source_sha256"],
        model=record["model"],
        revision=record["revision"],
        caption_sha256=record["caption_sha256"],
        meaning=(
            "Frozen contrastive image/text hypotheses, uncalibrated and possibly wrong. Compare with "
            "the image; these are not verified facts, success evidence or controller instructions."
        ),
        frame=[dict(caption=frame["captions"][i], logit=frame["logits"][i]) for i in indices],
        target_crops=[
            dict(
                box_2d=c["box_2d"],
                hud_logit=c["logits"][0],
                world_enemy_logit=c["logits"][1],
                unclear_logit=c["logits"][-1],
            )
            for c in record["crops"]
        ],
    )


def eligible(record, margin=1.0):
    frame = (record or {}).get("frame", {})
    values = frame.get("logits", [])
    if (
        len(values) < 2
        or len(values) != len(frame.get("captions", []))
        or len(values) != len(frame.get("roles", []))
        or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
    ):
        return False
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    return frame["roles"][order[0]] == "physical" and values[order[0]] - values[order[1]] >= margin


def mechanics_schema(spec):
    from couch.adapter.base import STICK

    choices = []
    for name, kind, _ in spec.factors:
        names = [name] if kind == "grid" else spec.names[name]
        values = (
            list(STICK)
            if kind == "grid"
            else ["release", "half", "hold"]
            if kind == "tri"
            else ["release", "tap", "hold"]
        )
        for control in names:
            choices.append(
                dict(
                    type="object",
                    required=["control", "value"],
                    properties=dict(control=dict(enum=[control]), value=dict(enum=values)),
                    additionalProperties=False,
                )
            )
    stages = []
    for choice in choices:
        extras = [other for other in choices if other is not choice]
        stages.append(
            dict(
                type="object",
                required=["control", "value", "ms", "with"],
                properties=dict(
                    **choice["properties"],
                    ms=dict(type="integer", minimum=100, maximum=2000),
                    **{
                        "with": dict(
                            type="array", maxItems=1 if extras else 0, items=dict(anyOf=extras) if extras else {}
                        )
                    },
                ),
                additionalProperties=False,
            )
        )
    return dict(
        type="object",
        required=["hypothesis", "goal", "criterion", "macro"],
        properties=dict(
            hypothesis=dict(type="string", minLength=8, maxLength=260),
            goal=dict(type="string", minLength=8, maxLength=120),
            criterion=dict(type="string", minLength=8, maxLength=160),
            macro=dict(type="array", minItems=1, maxItems=1, items=dict(anyOf=stages)),
        ),
        additionalProperties=False,
    )


def query(client, record, ctx, spec):
    from dataclasses import asdict, replace

    from couch.teacher.client import Reply
    from couch.teacher.guards import decode_macro
    from couch.teacher.schema import valid

    support = advisory(record, ctx["current"])
    schema = mechanics_schema(spec)
    audit = dict(observation=record, messages=[], schema=schema)
    if support is None:
        reply = Reply("", None, False, "observer_source", 0, 0, 0.0, False)
        audit["reply"] = asdict(reply)
        return reply, audit
    context = dict(
        brief=ctx["brief"],
        observation_hypotheses=[dict(description=r["caption"], score=r["logit"]) for r in support["frame"]],
        observed_control_results=[
            dict(actions=r.get("actions", ""), result=r.get("result", "unknown"))
            for r in ctx.get("motor_history", [])[-6:]
        ],
    )
    messages = [
        dict(
            role="system",
            content=(
                "You are playing a video game. Use pretrained game mechanics as hypotheses to test, and "
                "observed feedback to avoid repeating ineffective actions. You receive an independent "
                "frozen visual model's uncalibrated image-text rankings. Infer an immediate local "
                "obstacle, then choose one short controller experiment suited to the strongest current "
                "hypothesis. Its goal and visible criterion must test a change from the current state, "
                "judged from screenshots rather than score changes. Do not invent unseen objects, routes "
                "or achievements. Return JSON with one macro stage; its with array lists any simultaneous "
                "controls."
            ),
        ),
        dict(role="user", content=json.dumps(context)),
    ]
    reply = client.chat(messages, "LIVE", schema, thinking=True)
    audit.update(messages=messages, reply=asdict(reply))
    if not reply.ok:
        return reply, audit
    try:
        if not valid("LIVE", reply.obj, schema):
            raise ValueError("invalid compact controller schema")
        decode_macro(reply.obj["macro"], spec, ctx.get("tick_hz", 10), isolated=True)
    except (KeyError, TypeError, ValueError) as error:
        audit["error"] = str(error)
        return replace(reply, ok=False, finish="mechanics_decode"), audit
    value = reply.obj
    converted = dict(
        situation="Hypothesis to test: " + value["hypothesis"],
        progress="none",
        damage="none",
        contract=dict(
            action="new",
            text=value["goal"],
            type="navigate",
            success=dict(type="teacher_verify", completion_evidence=value["criterion"]),
            timeout_s=30,
        ),
        targets=[],
        macro=value["macro"],
        hud_changed=False,
        narrative_delta={},
    )
    if not valid("LIVE", converted):
        audit["error"] = "converted LIVE schema rejected"
        return replace(reply, ok=False, finish="mechanics_decode"), audit
    return replace(reply, obj=converted), audit
