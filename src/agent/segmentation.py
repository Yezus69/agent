"""Frame-only object continuity with SAM2's learned video memory."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SegmentObservation:
    mask: np.ndarray
    box: tuple[float, float, float, float] | None
    contact: tuple[float, float] | None
    center: tuple[float, float] | None
    confidence: float
    presence: float
    stability: float


class OnlineSegmentTracker:
    """One externally discovered object; all public coordinates are normalized.

    A prompt identifies an object, not its role. The caller must discover which
    object responds to its controls. ``reset`` forgets perception only; it never
    changes the environment. The pretrained model contains no controller policy.
    """

    def __init__(self, device="cuda:1", image_size=1024, model_path=None):
        from transformers import Sam2VideoConfig, Sam2VideoModel, Sam2VideoProcessor

        if image_size <= 0 or image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32")
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if model_path is None:
            from huggingface_hub.constants import HF_HUB_CACHE

            snapshots = Path(HF_HUB_CACHE) / "models--facebook--sam2.1-hiera-tiny" / "snapshots"
            cached = sorted(p for p in snapshots.glob("*") if (p / "model.safetensors").exists())
            model_path = cached[-1] if cached else "facebook/sam2.1-hiera-tiny"
        local = Path(model_path).is_dir()
        config = Sam2VideoConfig.from_pretrained(model_path, local_files_only=local)
        config.image_size = image_size
        config.prompt_encoder_config.image_size = image_size
        config.vision_config.backbone_feature_sizes = [[image_size // d] * 2 for d in (4, 8, 16)]
        config.memory_attention_rope_feat_sizes = [image_size // 16] * 2
        self.model = Sam2VideoModel.from_pretrained(
            model_path, config=config, dtype=self.dtype, local_files_only=local,
        ).to(self.device).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(model_path, local_files_only=local)
        self.processor.target_size = image_size
        self.processor.image_processor.size = {"height": image_size, "width": image_size}
        self.image_size = image_size
        normalization = self.processor.image_processor
        self._mean = torch.tensor(normalization.image_mean, device=self.device).reshape(1, 3, 1, 1)
        self._std = torch.tensor(normalization.image_std, device=self.device).reshape(1, 3, 1, 1)
        self._mean /= normalization.rescale_factor
        self._std /= normalization.rescale_factor
        # SAM2 reads six spatial memories and fifteen recent object pointers.
        self.history = max(config.num_maskmem - 1, config.max_object_pointers_in_encoder - 1)
        self.reset()

    def reset(self):
        self.session = None
        self.frame_index = -1
        self.observation = None

    def fork(self):
        """Independent online memory sharing the same frozen model and processor."""
        tracker = object.__new__(type(self))
        for name in ("device", "dtype", "model", "processor", "history", "image_size", "_mean", "_std"):
            setattr(tracker, name, getattr(self, name))
        tracker.reset()
        return tracker

    @torch.inference_mode()
    def candidates(self, frame, point):
        """Return SAM's three part/whole masks and predicted IoUs for one point.

        Scores estimate segmentation quality only. The intervention learner must
        choose the controlled extent; the most confident mask may be a small part.
        """
        frame = self._frame(frame)
        h, w = frame.shape[:2]
        point = np.asarray(point, np.float32)
        if point.shape != (2,) or not np.isfinite(point).all() or np.any((point < 0) | (point > 1)):
            raise ValueError("point must contain two finite normalized coordinates")
        with self._device_context(), torch.autocast(
            self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda",
        ):
            inputs = self.processor(
                original_sizes=[(h, w)], input_points=[[[list(point * [w, h])]]], input_labels=[[[1]]],
                return_tensors="pt",
            ).to(self.device)
            embeddings = self.model.get_image_embeddings(self._pixels(frame))
            sparse, dense = self.model.prompt_encoder(
                input_points=inputs["input_points"], input_labels=inputs["input_labels"],
                input_boxes=None, input_masks=None,
            )
            logits, scores, _, presence = self.model.mask_decoder(
                image_embeddings=embeddings[-1],
                image_positional_embeddings=self.model.get_image_wide_positional_embeddings(),
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                multimask_output=True, high_resolution_features=embeddings[:-1],
            )
            logits = F.interpolate(logits[0].float(), size=(h, w), mode="bilinear", align_corners=False)[0]
            masks = ((logits > 0) & (presence.reshape(-1)[0] > 0)).cpu().numpy()
            scores = scores.float().reshape(-1).cpu().numpy()
        return masks, scores

    @torch.inference_mode()
    def initialize(self, frame, point=None, *, points=None, labels=None, box=None, mask=None):
        """Seed from frame evidence: point(s), a box, or a full-resolution mask."""
        frame = self._frame(frame)
        h, w = frame.shape[:2]
        if point is not None:
            if points is not None:
                raise ValueError("provide point or points, not both")
            points = [point]
        if mask is not None and (points is not None or box is not None):
            raise ValueError("mask cannot be combined with points or box")
        if mask is None and points is None and box is None:
            raise ValueError("a visual seed is required")
        kwargs = {}
        if mask is not None:
            mask = np.asarray(mask, bool)
            if mask.shape != (h, w) or not mask.any():
                raise ValueError("seed mask must be nonempty and match the frame")
            kwargs["input_masks"] = mask
        if points is not None:
            points = np.asarray(points, np.float32).reshape(-1, 2)
            if not len(points) or not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
                raise ValueError("points must be finite normalized coordinates")
            labels = np.ones(len(points), np.int64) if labels is None else np.asarray(labels, np.int64)
            if labels.shape != (len(points),) or np.any((labels != 0) & (labels != 1)):
                raise ValueError("each point needs a foreground (1) or background (0) label")
            kwargs["input_points"] = [[(points * [w, h]).tolist()]]
            kwargs["input_labels"] = [[labels.tolist()]]
        if box is not None:
            box = np.asarray(box, np.float32)
            if (box.shape != (4,) or not np.isfinite(box).all() or
                    np.any((box < 0) | (box > 1)) or np.any(box[2:] <= box[:2])):
                raise ValueError("box must be normalized xyxy with positive extent")
            kwargs["input_boxes"] = [[(box * [w, h, w, h]).tolist()]]
        self.reset()
        self.session = self.processor.init_video_session(
            inference_device=self.device, inference_state_device=self.device,
            video_storage_device=self.device, dtype=self.dtype,
        )
        self.session.video_height, self.session.video_width = h, w
        self.processor.add_inputs_to_inference_session(
            self.session, frame_idx=0, obj_ids=1, original_size=(h, w), **kwargs,
        )
        return self.track(frame)

    @staticmethod
    def _frame(frame):
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("frame must be an H x W x 3 uint8 RGB array")
        return np.ascontiguousarray(frame)

    def _pixels(self, frame):
        # Identical to SAM2's uint8 bilinear resize and fused normalization,
        # without per-frame batch grouping or an intermediate uint8 conversion.
        pixels = torch.from_numpy(frame).to(self.device).permute(2, 0, 1)[None].float()
        pixels = F.interpolate(
            pixels, size=(self.image_size, self.image_size), mode="bilinear",
            align_corners=False, antialias=True,
        ).round_()
        return pixels.sub_(self._mean).div_(self._std).to(self.dtype)

    def _device_context(self):
        # Keeping the model's GPU current avoids a device-context switch in
        # every SAM2 operator on multi-GPU Windows.
        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    @torch.inference_mode()
    def track(self, frame):
        if self.session is None:
            raise RuntimeError("initialize the tracker with a visual seed first")
        frame = self._frame(frame)
        shape = (self.session.video_height, self.session.video_width)
        if frame.shape[:2] != shape:
            raise ValueError("frame dimensions changed; initialize a new visual track")
        self.frame_index += 1
        with self._device_context(), torch.autocast(
            self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda",
        ):
            result = self.model(
                inference_session=self.session, frame=self._pixels(frame), frame_idx=self.frame_index,
            )
            logits = F.interpolate(result.pred_masks.float(), size=shape, mode="bilinear", align_corners=False)[0, 0]
            presence = result.object_score_logits.float().sigmoid().reshape(-1)[0]
            # The low/high threshold agreement measures sensitivity of the mask,
            # not semantic identity or whether this is the controlled object.
            stability = (logits > 1).sum() / (logits > -1).sum().clamp_min(1)
            stats = torch.stack((presence, stability))
            mask = (logits > 0).cpu().numpy()
            presence, stability = stats.cpu().tolist()
        self._prune()
        ys, xs = np.nonzero(mask)
        box = contact = center = None
        confidence = presence * stability if len(xs) else 0.0
        if len(xs):
            h, w = shape
            box = (float(xs.min() / w), float(ys.min() / h),
                   float((xs.max() + 1) / w), float((ys.max() + 1) / h))
            center = (float(np.median(xs) / w), float(np.median(ys) / h))
            # Lower silhouette support is resistant to single-pixel outliers;
            # it is a visual contact estimate, not privileged ground position.
            bottom = np.quantile(ys, 0.98)
            support = ys >= bottom
            contact = (float(np.median(xs[support]) / w), float(np.median(ys[support]) / h))
        self.observation = SegmentObservation(mask, box, contact, center, confidence, presence, stability)
        return self.observation

    def _prune(self):
        # Streaming forward uses explicit monotonic indices. Session.num_frames
        # would otherwise reuse indices after old pixel buffers were removed.
        for index in list(self.session.processed_frames):
            if index != self.frame_index:
                del self.session.processed_frames[index]
        oldest = self.frame_index - self.history + 1
        for outputs in self.session.output_dict_per_obj.values():
            for index in list(outputs["non_cond_frame_outputs"]):
                if index < oldest:
                    del outputs["non_cond_frame_outputs"][index]
            for kind in ("cond_frame_outputs", "non_cond_frame_outputs"):
                for output in outputs[kind].values():
                    output.pop("high_res_masks", None)
        for tracked in self.session.frames_tracked_per_obj.values():
            for index in list(tracked):
                if index < oldest:
                    del tracked[index]
        for inputs in (self.session.point_inputs_per_obj, self.session.mask_inputs_per_obj):
            for values in inputs.values():
                values.clear()
