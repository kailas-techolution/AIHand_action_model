"""Perception: answering "where exactly?".

Reasoning proposes object phrases; this service turns them into pixel-accurate boxes,
masks and contact anchors. Every coordinate a plan carries is anchored on something
measured here, so nothing downstream depends on a coordinate the model invented.

Two models, both through HF transformers so no CUDA extension has to be compiled:
open-vocabulary detection (Grounding DINO) and promptable segmentation (SAM2).

One phrase per detector query, deliberately: a single concatenated prompt makes the
detector return token spans stitched across phrase boundaries ("box box flap") and lets
a strong phrase crowd out a weak one, losing instances that matter.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)

from ..core.errors import ModelUnavailableError
from ..core.geometry import describe_mask, mask_bbox, region_iou
from ..core.settings import Settings, get_settings
from .filters import deduplicate, disambiguate, drop_slivers, drop_specks
from .parts import grid_points, name_by_position, partness

Detection = dict[str, Any]
Reporter = Callable[..., None]


def public_detection(detection: Detection) -> Detection:
    """Detection without numpy arrays - safe to JSON-serialise or send over HTTP."""
    return {
        key: value
        for key, value in detection.items()
        if not isinstance(value, np.ndarray) and not key.endswith("mask")
    }


def select_device(preference: str = "auto") -> str:
    if preference == "cpu":
        return "cpu"
    if preference == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


class PerceptionService:
    """Lazy-loaded detection + segmentation pair."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.config = self.settings.perception
        self.device = select_device(self.settings.reasoning.device)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._lock = threading.Lock()
        self._detector_processor = None
        self._detector = None
        self._segmenter_processor = None
        self._segmenter = None
        # image embeddings are expensive and reusable across every prompt on one image
        self._embedding_key: int | None = None
        self._embedding: Any = None
        self._embedding_sizes: Any = None

    # ------------------------------------------------------------------ load

    @property
    def loaded(self) -> bool:
        return self._detector is not None and self._segmenter is not None

    def load(self, progress: Reporter | None = None) -> None:
        """Load both models once, safely under concurrent callers."""
        report = progress or (lambda *a, **k: None)
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            token = self.settings.hf_token
            try:
                report(f"Loading detector {self.config.grounding_model_id} on {self.device}")
                self._detector_processor = AutoProcessor.from_pretrained(
                    self.config.grounding_model_id, token=token
                )
                self._detector = (
                    AutoModelForZeroShotObjectDetection.from_pretrained(
                        self.config.grounding_model_id, token=token
                    )
                    .to(self.device)
                    .eval()
                )

                report(f"Loading segmenter {self.config.segmentation_model_id} on {self.device}")
                self._segmenter_processor = Sam2Processor.from_pretrained(
                    self.config.segmentation_model_id, token=token
                )
                self._segmenter = (
                    Sam2Model.from_pretrained(
                        self.config.segmentation_model_id, token=token, dtype=self.dtype
                    )
                    .to(self.device)
                    .eval()
                )
            except Exception as exc:
                raise ModelUnavailableError(
                    f"perception models could not be loaded: {exc}",
                    details={"device": self.device},
                ) from exc
            report("Perception ready")

    def unload(self) -> None:
        self._detector = self._detector_processor = None
        self._segmenter = self._segmenter_processor = None
        self._invalidate_embedding()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def info(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "device": self.device,
            "detector": self.config.grounding_model_id,
            "segmenter": self.config.segmentation_model_id,
        }

    # ------------------------------------------------------- embedding cache

    def _invalidate_embedding(self) -> None:
        self._embedding_key = None
        self._embedding = None
        self._embedding_sizes = None

    @torch.inference_mode()
    def _image_embedding(self, image: Image.Image) -> tuple[Any, Any]:
        """Encode the image once and reuse it for every prompt on that image.

        The encoder is the expensive half of segmentation; prompting is cheap. Reusing
        the embedding across the box prompts and the part-search grid halves the cost
        and produces bit-identical masks.
        """
        key = id(image)
        if self._embedding_key == key and self._embedding is not None:
            return self._embedding, self._embedding_sizes
        base = self._segmenter_processor(images=image, return_tensors="pt").to(self.device)
        pixel_values = base["pixel_values"].to(self.dtype)
        self._embedding = self._segmenter.get_image_embeddings(pixel_values)
        self._embedding_sizes = base["original_sizes"]
        self._embedding_key = key
        return self._embedding, self._embedding_sizes

    # -------------------------------------------------------------- locating

    @torch.inference_mode()
    def locate(
        self,
        image: Image.Image,
        phrases: list[str],
        progress: Reporter | None = None,
    ) -> list[Detection]:
        """Ground `phrases` in `image` and segment every hit."""
        report = progress or (lambda *a, **k: None)
        self.load(report)
        self._invalidate_embedding()

        cleaned = [p.strip().lower().rstrip(".") for p in phrases if p and p.strip()]
        cleaned = list(dict.fromkeys(cleaned))  # dedupe, preserve order
        if not cleaned:
            return []

        report(f"Grounding {len(cleaned)} phrase(s) separately")
        boxes: list[np.ndarray] = []
        scores: list[float] = []
        labels: list[str] = []
        raw_labels: list[str] = []

        for phrase in cleaned:
            inputs = self._detector_processor(
                images=image, text=phrase + ".", return_tensors="pt"
            ).to(self.device)
            outputs = self._detector(**inputs)
            result = self._detector_processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=self.config.box_threshold,
                text_threshold=self.config.text_threshold,
                target_sizes=[image.size[::-1]],  # (height, width)
            )[0]

            phrase_boxes = result["boxes"].detach().cpu().numpy()
            phrase_scores = result["scores"].detach().cpu().numpy()
            spans = [str(x) for x in (result.get("text_labels") or result.get("labels") or [])]
            if len(phrase_boxes) == 0:
                report(f"  '{phrase}': nothing found")
                continue

            keep = np.argsort(-phrase_scores)[: self.config.max_per_phrase]
            keep = drop_slivers(phrase_boxes, keep)
            report(f"  '{phrase}': {len(keep)} instance(s), best {phrase_scores[keep[0]]:.2f}")
            for index in keep:
                boxes.append(phrase_boxes[index])
                scores.append(float(phrase_scores[index]))
                labels.append(phrase)  # the phrase asked for, not a stitched token span
                raw_labels.append(spans[index] if index < len(spans) else phrase)

        if not boxes:
            return []

        masks = self._segment_boxes(image, np.array(boxes), report)
        detections: list[Detection] = []
        for index, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            mask = masks[index] if index < len(masks) else None
            detection: Detection = {
                "id": index + 1,
                "label": label or "object",
                "raw_label": raw_labels[index],
                "query_phrase": label,
                "score": round(float(score), 4),
                "bbox": [round(float(v), 1) for v in box],
                "source": "grounding+segmentation" if mask is not None else "grounding",
            }
            detection.update(describe_mask(box, mask))
            detection["mask"] = mask
            detections.append(detection)

        detections = deduplicate(detections, lambda m: report(f"  {m}"), self.config.duplicate_iou)
        detections = drop_specks(detections, lambda m: report(f"  {m}"), self.config.speck_ratio)
        detections = detections[: self.config.max_detections]
        detections = disambiguate(detections)
        for index, detection in enumerate(detections, start=1):
            detection["id"] = index
        report(f"{len(detections)} distinct object(s) after filtering")
        return detections

    @torch.inference_mode()
    def _segment_boxes(
        self, image: Image.Image, boxes: np.ndarray, report: Reporter
    ) -> list[np.ndarray]:
        """Masks for detector boxes. Segmentation is a refinement, never a hard requirement."""
        try:
            embedding, sizes = self._image_embedding(image)
            prompts = self._segmenter_processor(
                images=image,
                input_boxes=[[[float(v) for v in box] for box in boxes]],
                return_tensors="pt",
            ).to(self.device)
            outputs = self._segmenter(
                input_boxes=prompts["input_boxes"],
                image_embeddings=embedding,
                multimask_output=False,
            )
            masks = self._segmenter_processor.post_process_masks(
                outputs.pred_masks.float().cpu(), sizes
            )[0]
            masks = masks.squeeze(1) if masks.ndim == 4 else masks
            return [m.numpy().astype(bool) for m in masks]
        except Exception as exc:
            report(f"segmentation unavailable ({type(exc).__name__}: {exc}); using boxes only")
            return []

    # ---------------------------------------------------------- part discovery

    @torch.inference_mode()
    def discover_parts(
        self,
        image: Image.Image,
        parent: Detection,
        count: int = 4,
        base_label: str = "part",
        progress: Reporter | None = None,
    ) -> list[Detection]:
        """Find the repeated parts of an object geometrically. See :mod:`.parts`."""
        report = progress or (lambda *a, **k: None)
        self.load(report)
        if parent.get("mask") is None:
            return []

        parent_area = float(parent.get("area_px") or 0) or 1.0
        gray = np.array(image.convert("L")).astype(np.float32)
        points = grid_points(parent, self.config.part_grid)
        if not points:
            return []
        report(f"Part search: {len(points)} prompt points inside '{parent['label']}'")

        embedding, sizes = self._image_embedding(image)
        candidates: list[tuple[float, np.ndarray, dict[str, Any]]] = []
        chunk_size = max(1, self.config.part_chunk)

        for start in range(0, len(points), chunk_size):
            chunk = points[start : start + chunk_size]
            prompts = self._segmenter_processor(
                images=image,
                input_points=[[[p] for p in chunk]],
                input_labels=[[[1] for _ in chunk]],
                return_tensors="pt",
            ).to(self.device)
            outputs = self._segmenter(
                input_points=prompts["input_points"],
                input_labels=prompts["input_labels"],
                image_embeddings=embedding,
                multimask_output=True,
            )
            masks = self._segmenter_processor.post_process_masks(
                outputs.pred_masks.float().cpu(), sizes
            )[0]
            scores = outputs.iou_scores.float().cpu().numpy().reshape(len(chunk), -1)

            for obj_index in range(masks.shape[0]):
                # every proposal is a candidate, not just the most confident one
                for mask_index in range(masks.shape[1]):
                    mask = masks[obj_index, mask_index].numpy().astype(bool)
                    area = float(mask.sum())
                    if not (
                        self.config.part_min_area_ratio * parent_area
                        <= area
                        <= self.config.part_max_area_ratio * parent_area
                    ):
                        continue
                    quality, shape = partness(
                        mask, parent, gray, float(scores[obj_index, mask_index])
                    )
                    if quality > 0:
                        candidates.append((quality, mask, shape))
            del masks, outputs

        if not candidates:
            report("Part search: no part-shaped regions found")
            return []

        parts: list[Detection] = []
        for quality, mask, shape in sorted(candidates, key=lambda c: -c[0]):
            part: Detection = {
                "label": base_label,
                "query_phrase": base_label,
                "score": round(float(quality), 4),
                "bbox": [float(v) for v in mask_bbox(mask)],
                "source": "part_search",
                "shape": shape,
            }
            part.update(describe_mask(part["bbox"], mask))
            part["mask"] = mask
            if any(region_iou(part, kept) > self.config.part_overlap_iou for kept in parts):
                continue
            parts.append(part)
            if len(parts) >= max(count, 2):
                break

        parts = name_by_position(parts, parent)
        report(
            f"Part search: {len(parts)} distinct part(s) - "
            + ", ".join(f"{p['label']} ({p['score']:.2f})" for p in parts)
        )
        return parts
