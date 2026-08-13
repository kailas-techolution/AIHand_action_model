"""The planning pipeline.

Stages, in order, each reporting progress so the API can stream it:

    prepare -> understand -> perceive -> compose -> ground -> render -> export

The stage boundaries are where the guarantees live. Understanding may hallucinate freely;
perception measures; composition may only reference what was measured; grounding refuses
what cannot be tied to a mask; export formats for whichever robot asked.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from pathlib import Path

import numpy as np
from PIL import Image

from ..adapters import get_adapter
from ..core.errors import ReasoningError
from ..core.geometry import contains_point, distance, region_iou, snap_to_region
from ..core.logging import Category
from ..core.progress import ProgressReporter
from ..core.settings import Settings, get_settings
from ..core.workspace import RunWorkspace
from ..embodiment.profile import EmbodimentProfile
from ..embodiment.registry import get_profile
from ..models.plan import (
    ActionPlan,
    ActionStep,
    ActorAssignment,
    Coordination,
    Feasibility,
    GroundingStatus,
    SceneObject,
    SceneUnderstanding,
    StepGrounding,
)
from ..motion.synthesis import MotionSynthesiser, SynthesisContext
from ..perception.parts import QUALITY_FLOOR, name_by_position, part_quality
from ..perception.service import PerceptionService, public_detection
from ..reasoning.service import ReasoningService
from ..rendering.overlays import render_all
from . import grounding as ground
from .runs import PlanRequest, RunRecord
from .validation import build_safety, normalise_actor, normalise_tool

Detection = dict[str, Any]


class PlanningPipeline:
    """Owns the models and runs the stages. One instance per process."""

    def __init__(self, settings: Settings | None = None, profile: EmbodimentProfile | None = None) -> None:
        self.settings = settings or get_settings()
        self.profile = profile or get_profile(settings=self.settings)
        self.perception = PerceptionService(self.settings)
        self.reasoning = ReasoningService(self.settings)
        self.synthesiser = MotionSynthesiser(self.settings.motion)
        self._gpu_lock = threading.Lock()  # one heavy run at a time on a single card

    # ------------------------------------------------------------- lifecycle

    def warmup(self, progress: Any = None) -> None:
        report = progress or (lambda *a, **k: None)
        self.reasoning.load(report)
        self.perception.load(report)

    @property
    def ready(self) -> bool:
        return self.reasoning.loaded and self.perception.loaded

    def info(self) -> dict[str, Any]:
        return {
            "reasoning": self.reasoning.info(),
            "perception": self.perception.info(),
            "embodiment": self.profile.name,
            "ready": self.ready,
        }

    # ------------------------------------------------------------------ run

    def run(self, record: RunRecord) -> dict[str, Any]:
        """Execute one request. Raises only on unrecoverable failure."""
        with self._gpu_lock:
            return self._execute(record)

    def _execute(self, record: RunRecord) -> dict[str, Any]:
        started = time.time()
        reporter = record.reporter
        request = record.request
        workspace = record.workspace
        profile = (
            get_profile(request.embodiment, self.settings) if request.embodiment else self.profile
        )
        timings: dict[str, Any] = {}

        # -- prepare ------------------------------------------------------
        reporter.begin_stage("prepare", "Preparing image")
        image = self._prepare_image(request.image_path)
        size = image.size
        source = workspace.save_image("input", "input", "source.png", image, "scene as analysed")
        reporter.metric(f"Image {size[0]}x{size[1]}", data={"width": size[0], "height": size[1]})

        # Perception weights load while the first model pass runs - the two are
        # independent, and this hides most of the cold-start cost.
        loader = threading.Thread(
            target=lambda: self._safe_load(reporter), name="perception-load", daemon=True
        )
        loader.start()

        # -- understand ---------------------------------------------------
        reporter.begin_stage("understand", "Scene understanding and role assignment")
        understanding, understanding_raw, meta = self.reasoning.understand(
            str(source), request.task, profile, size, reporter
        )
        timings["understanding"] = meta
        if not understanding:
            raise ReasoningError("the understanding pass returned nothing parsable")
        reporter.result(
            "Coordination decided",
            data={"coordination": understanding.get("coordination")},
        )

        # -- perceive -----------------------------------------------------
        reporter.begin_stage("perceive", "Grounding and segmentation")
        loader.join()
        perceive_started = time.time()
        phrases = self._grounding_phrases(understanding, request.task)
        reporter.metric(f"Phrases: {', '.join(phrases) or '(none)'}")
        detections = self.perception.locate(image, phrases, reporter.as_callable())
        detections = self._ensure_parts(image, understanding, detections, profile, reporter)
        timings["perception"] = {"seconds": round(time.time() - perceive_started, 1)}
        reporter.result(
            f"{len(detections)} object(s) localised",
            data={"detections": [public_detection(d) for d in detections]},
        )

        # -- compose ------------------------------------------------------
        reporter.begin_stage("compose", "Composing the action sequence")
        targets, rejected = ground.role_targets(understanding, detections, profile)
        for actor_id, detection in targets.items():
            reporter.metric(f"{actor_id} -> '{detection['label']}' at {detection['centroid']}")
        for actor_id, (target, detection) in rejected.items():
            reporter.issue(
                f"{actor_id}: rejected '{detection['label']}' at {detection['centroid']} for "
                f"'{target}' - too far from the held object to be part of it"
            )
        actions, actions_raw, meta = self.reasoning.compose(
            str(source),
            request.task,
            profile,
            understanding,
            [public_detection(d) for d in detections],
            {k: public_detection(v) for k, v in targets.items()},
            size,
            reporter,
            user_steps=request.steps or None,
        )
        timings["composition"] = meta
        if not actions.get("actions"):
            raise ReasoningError("the composition pass produced no actions")

        # -- ground -------------------------------------------------------
        reporter.begin_stage("ground", "Grounding actions in measured geometry")
        plan = self._build_plan(
            request, profile, understanding, actions, detections, targets, rejected, size
        )
        plan.safety = build_safety(plan, detections, profile)
        grounded = sum(1 for s in plan.steps if s.grounding.status == GroundingStatus.GROUNDED)
        reporter.result(f"{grounded}/{len(plan.steps)} step(s) grounded")

        # -- render -------------------------------------------------------
        reporter.begin_stage("render", "Rendering overlays")
        images = render_all(image, detections, plan.steps, workspace, profile)
        for name, path in images.items():
            reporter.result(f"rendered {name}", artifact=path)

        # -- export -------------------------------------------------------
        reporter.begin_stage("export", "Formatting output")
        total_seconds = round(time.time() - started, 1)
        timings["total_seconds"] = total_seconds
        context = {
            "run_id": record.id,
            "task": request.task,
            "mode": request.mode,
            "embodiment": profile.name,
            "timings": timings,
            "detections": [public_detection(d) for d in detections],
        }
        adapter = get_adapter(profile.output_adapter)
        export = adapter.format(plan, context)
        export_path = workspace.save_json(
            "export", "export", f"{adapter.name}.json", export, f"{adapter.name} output format"
        )
        plan_path = workspace.save_json(
            "plan", "plan", "plan.json", plan.model_dump(mode="json"), "full action plan"
        )
        workspace.save_json(
            "perception",
            "perception",
            "perception.json",
            [public_detection(d) for d in detections],
            "detections with masks described",
        )

        result = {
            "run_id": record.id,
            "status": "done",
            "request": request.to_dict(),
            "plan": plan.model_dump(mode="json"),
            "export": export,
            "export_format": adapter.name,
            "images": {name: self._public_url(path) for name, path in images.items()},
            "artifacts": workspace.artifact_index(self._artifact_base(workspace)),
            "model_output": {"understanding": understanding_raw, "actions": actions_raw},
            "timings": timings,
            "embodiment": profile.summary(),
        }
        workspace.write_manifest(
            {
                "run_id": record.id,
                "created": record.created,
                "request": request.to_dict(),
                "status": "done",
                "timings": timings,
                "embodiment": profile.name,
                "safety": plan.safety.model_dump(mode="json"),
                "task": request.task,
            },
            self._artifact_base(workspace),
        )
        reporter.result(f"Plan complete in {total_seconds}s", artifact=plan_path)
        reporter.result("Export written", artifact=export_path)
        return result

    # ------------------------------------------------------------- stages

    def _safe_load(self, reporter: ProgressReporter) -> None:
        try:
            self.perception.load(reporter.as_callable())
        except Exception as exc:  # reported again when perception is actually used
            reporter.warning(f"perception preload failed: {exc}")

    def _prepare_image(self, path: str) -> Image.Image:
        image = Image.open(path).convert("RGB")
        limit = self.settings.max_image_side
        if max(image.size) > limit:
            scale = limit / max(image.size)
            image = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
        return image

    def _grounding_phrases(self, understanding: dict[str, Any], task: str) -> list[str]:
        phrases = []
        for obj in ((understanding.get("scene") or {}).get("objects") or []):
            phrase = (obj.get("grounding_phrase") or obj.get("name") or "").replace("_", " ").strip()
            if phrase:
                phrases.append(phrase)
        if not phrases:
            stop = {
                "the", "a", "an", "me", "my", "please", "and", "then", "for", "with", "to",
                "of", "on", "in", "it", "this", "that", "make", "get", "put", "open", "close",
                "give", "take", "pick", "up", "down", "from", "into",
            }
            phrases = [w for w in task.lower().replace(",", " ").split() if w not in stop and len(w) > 2]
        return phrases[:8]

    def _ensure_parts(
        self,
        image: Image.Image,
        understanding: dict[str, Any],
        detections: list[Detection],
        profile: EmbodimentProfile,
        reporter: ProgressReporter,
    ) -> list[Detection]:
        """Resolve the repeated parts of an object, and refuse the ones that are not parts.

        Every candidate faces the same test, whatever produced it. Trusting a detection
        because it was *labelled* a flap is how the whole box body ends up in a plan: an
        open-vocabulary detector answers "left box flap" with whatever is most box-like,
        and that answer then suppressed the geometric search that would have found the
        real flaps.
        """
        if not detections:
            return detections
        gray = np.array(image.convert("L")).astype(np.float32)

        for word, expected in ground.expected_part_counts(understanding, profile).items():
            if expected < 2:
                continue
            candidates = [d for d in detections if word in ground.normalise(d.get("label"))]
            parent = max(
                (d for d in detections if word not in ground.normalise(d.get("label"))),
                key=lambda d: d.get("area_px") or 0,
                default=None,
            )
            if parent is None or parent.get("mask") is None:
                continue

            verified: list[Detection] = []
            for candidate in candidates:
                quality, shape = part_quality(candidate, parent, gray)
                if quality >= QUALITY_FLOOR and not ground.covers_parent(candidate, detections):
                    candidate["shape"] = shape
                    candidate["part_quality"] = round(float(quality), 3)
                    verified.append(candidate)
                else:
                    reporter.issue(
                        f"rejected '{candidate['label']}' ({int(candidate['area_px'])}px) - "
                        f"does not look like a part of '{parent['label']}' "
                        f"(quality {quality:.2f})"
                    )

            if len(verified) >= expected:
                self._unify_part_names(verified, parent, word)
                detections = [d for d in detections if d in verified or d not in candidates]
                reporter.metric(f"{len(verified)} '{word}' instance(s) verified from grounding")
            else:
                reporter.metric(
                    f"scene expects {expected} '{word}' instances, grounding verified "
                    f"{len(verified)} - segmenting from '{parent['label']}'"
                )
                discovered = self.perception.discover_parts(
                    image, parent, expected, word, reporter.as_callable()
                )
                merged = self._merge_parts(verified, discovered, expected)
                self._unify_part_names(merged, parent, word)
                if not merged:
                    reporter.issue(
                        f"no verifiable '{word}' instances found; leaving grounding as is"
                    )
                    continue
                if len(merged) < expected:
                    reporter.issue(
                        f"resolved {len(merged)} of {expected} '{word}' instances - "
                        f"the rest stay ungrounded"
                    )
                detections = [d for d in detections if d not in candidates] + merged

            parts = [d for d in detections if word in ground.normalise(d.get("label"))]
            body = ground.body_mask_of(parent, parts)
            if body is not None:
                parent["body_mask"] = body
                reporter.metric(f"body of '{parent['label']}' isolated for holding contacts")
            for index, detection in enumerate(detections, start=1):
                detection["id"] = index
        return detections

    @staticmethod
    def _unify_part_names(parts: list[Detection], parent: Detection, word: str) -> list[Detection]:
        """Give every instance of a part the same naming scheme.

        Parts arrive from two sources with two vocabularies - "right flap of box" from
        grounding, "flap (back)" from the geometric search. Renaming them all by compass
        bearing means a plan can address any instance the same way, and side matching
        during grounding compares like with like.
        """
        for part in parts:
            part["label"] = word
            part.pop("instance", None)
            part.pop("base_label", None)
        return name_by_position(parts, parent)

    @staticmethod
    def _merge_parts(
        verified: list[Detection], discovered: list[Detection], expected: int
    ) -> list[Detection]:
        """Combine verified text-grounded parts with geometrically discovered ones.

        Geometric parts come first: they were selected *because* they look like facets,
        whereas a verified text part merely passed the same bar. Overlapping duplicates
        are dropped so one flap never appears twice under two names.
        """
        merged: list[Detection] = []
        for candidate in sorted(
            discovered + verified,
            key=lambda d: -(d.get("part_quality") or d.get("score") or 0),
        ):
            if any(region_iou(candidate, kept) > 0.4 for kept in merged):
                continue
            merged.append(candidate)
            if len(merged) >= expected:
                break
        return merged

    # ---------------------------------------------------------- plan build

    def _build_plan(
        self,
        request: PlanRequest,
        profile: EmbodimentProfile,
        understanding: dict[str, Any],
        actions: dict[str, Any],
        detections: list[Detection],
        targets: dict[str, Detection],
        rejected: dict[str, tuple[str, Detection]],
        size: tuple[int, int],
    ) -> ActionPlan:
        scene_raw = understanding.get("scene") or {}
        coordination_raw = understanding.get("coordination") or {}
        assignments = {
            actor_id: ActorAssignment(**{
                k: v for k, v in (block or {}).items()
                if k in ActorAssignment.model_fields
            })
            for actor_id, block in (coordination_raw.get("assignments") or {}).items()
        }

        plan = ActionPlan(
            task=actions.get("task") or understanding.get("task") or request.task,
            task_type=understanding.get("task_type"),
            mode=request.mode,
            embodiment=profile.name,
            confidence=actions.get("confidence", understanding.get("confidence")),
            scene=SceneUnderstanding(
                description=scene_raw.get("description"),
                objects=[
                    SceneObject(**{k: v for k, v in obj.items() if k in SceneObject.model_fields})
                    for obj in (scene_raw.get("objects") or [])
                    if isinstance(obj, dict)
                ],
                target_object=scene_raw.get("target_object"),
                obstruction=scene_raw.get("obstruction"),
                accessibility=scene_raw.get("accessibility"),
            ),
            feasibility=Feasibility(**{
                k: v for k, v in (understanding.get("feasibility") or {}).items()
                if k in Feasibility.model_fields
            }),
            coordination=Coordination(
                assignments=assignments,
                secondary_required=coordination_raw.get("secondary_required"),
                why_secondary=coordination_raw.get("why_secondary"),
                tooling=coordination_raw.get("tooling") or [],
                dependencies=coordination_raw.get("dependencies") or [],
            ),
            final_state=actions.get("final_state") or {},
            risks=actions.get("risks") or [],
            assumptions=actions.get("assumptions") or [],
            coordinate_frame=profile.coordinate_frame,
            image_size={"width": size[0], "height": size[1]},
        )

        anchor = ground.anchor_centroid(detections)
        body_mask = next((d.get("body_mask") for d in detections if d.get("body_mask") is not None), None)
        lookup = ground.object_lookup(understanding, detections)
        rejected_ids = {det["id"] for _, det in rejected.values()}
        context = SynthesisContext(
            image_size=size,
            anchor=anchor,
            body_mask=body_mask,
            holding_words=profile.holding_skill_words,
            settings=self.settings.motion,
        )

        for index, raw in enumerate(actions.get("actions") or [], start=1):
            if not isinstance(raw, dict):
                continue
            raw.setdefault("step", index)
            normalise_actor(raw, profile, anchor)
            normalise_tool(raw, profile)
            target, note = self._resolve_target(raw, detections, lookup, targets, rejected_ids, profile)

            if target is not None and target.get("body_mask") is not None:
                context.body_mask = target["body_mask"]
            elif body_mask is not None:
                context.body_mask = body_mask

            primitive, trajectory, envelope, stats = self.synthesiser.build(raw, target, context)
            grounding_info = self._grounding_info(target, note, raw, trajectory)

            plan.steps.append(
                ActionStep(
                    step=int(raw.get("step", index)),
                    actor=raw.get("actor", profile.actor_ids[0]),
                    skill=str(raw.get("skill") or "UNKNOWN"),
                    tool=raw.get("tool"),
                    target=raw.get("target"),
                    contact_region=raw.get("contact_region"),
                    interaction=raw.get("interaction"),
                    description=raw.get("description"),
                    primitive=primitive,
                    trajectory=trajectory,
                    envelope=envelope,
                    motion=stats,
                    grounding=grounding_info,
                    depends_on=[int(d) for d in (raw.get("depends_on") or []) if str(d).isdigit()],
                    simultaneous_with=[
                        int(d) for d in (raw.get("simultaneous_with") or []) if str(d).isdigit()
                    ],
                    termination=raw.get("termination"),
                    executable_2d=target is not None and bool(trajectory.contact),
                    skill_known=str(raw.get("skill")) in profile.all_skills,
                    tool_known=raw.get("tool") in profile.tools if raw.get("tool") else None,
                    actor_as_planned=raw.get("actor_as_planned"),
                    tool_as_planned=raw.get("tool_as_planned"),
                )
            )
        return plan

    def _resolve_target(
        self,
        raw: dict[str, Any],
        detections: list[Detection],
        lookup: dict[str, Detection],
        targets: dict[str, Detection],
        rejected_ids: set[int],
        profile: EmbodimentProfile,
    ) -> tuple[Detection | None, str | None]:
        """Which measured region this step acts on."""
        target_name = (raw.get("target") or "").strip()
        detection = lookup.get(ground.normalise(target_name)) or ground.fuzzy_match(
            target_name, detections
        )
        note = None
        actor_target = targets.get(raw.get("actor", ""))

        if detection is not None and detection.get("id") in rejected_ids:
            note = f"perception match '{detection['label']}' rejected as spatially implausible"
            detection = (
                actor_target
                if actor_target is not None and actor_target.get("id") not in rejected_ids
                else None
            )
            if detection is not None:
                note += f"; grounded on '{detection['label']}' instead"

        # Only refine a coarse target. A step already matched to a specific instance must
        # never be re-matched by part word - that collapsed every flap onto one mask.
        already_part = detection is not None and any(
            word in ground.normalise(detection.get("label")) for word in profile.part_words
        )
        if not already_part:
            parent = detection if detection is not None else actor_target
            part = ground.part_match(raw.get("contact_region"), detections, profile, parent)
            if part is not None and part is not detection and part.get("id") not in rejected_ids:
                detection = part
                note = (
                    f"grounded on '{part['label']}' from the contact region rather than "
                    f"the coarser target '{target_name}'"
                )
        return detection, note

    def _grounding_info(
        self,
        target: Detection | None,
        note: str | None,
        raw: dict[str, Any],
        trajectory: Any,
    ) -> StepGrounding:
        if target is None:
            return StepGrounding(
                status=GroundingStatus.UNGROUNDED,
                reason=note or f"no detection matched target '{raw.get('target')}'",
                note=note,
            )
        snapped = 0
        contact = trajectory.contact[0] if trajectory.contact else None
        if contact is not None and not contains_point(target, contact):
            corrected = snap_to_region(target, contact)
            if distance(corrected, contact) < 0.35 * max(target["bbox"][2], target["bbox"][3]):
                trajectory.contact[0] = [round(corrected[0], 1), round(corrected[1], 1)]
                snapped = 1
        return StepGrounding(
            status=GroundingStatus.GROUNDED,
            detection_id=target.get("id"),
            detected_label=target.get("label"),
            score=target.get("score"),
            bbox=target.get("bbox"),
            centroid=target.get("centroid"),
            snapped_points=snapped,
            note=note,
        )

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _artifact_base(workspace: RunWorkspace) -> str:
        """Public prefix for a run's files.

        Artefacts are served from the runs directory, whose layout is
        ``<date>/<run_id>/<section>/<file>`` - the date segment is part of the URL and
        omitting it produced an index full of 404s.
        """
        return f"/artifacts/{workspace.root.parent.name}/{workspace.root.name}"

    def _public_url(self, path: Any) -> str:
        path = Path(path)
        return f"/artifacts/{path.parent.parent.parent.name}/{path.parent.parent.name}/{path.parent.name}/{path.name}"
