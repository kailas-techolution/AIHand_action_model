"""Reasoning facade.

Two calls, both robot-agnostic - everything machine-specific arrives through the profile:

* :meth:`ReasoningService.understand` - scene, feasibility and role assignment.
* :meth:`ReasoningService.compose` - the ordered action sequence, either invented
  (autonomous) or bound to the operator's own steps (guided).
"""

from __future__ import annotations

from typing import Any, Callable

from ..core.logging import Category
from ..core.settings import Settings, get_settings
from ..embodiment.profile import EmbodimentProfile
from .parsing import extract_json
from .planner import VisionLanguagePlanner
from .prompts import ACTION_PREFILL, action_prompt, guided_prompt, understanding_prompt

Reporter = Callable[..., None]


def _reporter(progress: Any) -> Reporter:
    """Accept either a ProgressReporter or a plain callable."""
    if progress is None:
        return lambda *a, **k: None
    if hasattr(progress, "emit"):
        return lambda message, **kw: progress.emit(Category.METRIC, message, **kw)
    return progress


class ReasoningService:
    """Owns the vision-language passes."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.planner = VisionLanguagePlanner(self.settings)

    # -------------------------------------------------------------- lifecycle

    @property
    def loaded(self) -> bool:
        return self.planner.loaded

    def load(self, progress: Any = None) -> None:
        self.planner.load(_reporter(progress))

    def info(self) -> dict[str, Any]:
        return self.planner.info()

    # ----------------------------------------------------------------- passes

    def understand(
        self,
        image_path: str,
        task: str,
        profile: EmbodimentProfile,
        size: tuple[int, int],
        progress: Any = None,
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        """Scene, feasibility and who-does-what."""
        report = _reporter(progress)
        prompt = understanding_prompt(task, profile, size[0], size[1])
        text, meta = self.planner.generate(
            image_path,
            prompt,
            self.settings.reasoning.max_new_tokens_understanding,
            report,
            "understanding",
        )
        parsed = extract_json(text) or {}
        meta["parsed"] = bool(parsed)
        return parsed, text, meta

    def compose(
        self,
        image_path: str,
        task: str,
        profile: EmbodimentProfile,
        understanding: dict[str, Any],
        detections: list[dict[str, Any]],
        role_targets: dict[str, dict[str, Any]],
        size: tuple[int, int],
        progress: Any = None,
        user_steps: list[str] | None = None,
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        """The ordered action sequence.

        Retried once when the model returns no actions - the prefill makes that rare, but
        an empty list is worth one stricter attempt before giving up.
        """
        report = _reporter(progress)
        attempts: list[tuple[dict[str, Any], str, dict[str, Any]]] = []

        for insist in (False, True):
            if user_steps:
                prompt = guided_prompt(
                    task, profile, understanding, detections, role_targets,
                    user_steps, size[0], size[1], insist=insist,
                )
                label = "binding" + (" (retry)" if insist else "")
            else:
                prompt = action_prompt(
                    task, profile, understanding, detections, role_targets,
                    size[0], size[1], insist=insist,
                )
                label = "composition" + (" (retry)" if insist else "")

            text, meta = self.planner.generate(
                image_path,
                prompt,
                self.settings.reasoning.max_new_tokens_actions,
                report,
                label,
                prefill=ACTION_PREFILL,
            )
            parsed = extract_json(text) or {}
            actions = parsed.get("actions") or parsed.get("execution_order") or []
            parsed["actions"] = actions
            meta["parsed"] = bool(parsed)
            meta["mode"] = "guided" if user_steps else "autonomous"
            attempts.append((parsed, text, meta))
            if actions:
                return parsed, text, meta
            report(
                f"{label}: no actions returned"
                + ("" if insist else "; retrying with a stricter instruction")
            )
        return attempts[-1]
