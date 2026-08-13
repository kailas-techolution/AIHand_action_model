"""Where a run's artefacts live on disk.

Every run owns one directory, laid out the same way, so results are findable months
later and a consumer can rely on the paths:

    outputs/runs/<YYYY-MM-DD>/<run_id>/
        input/source.png
        perception/detections.png masks.png parts.png perception.json
        plan/trajectory.png composite.png plan.json
        export/<adapter>.json
        logs/run.jsonl
        run.json

`run.json` is the manifest: the request, the timings and an index of every artefact
with its public URL, so nothing has to be rediscovered by globbing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .settings import Settings, get_settings

#: Subdirectories created for every run, keyed by the stage that writes them.
SECTIONS = ("input", "perception", "plan", "export", "logs")


@dataclass(slots=True)
class Artifact:
    """One file a run produced."""

    name: str
    section: str
    path: Path
    media_type: str
    description: str = ""

    def to_dict(self, base_url: str = "") -> dict[str, Any]:
        return {
            "name": self.name,
            "section": self.section,
            "path": str(self.path),
            "url": f"{base_url}/{self.section}/{self.path.name}" if base_url else None,
            "media_type": self.media_type,
            "description": self.description,
            "bytes": self.path.stat().st_size if self.path.exists() else 0,
        }


@dataclass
class RunWorkspace:
    """Filesystem home of a single run."""

    run_id: str
    root: Path
    artifacts: dict[str, Artifact] = field(default_factory=dict)

    # -- construction -----------------------------------------------------

    @classmethod
    def create(cls, run_id: str, settings: Settings | None = None, day: str | None = None) -> "RunWorkspace":
        settings = settings or get_settings()
        root = settings.runs_dir / (day or date.today().isoformat()) / run_id
        for section in SECTIONS:
            (root / section).mkdir(parents=True, exist_ok=True)
        return cls(run_id=run_id, root=root)

    @classmethod
    def locate(cls, run_id: str, settings: Settings | None = None) -> "RunWorkspace | None":
        """Find an existing run without knowing which day it belongs to."""
        settings = settings or get_settings()
        for candidate in sorted(settings.runs_dir.glob(f"*/{run_id}"), reverse=True):
            if candidate.is_dir():
                return cls(run_id=run_id, root=candidate)
        return None

    # -- paths ------------------------------------------------------------

    def path_for(self, section: str, filename: str) -> Path:
        if section not in SECTIONS:
            raise ValueError(f"unknown section {section!r}; expected one of {SECTIONS}")
        return self.root / section / filename

    @property
    def manifest_path(self) -> Path:
        return self.root / "run.json"

    @property
    def log_path(self) -> Path:
        return self.root / "logs" / "run.jsonl"

    # -- writing ----------------------------------------------------------

    def register(
        self,
        name: str,
        section: str,
        filename: str,
        media_type: str,
        description: str = "",
    ) -> Path:
        """Reserve a path and record it in the artefact index."""
        path = self.path_for(section, filename)
        self.artifacts[name] = Artifact(
            name=name, section=section, path=path, media_type=media_type, description=description
        )
        return path

    def save_image(self, name: str, section: str, filename: str, image: Any, description: str = "") -> Path:
        path = self.register(name, section, filename, "image/png", description)
        image.save(path)
        return path

    def save_json(self, name: str, section: str, filename: str, payload: Any, description: str = "") -> Path:
        path = self.register(name, section, filename, "application/json", description)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def append_log(self, event: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")

    def write_manifest(self, manifest: dict[str, Any], base_url: str = "") -> Path:
        manifest = dict(manifest)
        manifest["artifacts"] = [a.to_dict(base_url) for a in self.artifacts.values()]
        self.manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return self.manifest_path

    # -- reading ----------------------------------------------------------

    def read_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_path.exists():
            return None
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def artifact_index(self, base_url: str = "") -> list[dict[str, Any]]:
        return [a.to_dict(base_url) for a in self.artifacts.values()]


def recent_runs(limit: int = 20, settings: Settings | None = None) -> list[dict[str, Any]]:
    """Manifests of the most recent runs on disk, newest first.

    Reads the filesystem rather than memory, so results survive a restart.
    """
    settings = settings or get_settings()
    manifests: list[tuple[float, dict[str, Any]]] = []
    for manifest_path in settings.runs_dir.glob("*/*/run.json"):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        manifests.append((manifest_path.stat().st_mtime, payload))
    manifests.sort(key=lambda item: item[0], reverse=True)
    return [payload for _, payload in manifests[:limit]]
