"""The embodiment profile - the seam that makes this system federated.

A profile describes a robot as **data**: its actors, its tools, the skills it can be
asked for, and the coordination doctrine that governs how they cooperate. Planning
code never names a specific robot; it reads a profile. Supporting a second robot means
adding a YAML file, not editing Python.

AIHand ships as ``profiles/aihand.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from ..core.errors import ConfigurationError


class Tool(BaseModel):
    """An end-effector an actor can use."""

    id: str
    display: str
    arm: str = Field(..., description="id of the actor carrying this tool")
    capabilities: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    use_when: list[str] = Field(default_factory=list)
    avoid_when: list[str] = Field(default_factory=list)
    joints: list[str] = Field(default_factory=list, description="authoritative URDF joint names")
    links: list[str] = Field(default_factory=list, description="authoritative URDF link names")
    coupled: bool = Field(False, description="several physical parts acting as one logical tool")
    hooking: bool = Field(False, description="can catch or hook an edge for support")
    notes: str | None = None

    def prompt_block(self) -> str:
        lines = [
            f"  - {self.id} (arm: {self.arm}): {self.display}",
            f"      can: {', '.join(self.capabilities)}" if self.capabilities else "",
            f"      use when: {'; '.join(self.use_when)}" if self.use_when else "",
            f"      avoid when: {'; '.join(self.avoid_when)}" if self.avoid_when else "",
            f"      note: {self.notes}" if self.notes else "",
        ]
        return "\n".join(line for line in lines if line)


class Actor(BaseModel):
    """An independently controllable mechanism."""

    id: str
    display: str
    kind: str = ""
    role_class: str = Field(
        "manipulator",
        description="'holder' actors carry whole objects, 'manipulator' actors work on parts",
    )
    capabilities: list[str] = Field(default_factory=list)
    default_tool: str | None = None
    tools: list[str] = Field(default_factory=list)
    joints: list[str] = Field(default_factory=list)
    side: str | None = Field(None, description="left | right | centre - used for reach matching")
    policy: str | None = None


class Example(BaseModel):
    """A worked reference the model is shown."""

    task: str
    narrative: str


class EmbodimentProfile(BaseModel):
    """Everything planning needs to know about one robot."""

    name: str
    display_name: str
    description: str = ""
    version: str = "1.0"

    actors: list[Actor]
    tools: dict[str, Tool] = Field(default_factory=dict)
    skills: dict[str, list[str]] = Field(default_factory=dict)
    doctrine: list[str] = Field(default_factory=list)
    examples: list[Example] = Field(default_factory=list)

    part_words: list[str] = Field(
        default_factory=list,
        description="nouns that denote a manipulable part of a larger object",
    )
    holding_skill_words: list[str] = Field(default_factory=lambda: ["hold", "stabilize", "support"])
    output_adapter: str = Field("generic", description="adapter that formats the final plan")
    coordinate_frame: str = "image_pixels_2d"
    source_documents: list[str] = Field(default_factory=list)

    # ------------------------------------------------------------ validation

    @model_validator(mode="after")
    def _cross_check(self) -> "EmbodimentProfile":
        actor_ids = {actor.id for actor in self.actors}
        for tool_id, tool in self.tools.items():
            if tool.id != tool_id:
                raise ValueError(f"tool key {tool_id!r} does not match its id {tool.id!r}")
            if tool.arm not in actor_ids:
                raise ValueError(f"tool {tool_id!r} names unknown actor {tool.arm!r}")
        for actor in self.actors:
            unknown = set(actor.tools) - set(self.tools)
            if unknown:
                raise ValueError(f"actor {actor.id!r} names unknown tools {sorted(unknown)}")
            if actor.default_tool and actor.default_tool not in self.tools:
                raise ValueError(f"actor {actor.id!r} default_tool {actor.default_tool!r} is unknown")
        return self

    # ---------------------------------------------------------------- lookup

    @property
    def actor_ids(self) -> list[str]:
        return [actor.id for actor in self.actors]

    @property
    def all_skills(self) -> set[str]:
        return {skill for group in self.skills.values() for skill in group}

    def actor(self, actor_id: str) -> Actor | None:
        return next((a for a in self.actors if a.id == actor_id), None)

    def holders(self) -> list[Actor]:
        return [a for a in self.actors if a.role_class == "holder"]

    def manipulators(self) -> list[Actor]:
        return [a for a in self.actors if a.role_class == "manipulator"]

    def default_tool_for(self, actor_id: str) -> str | None:
        actor = self.actor(actor_id)
        return actor.default_tool if actor else None

    def actor_for_side(self, side: str) -> str | None:
        match = next((a for a in self.manipulators() if a.side == side), None)
        return match.id if match else None

    def is_holding_skill(self, skill: str | None) -> bool:
        text = (skill or "").lower()
        return any(word in text for word in self.holding_skill_words)

    # ---------------------------------------------------------------- prompt

    def prompt_block(self) -> str:
        """Compact description injected into every reasoning prompt."""
        lines = [f"EMBODIMENT: {self.display_name}", ""]
        if self.description:
            lines += [self.description, ""]
        for actor in self.actors:
            lines.append(f"- {actor.id} ({actor.display}): {actor.kind}")
            if actor.capabilities:
                lines.append(f"    can: {', '.join(actor.capabilities)}")
            if actor.tools:
                lines.append(f"    tools: {', '.join(actor.tools)}")
            if actor.policy:
                lines.append(f"    policy: {actor.policy}")
        lines += ["", "TOOLS (choose only from these):"]
        lines += [tool.prompt_block() for tool in self.tools.values()]
        lines += ["", "SKILLS:"]
        for group, skills in self.skills.items():
            lines.append(f"  {group}: {', '.join(skills)}")
        if self.doctrine:
            lines += ["", "COORDINATION DOCTRINE:"]
            lines += [f"  - {rule}" for rule in self.doctrine]
        return "\n".join(lines)

    def examples_block(self) -> str:
        return "\n\n".join(
            f'REFERENCE EXAMPLE (task: "{ex.task}")\n{ex.narrative}' for ex in self.examples
        )

    def summary(self) -> dict[str, Any]:
        """Small payload for the API and the UI."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "version": self.version,
            "actors": [a.model_dump() for a in self.actors],
            "tools": {k: v.model_dump() for k, v in self.tools.items()},
            "skills": self.skills,
            "doctrine": self.doctrine,
            "output_adapter": self.output_adapter,
        }


def load_profile_file(path: Path) -> EmbodimentProfile:
    """Read and validate one profile YAML."""
    if not path.exists():
        raise ConfigurationError(f"embodiment profile not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"profile {path.name} is not valid YAML: {exc}") from exc
    try:
        return EmbodimentProfile.model_validate(raw)
    except Exception as exc:
        raise ConfigurationError(f"profile {path.name} is invalid: {exc}") from exc
