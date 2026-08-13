"""The action plan - the contract every consumer depends on.

A step carries three layers, in decreasing order of authority:

1. **semantics** - actor, skill, tool, target, dependencies. What the model decided.
2. **primitive** - the parameterised motion (arc about a hinge, linear with standoff,
   bilateral grip). This is the authoritative geometry, and it is what a motion planner
   actually wants: Lula's ``TaskSpacePathSpec`` takes ``add_linear_path`` /
   ``add_three_point_arc``, and cuRobo's ``plan_grasp`` takes a pose plus an approach
   offset. Neither wants a resampled polyline.
3. **trajectory** - a polyline *derived* from the primitive, for rendering and for
   consumers that only want waypoints. Never the source of truth.

No timestamps or velocities are emitted anywhere, by design: Lula and cuRobo retime
trajectories themselves, and inventing timings here would be discarded or, worse,
obeyed. Speed intent travels as a per-phase profile class instead.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

Point = list[float]


# --------------------------------------------------------------------- enums


class Phase(str, Enum):
    APPROACH = "approach"
    CONTACT = "contact"
    MANIPULATION = "manipulation"
    RELEASE = "release"
    RETRACT = "retract"


class PrimitiveType(str, Enum):
    ARC = "arc"
    LINEAR = "linear"
    PRESS = "press"
    BILATERAL_GRIP = "bilateral_grip"


class ToolState(str, Enum):
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    ENGAGED = "engaged"


class HeightClass(str, Enum):
    """Where a waypoint sits relative to the support surface.

    The 3D lift happens downstream; this is the hint that makes it possible.
    """

    ON_SURFACE = "on_surface"
    ABOVE_SURFACE = "above_surface"
    FREE_SPACE = "free_space"


class SpeedProfile(str, Enum):
    FAST_FREE = "fast_free"
    MEDIUM = "medium"
    GUARDED_SLOW = "guarded_slow"


class ApproachAxis(str, Enum):
    SURFACE_NORMAL = "surface_normal"
    TOP_DOWN = "top_down"
    TOOL_Z = "-tool_z"
    FROM_LEFT = "from_left"
    FROM_RIGHT = "from_right"


class GroundingStatus(str, Enum):
    GROUNDED = "grounded"
    UNGROUNDED = "ungrounded"


# ---------------------------------------------------------------- primitives


class ArcPrimitive(BaseModel):
    """Revolute motion about an axis - a flap, a lid, a door.

    Fully specified by the axis and the angle; the projected polyline is a rendering
    of it, not a substitute for it.
    """

    type: Literal[PrimitiveType.ARC] = PrimitiveType.ARC
    hinge: list[Point] = Field(..., description="two image points defining the rotation axis")
    angle_deg: float
    sense: Literal["cw", "ccw"] = "ccw"
    radius_px: float
    axis_depth_hint: Literal["on_support_surface", "on_object_rim", "parallel_to_image_plane"] = (
        "on_object_rim"
    )


class LinearPrimitive(BaseModel):
    """Straight translation between two points."""

    type: Literal[PrimitiveType.LINEAR] = PrimitiveType.LINEAR
    start: Point
    end: Point
    length_px: float


class PressPrimitive(BaseModel):
    """Short guarded motion into a surface."""

    type: Literal[PrimitiveType.PRESS] = PrimitiveType.PRESS
    at: Point
    direction: Point = Field(..., description="unit vector in image space")
    depth_px: float


class BilateralGripPrimitive(BaseModel):
    """Two opposing contacts closing on an object.

    A grip is not a path, and encoding it as one produced a nonsensical line across
    the object. It is two contacts and a closing distance.
    """

    type: Literal[PrimitiveType.BILATERAL_GRIP] = PrimitiveType.BILATERAL_GRIP
    contacts: list[Point] = Field(..., min_length=2, max_length=2)
    close_by_px: float
    grip_axis: Literal["horizontal", "vertical"] = "horizontal"
    surface: str = Field("object_body", description="what the jaws close on")


Primitive = ArcPrimitive | LinearPrimitive | PressPrimitive | BilateralGripPrimitive


# --------------------------------------------------------------- trajectories


class Waypoint(BaseModel):
    point: Point
    height_class: HeightClass = HeightClass.ABOVE_SURFACE


class Trajectory(BaseModel):
    """Polyline form, derived from the primitive."""

    approach: list[Point] = Field(default_factory=list)
    contact: list[Point] = Field(default_factory=list)
    manipulation: list[Point] = Field(default_factory=list)
    release: list[Point] = Field(default_factory=list)
    retract: list[Point] = Field(default_factory=list)
    derived_from: str = Field("primitive", description="primitive | model")
    height_classes: dict[str, HeightClass] = Field(default_factory=dict)

    def points(self, phase: Phase | str) -> list[Point]:
        return list(getattr(self, Phase(phase).value, []) or [])

    def all_points(self) -> list[Point]:
        return [p for phase in Phase for p in self.points(phase)]


class MotionEnvelope(BaseModel):
    """Metric and qualitative intent that pixels cannot express."""

    standoff_m: float = Field(0.10, description="approach standoff along approach_axis")
    retract_m: float = Field(0.10, description="clearance after release")
    approach_axis: ApproachAxis = ApproachAxis.SURFACE_NORMAL
    phase_profile: dict[str, SpeedProfile] = Field(
        default_factory=lambda: {
            Phase.APPROACH.value: SpeedProfile.FAST_FREE,
            Phase.CONTACT.value: SpeedProfile.GUARDED_SLOW,
            Phase.MANIPULATION.value: SpeedProfile.MEDIUM,
            Phase.RELEASE.value: SpeedProfile.GUARDED_SLOW,
            Phase.RETRACT.value: SpeedProfile.FAST_FREE,
        }
    )
    tool_state: dict[str, ToolState] = Field(default_factory=dict)
    contact_force_n: float | None = None


class MotionStats(BaseModel):
    waypoints: int = 0
    path_px: float = 0.0
    span_px: float = 0.0
    degenerate: bool = False
    source: str = Field("synthesized", description="synthesized | model")
    notes: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------- steps


class StepGrounding(BaseModel):
    """How this step was tied to something perception actually saw."""

    status: GroundingStatus = GroundingStatus.UNGROUNDED
    detection_id: int | None = None
    detected_label: str | None = None
    score: float | None = None
    bbox: list[float] | None = None
    centroid: Point | None = None
    snapped_points: int = 0
    reason: str | None = None
    note: str | None = None


class ActionStep(BaseModel):
    """One actor performing one skill."""

    step: int
    actor: str
    skill: str
    tool: str | None = None
    target: str | None = None
    contact_region: str | None = None
    interaction: str | None = None
    description: str | None = None

    primitive: Primitive | None = Field(None, discriminator="type")
    trajectory: Trajectory = Field(default_factory=Trajectory)
    envelope: MotionEnvelope = Field(default_factory=MotionEnvelope)
    motion: MotionStats = Field(default_factory=MotionStats)
    grounding: StepGrounding = Field(default_factory=StepGrounding)

    depends_on: list[int] = Field(default_factory=list)
    simultaneous_with: list[int] = Field(default_factory=list)
    termination: str | None = None

    executable_2d: bool = False
    skill_known: bool = True
    tool_known: bool | None = None
    actor_as_planned: str | None = Field(None, description="set when the actor was corrected")
    tool_as_planned: str | None = None


# ------------------------------------------------------------------ analysis


class SceneObject(BaseModel):
    name: str
    description: str | None = None
    relevance: str | None = None
    grounding_phrase: str | None = None
    state: str | None = None


class SceneUnderstanding(BaseModel):
    """What the model believes about the scene, before geometry."""

    description: str | None = None
    objects: list[SceneObject] = Field(default_factory=list)
    target_object: str | None = None
    obstruction: str | None = None
    accessibility: str | None = None


class Feasibility(BaseModel):
    possible: bool = True
    reason: str | None = None
    missing: list[str] = Field(default_factory=list)
    already_satisfied: bool = False


class ActorAssignment(BaseModel):
    involved: bool = False
    role: str | None = None
    tool: str | None = None
    target: str | None = None
    contact_region: str | None = None
    why: str | None = None


class Coordination(BaseModel):
    """Who acts, with what, and why."""

    assignments: dict[str, ActorAssignment] = Field(default_factory=dict)
    secondary_required: bool | None = None
    why_secondary: str | None = None
    tooling: list[dict[str, Any]] = Field(default_factory=list)
    dependencies: list[dict[str, Any]] = Field(default_factory=list)


class SafetyReport(BaseModel):
    """What must be true before anything moves."""

    executable_in_2d: bool = False
    executable_in_3d: bool = False
    reason_3d: str = (
        "Only image-plane coordinates are available. Depth (RGB-D or 6D pose) plus "
        "camera-to-robot calibration must resolve these before a motion planner can run."
    )
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    next_stage: list[str] = Field(
        default_factory=lambda: [
            "depth lookup / 6D pose",
            "camera-to-robot transform",
            "motion planning (Lula / cuRobo)",
        ]
    )


class ActionPlan(BaseModel):
    """The complete result of one run."""

    task: str
    task_type: str | None = None
    mode: str = "autonomous"
    embodiment: str = "generic"
    confidence: float | None = None

    scene: SceneUnderstanding = Field(default_factory=SceneUnderstanding)
    feasibility: Feasibility = Field(default_factory=Feasibility)
    coordination: Coordination = Field(default_factory=Coordination)
    steps: list[ActionStep] = Field(default_factory=list)

    final_state: dict[str, Any] = Field(default_factory=dict)
    risks: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    safety: SafetyReport = Field(default_factory=SafetyReport)

    coordinate_frame: str = "image_pixels_2d"
    image_size: dict[str, int] = Field(default_factory=dict)

    def step_by_number(self, number: int) -> ActionStep | None:
        return next((s for s in self.steps if s.step == number), None)

    def actors_used(self) -> list[str]:
        seen: list[str] = []
        for step in self.steps:
            if step.actor not in seen:
                seen.append(step.actor)
        return seen
