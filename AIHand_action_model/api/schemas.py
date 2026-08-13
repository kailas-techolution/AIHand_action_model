"""Request and response models.

These exist so the generated OpenAPI page is an accurate description of the service
rather than a list of untyped dictionaries.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PlanCreateRequest(BaseModel):
    """JSON form of a planning request. The multipart form accepts the same fields."""

    task: str = Field(..., description="what the robot should achieve", min_length=1)
    image_url: str | None = Field(None, description="fetch the scene image from here")
    image_path: str | None = Field(None, description="server-local image, for CLI and tests")
    steps: list[str] | None = Field(
        None,
        description="optional operator breakdown; supplying it selects guided mode",
    )
    mode: Literal["autonomous", "guided"] = "autonomous"
    embodiment: str | None = Field(None, description="profile name; defaults to the configured one")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"task": "close the box", "image_url": "https://example.com/scene.jpg"},
                {
                    "task": "close the box",
                    "steps": ["hold the box steady", "fold the left flap", "fold the right flap"],
                },
            ]
        }
    }


class PlanCreatedResponse(BaseModel):
    run_id: str
    status: str = "queued"
    mode: str
    links: dict[str, str]


class RunSummary(BaseModel):
    run_id: str
    status: str
    stage: str
    task: str
    mode: str
    elapsed: float
    error: dict[str, Any] | None = None


class RunListResponse(BaseModel):
    runs: list[RunSummary]


class PlanPendingResponse(BaseModel):
    run_id: str
    status: str
    stage: str
    elapsed: float


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    embodiment: str
    device: str
    gpu: dict[str, Any] | None = None
    models: dict[str, Any]
    output_dir: str
    warmup: dict[str, Any]


class WarmupResponse(BaseModel):
    status: str
    log: list[str] = Field(default_factory=list)
    error: str | None = None
