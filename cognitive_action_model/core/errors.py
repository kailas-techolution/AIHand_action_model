"""Error taxonomy.

Every failure raised by the service is a :class:`CamError`, so the API layer can map
it to a status code and a stable ``code`` string without guessing from the message.
"""

from __future__ import annotations

from typing import Any


class CamError(Exception):
    """Base class. ``code`` is stable and safe for clients to branch on."""

    code = "cam_error"
    status_code = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ConfigurationError(CamError):
    """Settings or profile are wrong - the service cannot serve requests."""

    code = "configuration_error"
    status_code = 500


class ProfileNotFoundError(ConfigurationError):
    code = "profile_not_found"
    status_code = 404


class InvalidRequestError(CamError):
    """The caller sent something unusable."""

    code = "invalid_request"
    status_code = 400


class ImageSourceError(InvalidRequestError):
    """The image could not be read, fetched or decoded."""

    code = "image_source_error"
    status_code = 400


class ModelUnavailableError(CamError):
    """A model could not be loaded (missing weights, no VRAM, no network)."""

    code = "model_unavailable"
    status_code = 503


class ReasoningError(CamError):
    """The vision-language model produced nothing usable."""

    code = "reasoning_failed"
    status_code = 502


class PerceptionError(CamError):
    """Detection or segmentation failed outright."""

    code = "perception_failed"
    status_code = 502


class RunNotFoundError(CamError):
    code = "run_not_found"
    status_code = 404


class RunNotFinishedError(CamError):
    """The run exists but is still executing - clients should poll again."""

    code = "run_in_progress"
    status_code = 202
