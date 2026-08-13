"""Embodiment profiles - what robots this service can plan for."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ...embodiment.registry import get_profile, list_profiles

router = APIRouter()


@router.get("", summary="List available embodiment profiles")
def list_all() -> dict[str, Any]:
    return {"embodiments": list_profiles()}


@router.get("/{name}", summary="Full profile: actors, tools, skills and doctrine")
def show(name: str) -> dict[str, Any]:
    return get_profile(name).summary()
