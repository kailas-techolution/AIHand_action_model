"""The one place every URL is declared.

Endpoint modules expose a bare router; prefixes and tags live here so the whole URL map
can be read at a glance.
"""

from __future__ import annotations

from fastapi import APIRouter

from .routes import embodiments, health, models, plans

api_router = APIRouter()
api_router.include_router(health.router, prefix="/health", tags=["service"])
api_router.include_router(embodiments.router, prefix="/embodiments", tags=["embodiments"])
api_router.include_router(models.router, prefix="/models", tags=["models"])
api_router.include_router(plans.router, prefix="/plans", tags=["plans"])
