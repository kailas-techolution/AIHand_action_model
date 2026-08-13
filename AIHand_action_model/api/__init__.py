"""HTTP surface. Every capability of the service is reachable here."""

from .app import create_app

__all__ = ["create_app"]
