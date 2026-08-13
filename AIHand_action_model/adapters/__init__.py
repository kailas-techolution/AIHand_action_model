"""Output adapters, registered on import."""

from .aihand import AIHandAdapter
from .base import OutputAdapter, available, get_adapter, register
from .generic import GenericAdapter

register(GenericAdapter())
register(AIHandAdapter())

__all__ = ["AIHandAdapter", "GenericAdapter", "OutputAdapter", "available", "get_adapter", "register"]
