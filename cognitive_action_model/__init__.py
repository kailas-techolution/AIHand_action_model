"""Cognitive Action Model - grounded action planning for multi-manipulator robots.

Turns a natural-language task plus a scene image into an executable action plan:
what happens, which mechanism does it, with which tool, in what order, and where
exactly on the object each contact lands.

The robot is supplied as a profile, so the system is not tied to any one machine.
"""

from .version import __version__

__all__ = ["__version__"]
