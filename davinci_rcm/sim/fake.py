"""Reserved for offline simulation fixtures."""

from .backend import SimBackend


class FakeBackend(SimBackend):
    """Abstract placeholder for a deterministic test adapter."""
