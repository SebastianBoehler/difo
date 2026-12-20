"""Metal optical solves and optional dfbench optimization helpers."""

__all__ = ["Precise", "Screen"]


def __getattr__(name):
    if name == "Precise":
        from .precise import Precise

        return Precise
    if name == "Screen":
        from .screen import Screen

        return Screen
    raise AttributeError(name)
