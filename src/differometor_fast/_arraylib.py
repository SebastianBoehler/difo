"""``jax.numpy`` for the model modules, which must import without JAX.

The setups, the component functions, the builder and the utilities (``setups``,
``components``, ``build``, ``utils``) only need array functions. They import ``jnp`` from
here: NumPy (``numpy_or_jax``) while JAX is not imported in this process, ``jax.numpy`` from then on. When
the package loads JAX, ``on_jax()`` rebinds their ``jnp`` to the real ``jax.numpy``.
"""

from __future__ import annotations

import importlib
import sys

import numpy as np

_MODULES = ("components", "setups", "build", "utils")


class _NumpyOrJax:
    """``jax.numpy`` for code that may run before JAX is imported."""

    __name__ = "jax.numpy"

    def __getattr__(self, name):
        jnp = sys.modules.get("jax.numpy")
        if jnp is not None and hasattr(jnp, "ndarray"):  # fully imported
            on_jax()  # someone imported JAX: hand the modules the real jax.numpy
            return getattr(jnp, name)
        value = getattr(np, name)
        if not callable(value) or isinstance(value, type):
            return value

        def function(*args, **kwargs):
            # A reference taken before JAX was imported (a linking function such as
            # ``jnp.sqrt`` stored in a Setup) follows JAX once it is there.
            module = sys.modules.get("jax.numpy")
            return getattr(np if module is None else module, name)(*args, **kwargs)

        function.__name__ = function.__qualname__ = name
        function.__numpy__ = value
        self.__dict__[name] = function
        return function

    def __repr__(self):
        return "<jax.numpy, NumPy until JAX is imported>"


numpy_or_jax = _NumpyOrJax()


def __getattr__(name):
    # ``from ._arraylib import jnp``: the real jax.numpy when JAX is already imported.
    if name == "jnp":
        module = sys.modules.get("jax.numpy")
        return module if module is not None and hasattr(module, "ndarray") else numpy_or_jax
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def on_jax():
    """JAX is loaded: the model modules use the real ``jax.numpy`` from now on."""
    jnp = sys.modules.get("jax.numpy") or importlib.import_module("jax.numpy")
    for name in _MODULES:
        module = sys.modules.get(f"{__package__}.{name}")
        if module is not None and module.__dict__.get("jnp") is numpy_or_jax:
            module.jnp = jnp
