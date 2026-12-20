"""Deferred JAX: the package imports without JAX, which loads on the first use of a JAX path.

``jax``, ``jnp`` and ``lax`` are stand-ins for the modules; ``vmap`` and ``triangular_solve``
for the functions. Attribute access (or a call) imports the real module. ``ready()`` runs once
when JAX is first needed: it enables ``jax_enable_x64`` (as importing the package always did)
and applies a startup profile that was selected before JAX was loaded.
"""

from __future__ import annotations

import importlib
import sys

_READY = False


def ready() -> None:
    """Import JAX and apply the package's JAX settings (idempotent)."""
    global _READY
    if _READY:
        return
    try:
        import jax
    except ModuleNotFoundError as exc:
        if exc.name != "jax":
            raise
        raise ModuleNotFoundError(
            'This operation needs JAX. Install it with pip install "difo[jax]".', name="jax"
        ) from exc

    jax.config.update("jax_enable_x64", True)
    from . import _arraylib

    _arraylib.on_jax()
    _READY = True
    from . import _profile

    if _profile.device() in ("cpu", "metal"):
        jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])


def loaded() -> bool:
    """Whether JAX has been imported in this process (by anyone)."""
    return "jax" in sys.modules


def _load(name):
    if not _READY:
        ready()
    module = sys.modules.get(name)
    return module if module is not None else importlib.import_module(name)


class Module:
    """Stand-in for a module that is imported on first attribute access."""

    def __init__(self, name):
        self.__dict__["_lazy_name"] = name

    def __getattr__(self, attr):
        name = self.__dict__["_lazy_name"]
        if attr.startswith("__") and attr.endswith("__") and name not in sys.modules:
            raise AttributeError(attr)  # introspection (copy, inspect, pickle) must not import JAX
        return getattr(_load(name), attr)

    def __repr__(self):
        return f"<lazy module {self.__dict__['_lazy_name']!r}>"


class Function:
    """Stand-in for ``module.name``, resolved on each call."""

    def __init__(self, module, name):
        self._module, self._name = module, name

    def __call__(self, *args, **kwargs):
        return getattr(_load(self._module), self._name)(*args, **kwargs)

    def __repr__(self):
        return f"<lazy function {self._module}.{self._name}>"


jax = Module("jax")
jnp = Module("jax.numpy")
lax = Module("jax.lax")
vmap = Function("jax", "vmap")
triangular_solve = Function("jax.lax.linalg", "triangular_solve")


def is_tracer(value) -> bool:
    """``isinstance(value, jax.core.Tracer)`` without importing JAX."""
    module = sys.modules.get("jax")
    return module is not None and isinstance(value, module.core.Tracer)


def any_tracer(values) -> bool:
    module = sys.modules.get("jax")
    if module is None:
        return False
    tracer = module.core.Tracer
    return any(isinstance(leaf, tracer) for leaf in module.tree.leaves(values))


def as_arrays(tree):
    """NumPy arrays as JAX arrays when JAX is loaded (differometor returns JAX arrays);
    unchanged otherwise, so a process that never imports JAX stays free of it."""
    module = sys.modules.get("jax")
    if module is None:
        return tree
    import numpy as np

    ready()
    return module.tree.map(lambda v: module.numpy.asarray(v) if isinstance(v, np.ndarray) else v, tree)
