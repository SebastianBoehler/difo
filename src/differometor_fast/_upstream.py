"""differometor's builder modules without importing JAX.

``import differometor`` imports JAX (and Plotly) in its package initializer, although the
setups, the builder and the component functions only need array functions. ``ensure()`` makes
``differometor.components``, ``differometor.setups`` and ``differometor.build`` importable in
a process that has not imported JAX:

* ``differometor`` is registered as a package whose initializer runs on the first access to
  one of its attributes (``differometor.run``, ``from differometor import Setup``). Its
  submodules import as usual, so there is one copy of every module, under its own name.
* The three modules are executed with ``jax.numpy`` resolved to ``numpy_or_jax``: NumPy while
  JAX is not imported, ``jax.numpy`` from then on. When this package loads JAX, the modules'
  ``jnp`` is rebound to the real ``jax.numpy``.

If differometor or JAX is already imported, or ``DIFFEROMETOR_FAST_LAZY=0``, nothing is
changed and the modules import normally. Any failure also falls back to the normal import.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import os
import sys
import types

import numpy as np

_MODULES = ("components", "setups", "build")
_STATE = {"deferred": False, "pending": None}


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


def _importer(real):
    def import_(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name == "jax.numpy" and "jax" not in sys.modules:
            # ``import jax.numpy as jnp`` is IMPORT_NAME with no fromlist, then IMPORT_FROM
            # numpy: hand back an object whose ``numpy`` is the stand-in.
            return numpy_or_jax if fromlist else types.SimpleNamespace(numpy=numpy_or_jax)
        return real(name, globals, locals, fromlist, level)

    return import_


def _finish(package):
    """Run differometor's own package initializer (imports JAX), once."""
    if not _STATE["deferred"]:
        return
    _STATE["deferred"] = False
    hook = package.__dict__.pop("__getattr__", None)
    from . import _lazy

    try:
        _lazy.ready()
        package.__spec__.loader.exec_module(package)
    except BaseException:
        _STATE["deferred"] = True  # e.g. a missing dependency: the next access tries again
        package.__dict__["__getattr__"] = hook
        raise


def on_jax():
    """JAX is loaded: the builder modules use the real ``jax.numpy`` from now on."""
    jnp = sys.modules.get("jax.numpy") or importlib.import_module("jax.numpy")
    for name in _MODULES:
        module = sys.modules.get(f"differometor.{name}")
        if module is not None and module.__dict__.get("jnp") is numpy_or_jax:
            module.jnp = jnp


def deferred() -> bool:
    """Whether differometor's package initializer is still pending."""
    return _STATE["deferred"]


def package():
    """The fully initialized ``differometor`` package (imports JAX if it was deferred)."""
    module = sys.modules.get("differometor")
    if module is None:
        return importlib.import_module("differometor")
    _finish(module)
    return module


def ensure() -> None:
    """Make differometor's builder modules importable without JAX, if nothing loaded them yet."""
    if "differometor" in sys.modules or "jax" in sys.modules or _STATE["pending"] is not None:
        return
    _STATE["pending"] = False
    if os.environ.get("DIFFEROMETOR_FAST_LAZY", "1") == "0":
        return
    spec = importlib.util.find_spec("differometor")
    if spec is None or not spec.submodule_search_locations or spec.loader is None:
        return
    package = importlib.util.module_from_spec(spec)

    def __getattr__(name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        _finish(package)
        try:
            return package.__dict__[name]
        except KeyError:
            raise AttributeError(f"module 'differometor' has no attribute {name!r}") from None

    package.__getattr__ = __getattr__
    hooked = dict(vars(builtins))
    hooked["__import__"] = _importer(builtins.__import__)
    loaded = []
    sys.modules["differometor"] = package
    _STATE["deferred"] = True
    try:
        for name in _MODULES:
            full = f"differometor.{name}"
            sub = importlib.util.find_spec(full)
            module = importlib.util.module_from_spec(sub)
            module.__dict__["__builtins__"] = hooked
            sys.modules[full] = module
            loaded.append(full)
            sub.loader.exec_module(module)
            module.__dict__["__builtins__"] = builtins
            setattr(package, name, module)
        if "jax" in sys.modules:
            raise ImportError("differometor's builder modules imported JAX")
    except Exception:  # noqa: BLE001  (an unexpected differometor: import it normally)
        for full in loaded:
            sys.modules.pop(full, None)
        sys.modules.pop("differometor", None)
        _STATE["deferred"] = False
