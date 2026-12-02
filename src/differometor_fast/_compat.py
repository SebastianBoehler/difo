"""Running next to the differometor package (dfbench imports it).

This package has its own copy of differometor's builder, so the two would keep separate
registries of linking functions (``build.LINKING_FUNCTIONS``), while build arrays hold indices
into the registry of the builder that made them. Both packages therefore use one list:

* ``install()`` (called when this package is imported) shares the list at once if
  ``differometor.build`` is already imported, and otherwise the moment it is imported;
* ``Registry``, this package's list, checks again on every read and append.

Arrays from either builder then mean the same on every engine. The component function tables
(``components.FUNCTIONS``) have the same order and need nothing.
"""

from __future__ import annotations

import importlib.abc
import sys
import warnings

_THEIRS = "differometor.build"
_IDENTITY = (lambda x: x).__code__.co_code


def _placeholder(function) -> bool:
    """The builder's ``lambda x: x`` for a setup without linked parameters."""
    return getattr(getattr(function, "__code__", None), "co_code", None) == _IDENTITY


class Registry(list):
    """The linking functions. Every read or append first shares the list with an imported
    differometor package (``share``)."""

    __slots__ = ()

    def __len__(self):
        share(self)
        return list.__len__(self)

    def __iter__(self):
        share(self)
        return list.__iter__(self)

    def __getitem__(self, index):
        share(self)
        return list.__getitem__(self, index)

    def append(self, function):
        share(self)
        list.append(self, function)


def share(ours=None) -> None:
    """Use one linking-function registry with the differometor package, if it is imported."""
    theirs_module = sys.modules.get(_THEIRS)
    if theirs_module is None:
        return
    if ours is None:
        from .build import LINKING_FUNCTIONS as ours
    theirs = theirs_module.__dict__.get("LINKING_FUNCTIONS")
    if theirs is None or theirs is ours:
        return
    mine = list.__len__(ours)
    if not mine:
        list.extend(ours, theirs)  # their indices stay valid
    elif theirs and not (all(_placeholder(f) for f in theirs) and _placeholder(list.__getitem__(ours, 0))):
        # Arrays of a setup without linked parameters use entry 0, the builder's identity.
        warnings.warn(
            "differometor_fast and the differometor package each built setups with linked parameters "
            "before they were used together; rebuild the setups that differometor built (their linking "
            "functions are numbered differently here).",
            stacklevel=3,
        )
    theirs_module.LINKING_FUNCTIONS = ours
    simulate = sys.modules.get("differometor.simulate")
    if simulate is not None and "LINKING_FUNCTIONS" in simulate.__dict__:
        simulate.LINKING_FUNCTIONS = ours


class _Loader(importlib.abc.Loader):
    """The loader of ``differometor.build``, sharing the registry once the module has run."""

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        share()

    def __getattr__(self, name):  # get_source, get_filename, ...
        return getattr(self._loader, name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _THEIRS:
            return None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            spec = None if finder is self or find is None else find(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


def install() -> None:
    """Share the registry with the differometor package now or when it is imported."""
    if _THEIRS in sys.modules:
        share()
    elif not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
