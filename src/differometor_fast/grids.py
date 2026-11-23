"""Frequency grids: dfbench's default broadband grid and the GraviTune dataset's bands.

Grid ids:

* ``"dfbench:broadband"``: ``jnp.logspace(log10 20, log10 5000, 50)``, the grid every
  dfbench ``UIFOProblem`` uses (the backend's original verified configuration).
* ``"gravitune:<range>"``: the 26 ``/experiment_data/frequency_values`` grids of the
  GraviTune dataset (Klimesch & Krenn), e.g. ``"gravitune:4_8"``, ``"gravitune:cosmology"``,
  ``"gravitune:continuous_3"``.  Each is ``float32(logspace(lo, hi, 50))`` as stored in
  the dataset; provenance is in ``data/gravitune_grids.json``.

``GridUIFOProblem(frequency_grid=..., size=3, topology_seed=...)`` is a dfbench
``UIFOProblem`` built on one of these grids.  dfbench fixes the grid to the broadband
logspace inside ``OpticalSetupProblem.__init__``; the subclass replaces it right after that
call, before ``UIFOProblem.__init__`` computes the Voyager targets and the build arrays,
so everything downstream (targets, build arrays, objective) uses the chosen grid.  No
dfbench or differometor code is patched.
"""

from __future__ import annotations

import contextlib
import functools
import json
import pathlib

import numpy as np

DEFAULT_GRID = "dfbench:broadband"
_DATA = pathlib.Path(__file__).with_name("data") / "gravitune_grids.json"


@functools.lru_cache(maxsize=None)
def _gravitune():
    return json.loads(_DATA.read_text())


def gravitune_provenance():
    """Source repository, commit and files the GraviTune grids were read from."""
    d = _gravitune()
    return dict(source=d["source"], note=d["note"])


def grid_ids():
    """All known grid ids, the dfbench default first."""
    return [DEFAULT_GRID] + [f"gravitune:{k}" for k in _gravitune()["grids"]]


def frequency_grid(grid_id):
    """The float64 frequency values (Hz) of ``grid_id``."""
    if grid_id == DEFAULT_GRID:
        import jax.numpy as jnp

        return np.asarray(jnp.logspace(jnp.log10(20), jnp.log10(5000), 50))
    prefix, _, name = grid_id.partition(":")
    grids = _gravitune()["grids"]
    if prefix != "gravitune" or name not in grids:
        raise KeyError(f"unknown frequency grid {grid_id!r}; known: {grid_ids()}")
    return np.asarray(grids[name]["values"], dtype=np.float64)


_grid_values = frequency_grid  # the name is shadowed by GridUIFOProblem's argument


def identify_grid(frequencies):
    """The id of the known grid that equals ``frequencies`` bit for bit, else None."""
    f = np.ravel(np.asarray(frequencies, dtype=np.float64))
    for gid in grid_ids():
        g = frequency_grid(gid)
        if g.shape == f.shape and np.array_equal(g, f):
            return gid
    return None


@functools.lru_cache(maxsize=None)
def _grid_problem_class():
    import jax.numpy as jnp
    from dfbench.problems.base_problem import OpticalSetupProblem
    from dfbench.problems.uifo.uifo_problem import UIFOProblem

    try:
        from dfbench.core.problem import register_problem
    except ImportError:  # pragma: no cover

        def register_problem(cls):
            return cls

    class _GridBase(OpticalSetupProblem):
        # MRO: GridUIFOProblem -> UIFOProblem -> _GridBase -> OpticalSetupProblem, so
        # UIFOProblem.__init__'s super().__init__(...) lands here.
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._frequencies = jnp.asarray(_grid_values(self._frequency_grid))

    @register_problem
    class GridUIFOProblem(UIFOProblem, _GridBase):
        """``UIFOProblem`` on a named frequency grid (see ``differometor_fast.grids``)."""

        def __init__(self, frequency_grid=DEFAULT_GRID, n_frequencies=None, **kwargs):
            n = len(_grid_values(frequency_grid))
            if n_frequencies not in (None, n):
                raise ValueError(f"grid {frequency_grid!r} has {n} frequencies, got n_frequencies={n_frequencies}")
            self._frequency_grid = frequency_grid
            super().__init__(n_frequencies=n, **kwargs)

        @property
        def frequency_grid(self):
            return self._frequency_grid

        def structure_info(self):
            return dict(super().structure_info(), frequency_grid=self._frequency_grid)

        def to_spec(self):
            spec = super().to_spec()
            spec["type"] = "GridUIFOProblem"
            spec["frequency_grid"] = self._frequency_grid
            return spec

    return GridUIFOProblem


def __getattr__(name):
    if name == "GridUIFOProblem":
        return _grid_problem_class()
    raise AttributeError(name)


@contextlib.contextmanager
def _fast_build():
    """Within the block dfbench's ``UIFOProblem`` builds with this package's ``run_build_step``
    (NumPy) and simulates its Voyager reference with ``run_setups`` (host route)."""
    import dfbench.problems.uifo.uifo_problem as up

    from . import dropin

    saved = up.run_build_step, up.run_setups
    up.run_build_step, up.run_setups = dropin.run_build_step, dropin.run_setups
    try:
        yield
    finally:
        up.run_build_step, up.run_setups = saved


@contextlib.contextmanager
def _physics(mode):
    from . import _profile

    saved = _profile.physics()
    _profile.configure(physics=mode)
    try:
        yield
    finally:
        _profile.configure(physics=saved)


def make_uifo_problem(frequency_grid=DEFAULT_GRID, *, reference_cache=None, fast_build=False, physics=None, **kwargs):
    """A dfbench ``UIFOProblem`` on ``frequency_grid``; the plain ``UIFOProblem`` for the
    dfbench default grid (so the default path is unchanged).

    reference_cache: reuse dfbench's Voyager reference simulation, which depends only on
    the grid (``_cache.reusing_reference``): ``True`` (in process and in the default cache
    directory), a directory, or ``"memory"`` (in process only).  Default: off, unless
    ``enable_startup_caches()`` was called.  Bitwise identical either way.

    fast_build: construct the problem with this package's NumPy build and host route instead
    of differometor's eager JAX build and reference simulation (about 8 s of a 9 s
    construction on a laptop). The build arrays are equal; the Voyager target sensitivities,
    and with them the objective, agree with dfbench's to about 1e-12 relative instead of
    bit for bit, so it is opt-in. The reference cache is not used with it.

    physics: ``"upstream"`` or ``"finesse"`` for this problem (``None``: the configured one,
    see ``configure(physics=...)``). ``"finesse"`` builds the UIFO and the Voyager reference
    with Finesse's physics (``differometor_fast.physics``); that needs this package's build,
    so it implies ``fast_build``."""
    from contextlib import nullcontext

    from . import _profile
    from ._cache import default_reference_cache, reusing_reference

    physics = _profile.physics() if physics is None else physics
    rc = default_reference_cache() if reference_cache is None else reference_cache
    if fast_build or physics == "finesse":
        ctx = _fast_build()
    else:
        ctx = reusing_reference(None if rc == "memory" else rc) if rc else nullcontext()
    with ctx, _physics(physics):
        if frequency_grid == DEFAULT_GRID:
            from dfbench.problems.uifo.uifo_problem import UIFOProblem

            return UIFOProblem(**kwargs)
        return _grid_problem_class()(frequency_grid=frequency_grid, **kwargs)
