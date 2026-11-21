"""Install the fast engine into a START Hack Munich 2026 ("Faster Physics") checkout.

    python scripts/challenge_patch.py /path/to/start-hack-munich-2026

The challenge's ``benchmark.py`` runs ``jax.jit(f).lower(parameters, arrays)`` with the
``run_build_step`` arrays as jit *arguments*, so they arrive traced and the fast engine
(which builds its sparse plans from the index arrays) cannot see them.  The patch:

* vendors the engine modules into ``differometor/fast/`` (no extra dependency);
* makes ``run_build_step`` wrap every built array in ``BuildArray``, a pytree with no leaves:
  under jit the setup arrays stay concrete compile-time data, exactly as when they are
  closed over; only ``optimized_parameters`` is traced and differentiated;
* routes ``differometor.simulate`` (and ``run``/``run_simulation_step``) through the fast
  engine whenever the build arrays are concrete, and through the original solver
  (``reference_simulate``) otherwise;
* runs ``build`` in NumPy (``build.py`` and, while building, the component functions use
  ``numpy`` for ``jnp``): the build is concrete work, and eager JAX compiled ~60 one-op
  programs for it (~0.6 s);
* imports the plotting module (plotly) on first use of ``visualize_setup`` only;
* lets ``standardize_output`` stack array outputs, so the engine calls each component
  function once on whole input columns instead of tracing it under ``vmap(vmap(...))``;
* computes ``incidence_angle_right`` = cos(arcsin(s)) as sqrt((1 - s)(1 + s)), the same
  function on the principal branches without XLA's large complex-arcsin expansion
  (~100 fewer kernels in the forward program);
* sets the engine's compile-time-oriented defaults (``differometor/fast/config.py``):
  sparse LU level loop on the host, ``--xla_backend_optimization_level=0``,
  ``--xla_cpu_use_fusion_emitters=false``.

``DIFFEROMETOR_FAST=0`` in the environment restores the original solver.  The patch is
idempotent on an unmodified checkout and refuses to patch a modified one.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil

ENGINE = ("_engine.py", "_entries.py", "_indexing.py", "_linalg.py", "_schur.py", "_shared.py", "_sparselu.py")
UPSTREAM = {  # differometor files at the challenge's baseline commit
    "simulate.py": "a67c5fb0f08764037aa49ecd35bf340afc1634450db0136b20ed042a0c3a5ab9",
    "__init__.py": "505d559d5a17409680a91f555882edf23f78cbb7c98ee28845018fa9bfeba7e7",
    "build.py": "f1fdff78515500f5912907537dbedecf30c3915fa949b820bf2ad81b4c062771",
    "components.py": "2e857e19d468d94b46594f71a76221d9d8b677bad05f6cf03b9e57b0e1613593",
}

FAST_INIT = '''"""differometor-fast engine (vendored): exact sparse Schur / LU solver for ``simulate``.

See ``differometor.simulate.simulate`` and ``config.py``.  Source:
https://github.com/SebastianBoehler/differometor-fast
"""
'''

CONFIG = '''"""Engine options of the patched ``differometor.simulate`` (read once, at first use).

Environment overrides: ``DIFFEROMETOR_FAST=0`` (original solver), ``DIFFEROMETOR_FAST_OPTS``
(comma-separated ``key=value``: kind, carrier_refine, core_refine, level_mode).
"""

import os

ENABLED = os.environ.get("DIFFEROMETOR_FAST", "1") != "0"
OPTIONS = dict(kind="root", carrier_refine=3, core_refine=2, level_mode="host", direct_entries=1)
for _item in filter(None, os.environ.get("DIFFEROMETOR_FAST_OPTS", "").split(",")):
    _key, _value = _item.split("=")
    OPTIONS[_key] = _value if _key in ("kind", "level_mode") else int(_value)

# XLA:CPU compiles every fusion as its own LLVM module.  The legacy elemental emitters
# (``use_fusion_emitters=false``) emit those modules ~2x faster than the MLIR fusion
# emitters, and -O0 halves LLVM's share; the hot loops (sparse LU levels) run in NumPy,
# unaffected.  Only effective when set before the CPU backend starts (``import
# differometor`` before the first computation).
XLA_FLAGS = "--xla_backend_optimization_level=0 --xla_cpu_use_fusion_emitters=false"
'''

INIT_PATCH = '''
# differometor-fast: compile-time XLA flags, before the CPU backend initialises.
import os as _os

from differometor.fast import config as _fast_config

if _fast_config.ENABLED:  # flags the user set explicitly win
    _flags = _os.environ.get("XLA_FLAGS", "")
    for _flag in _fast_config.XLA_FLAGS.split():
        if _flag.split("=")[0] not in _flags:
            _flags = (_flags + " " + _flag).strip()
    _os.environ["XLA_FLAGS"] = _flags
if _fast_config.ENABLED and _fast_config.OPTIONS["level_mode"] == "host":
    # The host level loop is a Python callback inside the executable.  With asynchronous CPU
    # dispatch on a single core, tracing or compiling the next program while it runs can
    # deadlock (the callback waits for the GIL, the main thread for XLA's one worker).
    import jax as _jax

    _jax.config.update("jax_cpu_enable_async_dispatch", False)
'''

LAZY_PLOT = '''

def __getattr__(name):  # differometor-fast: plotly is imported on first use only
    if name == "visualize_setup":
        from differometor.plot import visualize_setup

        return visualize_setup
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
'''

STANDARDIZE_OLD = """    output_length = len(output)
    if output_length < 4:
        output.extend([0] * (4 - output_length))
    return jnp.array(output, dtype=jnp.complex128)
"""

STANDARDIZE_NEW = """    output_length = len(output)
    if output_length < 4:
        output.extend([0] * (4 - output_length))
    # differometor-fast: also stacks equally shaped array outputs (scalars: unchanged).
    return jnp.stack(jnp.broadcast_arrays(*[jnp.asarray(o, dtype=jnp.complex128) for o in output]))
"""

ARCSIN_PATCH = '''    # differometor-fast: cos(arcsin(s)) = sqrt((1 - s)(1 + s)) on the principal branches.
    sine = refractive_index_left / refractive_index_right * jnp.sin(jnp.radians(alpha))
    return jnp.sqrt((1 - sine) * (1 + sine))
'''

SIMULATE_PATCH = '''

# --------------------------------------------------------------------------- differometor-fast
import hashlib as _hashlib
import inspect as _inspect

import numpy as _np


@jax.tree_util.register_pytree_node_class
class BuildArray:
    """A built setup array that stays concrete under jit: a pytree with no leaves.

    ``run_build_step`` returns these, so the setup structure (index arrays, static matrices)
    is compile-time data even when the arrays dict is passed as a jit argument, exactly as
    when it is closed over.  Only ``optimized_parameters`` is traced.  Array-like: NumPy and
    jax.numpy accept it, and ``.value`` is the NumPy array."""

    __slots__ = ("value", "_key")

    def __init__(self, value):
        self.value = _np.asarray(value)
        self.value.setflags(write=False)
        v = _np.ascontiguousarray(self.value)
        self._key = (v.shape, v.dtype.str, _hashlib.sha256(v.tobytes()).digest())

    @classmethod
    def wrap(cls, value):
        return value if value is None or isinstance(value, cls) else cls(value)

    def tree_flatten(self):
        return (), self

    @classmethod
    def tree_unflatten(cls, aux, children):
        return aux

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, BuildArray) and self._key == other._key

    def __array__(self, dtype=None, copy=None):
        return self.value if dtype is None else self.value.astype(dtype)

    def __jax_array__(self):
        return jnp.asarray(self.value)

    shape = property(lambda self: self.value.shape)
    dtype = property(lambda self: self.value.dtype)
    ndim = property(lambda self: self.value.ndim)

    def __len__(self):
        return len(self.value)

    def __getitem__(self, index):
        return jnp.asarray(self.value)[index]

    def __repr__(self):
        return f"BuildArray(shape={self.value.shape}, dtype={self.value.dtype})"


_SIGNATURE = _inspect.signature(reference_simulate)


class _numpy_components:
    """While building: the component functions compute in NumPy (build-time values are
    concrete; eager jax.numpy would compile one program per operation and shape)."""

    def __enter__(self):
        import differometor.components as components

        self.module, self.saved = components, components.jnp
        components.jnp = _np

    def __exit__(self, *exc):
        self.module.jnp = self.saved
        return False


def _concrete(value):
    if isinstance(value, (BuildArray, _np.ndarray)) or value is None:
        return True
    return isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer)


def simulate(*args, **kwargs):
    """``reference_simulate``, solved by the differometor-fast engine when the build arrays
    are concrete (as returned by ``run_build_step``, also when passed through jit).

    Same arguments and outputs: ``(carrier.T, signal.T, noise)``."""
    from differometor.fast import config

    arrays = dict(_SIGNATURE.bind(*args, **kwargs).arguments)
    x = arrays.pop("optimized_parameters")
    if not (config.ENABLED and all(_concrete(v) for v in arrays.values())):
        unwrapped = {k: (jnp.asarray(v.value) if isinstance(v, BuildArray) else v) for k, v in arrays.items()}
        return reference_simulate(optimized_parameters=x, **unwrapped)
    from differometor.fast import _engine, _entries, _sparselu

    _entries.set_direct_entries(config.OPTIONS["direct_entries"])
    o = config.OPTIONS
    arrays = {k: (v.value if isinstance(v, BuildArray) else _np.asarray(v)) for k, v in arrays.items()}
    with _sparselu.level_mode_as(o["level_mode"]):
        return _engine.simulate_arrays(arrays, x, o["kind"], o["carrier_refine"], o["core_refine"])
'''


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout", type=pathlib.Path)
    args = parser.parse_args()
    package = args.checkout.resolve() / "differometor"
    source = pathlib.Path(__file__).resolve().parents[1] / "src" / "differometor_fast"
    for name, digest in UPSTREAM.items():
        if sha256(package / name) != digest:
            parser.error(f"{package / name} is not the challenge's unmodified file")

    fast = package / "fast"
    fast.mkdir(exist_ok=True)
    for name in ENGINE:
        shutil.copyfile(source / name, fast / name)
    (fast / "__init__.py").write_text(FAST_INIT)
    (fast / "config.py").write_text(CONFIG)

    init = package / "__init__.py"
    init_text = init.read_text()
    old = "from differometor.plot import visualize_setup\n"
    if init_text.count(old) != 1:
        parser.error("unexpected __init__.py")
    init_text = init_text.replace(old, "") + LAZY_PLOT
    init.write_text(INIT_PATCH.lstrip() + "\n" + init_text)

    comp = package / "components.py"
    comp_text = comp.read_text()
    old = (
        "    return jnp.cos(\n"
        "        jnp.arcsin(refractive_index_left / refractive_index_right * jnp.sin(jnp.radians(alpha)))\n"
        "    )\n"
    )
    if comp_text.count(old) != 1:
        parser.error("unexpected components.py")
    if comp_text.count(STANDARDIZE_OLD) != 1:
        parser.error("unexpected components.py (standardize_output)")
    comp.write_text(comp_text.replace(old, ARCSIN_PATCH).replace(STANDARDIZE_OLD, STANDARDIZE_NEW))

    sim = package / "simulate.py"
    text = sim.read_text()
    build = package / "build.py"
    build_text = build.read_text()
    old = "import jax.numpy as jnp\n"
    if build_text.count(old) != 1:
        parser.error("unexpected build.py")
    build.write_text(build_text.replace(old, "import numpy as jnp  # differometor-fast: the build is concrete NumPy work\n"))

    replacements = [
        ("def simulate(\n", "def reference_simulate(\n"),
        (
            "    instructions, matrices, metadata = build(setup)\n",
            "    if changing_values is not None:\n"
            "        changing_values = _np.asarray(changing_values)\n"
            "    with _numpy_components():\n"
            "        instructions, matrices, metadata = build(setup)\n",
        ),
        ("    arg_count = simulate.__code__", "    arg_count = reference_simulate.__code__"),
        ("    arg_names = simulate.__code__", "    arg_names = reference_simulate.__code__"),
        (
            "    simulation_arrays = {arg_names[i]: array for i, array in enumerate(all_arrays)}\n",
            "    simulation_arrays = {arg_names[i]: BuildArray.wrap(array) for i, array in enumerate(all_arrays)}\n",
        ),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            parser.error(f"unexpected simulate.py: {old.strip()!r}")
        text = text.replace(old, new)
    sim.write_text(text + SIMULATE_PATCH)
    print(f"patched {package}")


if __name__ == "__main__":
    main()
