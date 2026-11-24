"""``jit_objective_vmaps``: compile a dfbench Objective's batched methods as ``jit(vmap(f))``."""

from __future__ import annotations

from ._lazy import jax

_VMAP_ATTRS = (
    "_vmap_func",
    "_vmap_value_and_grad_func",
    "_vmap_grad_func",
    "_vmap_hessian_func",
    "_vmap_value_grad_and_hessian_func",
    "_vmap_func_aux",
    "_vmap_value_and_grad_aux_func",
)


def jit_objective_vmaps(obj):
    """Compile a dfbench ``Objective``'s batched methods as ``jit(vmap(f))``.

    dfbench binds them as ``vmap(jit(f))``. Called eagerly, that re-batches the whole
    jaxpr in Python on every call, which costs ~16 ms at batch 1 and ~23 ms at batch 2 for
    the UIFO objective on CPU (``scripts/bench_round3.py --stages wrapper``). Wrapping the
    same functions in ``jax.jit`` moves that work to compile time. The math, logging,
    histories and the Objective's class are unchanged. The wrapping is re-applied whenever
    dfbench rebinds its functions (``set_space_mode``, ``set_penalty_fn``, loading run
    data). Each batch size still compiles once; warm it up before ``start_logging``.
    Returns ``obj``.
    """
    bind = type(obj)._bind_evaluation_functions

    def rebind():
        bind(obj)
        for name in _VMAP_ATTRS:
            f = getattr(obj, name, None)
            if f is not None:
                setattr(obj, name, jax.jit(f))

    obj._bind_evaluation_functions = rebind  # instance attribute shadows the method
    rebind()
    obj._fast_jit_vmaps = True
    return obj
