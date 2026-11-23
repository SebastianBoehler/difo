"""JAX callbacks for fused solves, with a transpose for first-order reverse mode."""

from functools import partial

import jax
import numpy as np
from differometor.build import LINKING_FUNCTIONS
from jax import lax
from jax import numpy as jnp
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

_tangent = Primitive("fused_tangent")
_tangent.multiple_results = True


def _mapped(fn, batch_ndim):
    for _ in range(batch_ndim):
        fn = jax.vmap(fn)
    return fn


def _evaluate(x, dx, *, rules, batch_ndim):
    return _mapped(rules.jvp, batch_ndim)(x, dx)


def _abstract(x, dx, *, rules, batch_ndim):
    return tuple(x.update(shape=x.shape[:batch_ndim] + spec.shape, dtype=spec.dtype) for spec in rules.specs)


def _batch(args, axes, *, rules, batch_ndim):
    size = next(arg.shape[axis] for arg, axis in zip(args, axes) if axis is not None)
    args = [batching.bdim_at_front(arg, axis, size) for arg, axis in zip(args, axes)]
    return _tangent.bind(*args, rules=rules, batch_ndim=batch_ndim + 1), (0,) * len(rules.specs)


def _transpose(cotangents, x, dx, *, rules, batch_ndim):
    # The optimized parameter row is a residual. Only the tangent is linear.
    cotangents = tuple(ad.instantiate_zeros(ct) for ct in cotangents)
    return None, _mapped(rules.adjoint, batch_ndim)(x, *cotangents)


def _jvp(primals, tangents, *, rules, batch_ndim):
    function = partial(_evaluate, rules=rules, batch_ndim=batch_ndim)
    tangents = tuple(ad.instantiate_zeros(tangent) for tangent in tangents)
    return jax.jvp(function, primals, tangents)


_tangent.def_impl(_evaluate)
_tangent.def_abstract_eval(_abstract)
mlir.register_lowering(_tangent, mlir.lower_fun(_evaluate, multiple_results=True))
batching.primitive_batchers[_tangent] = _batch
ad.primitive_transposes[_tangent] = _transpose
ad.primitive_jvps[_tangent] = _jvp


class Derivatives:
    def __init__(self, forward, backward, reference, specs):
        self.specs = specs
        self.jvp = lambda x, dx: jax.jvp(reference, (x,), (dx,))[1]

        @jax.custom_jvp
        def adjoint(x, *cts):
            return backward(x, cts)

        def reference_adjoint(x, *cts):
            return jax.vjp(reference, x)[1](cts)[0]

        @adjoint.defjvp
        def adjoint_jvp(primals, tangents):
            return adjoint(*primals), jax.jvp(reference_adjoint, primals, tangents)[1]

        @partial(jax.custom_jvp, nondiff_argnums=(1,))
        def solve(x, retain):
            return forward(x, retain)

        @solve.defjvp
        def solve_jvp(retain, primals, tangents):
            (x,), (dx,) = primals, tangents
            return solve(x, True), tuple(_tangent.bind(x, dx, rules=self, batch_ndim=0))

        self.adjoint = adjoint
        self.solve = solve


def _parameter_row(x, a):
    p0 = jnp.asarray(a["parameters"])
    opi, ovi = np.asarray(a["optimized_parameter_indices"]), np.asarray(a["optimized_value_indices"])
    row = p0[0].at[opi].set(jnp.asarray(x)[ovi].astype(p0.dtype))
    li = np.asarray(a["linked_indices"])
    if li.size:
        out = jax.vmap(lambda i, v: lax.switch(i, LINKING_FUNCTIONS, v))(
            jnp.asarray(a["linking_function_indices"]), row[li]
        )
        row = row.at[np.asarray(a["indices_to_link"])].set(out.astype(row.dtype))
    return row


def simulate(x, a, ctx, *, differentiable):
    specs = (
        jax.ShapeDtypeStruct((ctx.nc, ctx.carrier_rows), jnp.complex128),
        jax.ShapeDtypeStruct((ctx.ns, ctx.R), jnp.complex128),
        jax.ShapeDtypeStruct((ctx.D, ctx.R), jnp.float64),
    )

    vmap_method = "broadcast_all" if ctx._native is not None else "sequential"

    @jax.custom_vjp
    def run(p):
        return jax.pure_callback(ctx.forward, specs, p, vmap_method=vmap_method)

    def fwd(p):
        if ctx._native is None:
            return run(p), p
        return jax.pure_callback(native_forward, specs, p, vmap_method=vmap_method), p

    def bwd(p, cts):
        spec = jax.ShapeDtypeStruct(p.shape, p.dtype)
        return (jax.pure_callback(ctx.backward, spec, p, *cts, vmap_method=vmap_method),)

    def native_forward(p):
        return ctx._native.forward(p, retain=True)

    run.defvjp(fwd, bwd)
    if differentiable:
        carrier, signal, noise = _differentiable(x, a, ctx, specs, native_forward, bwd)
    else:
        carrier, signal, noise = run(_parameter_row(x, a))
    return carrier, signal, noise.squeeze()


def _differentiable(x, a, ctx, specs, native_forward, pullback):
    from .simulate import fast_simulate

    def forward(x, retain):
        callback = native_forward if retain else ctx.forward
        return jax.pure_callback(callback, specs, _parameter_row(x, a), vmap_method="broadcast_all")

    def backward(x, cts):
        row, transpose = jax.vjp(lambda p: _parameter_row(p, a), x)
        return transpose(pullback(row, cts)[0])[0]

    def reference(x):
        carrier, signal, noise = fast_simulate(optimized_parameters=x, **a)
        return carrier, signal, noise.reshape(specs[2].shape)

    return Derivatives(forward, backward, reference, specs).solve(x, False)
