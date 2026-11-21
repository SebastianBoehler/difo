"""Cold CPU experiment: evaluate optical columns and their VJP in NumPy.

The callbacks support first-order reverse mode and sequential vmap. Forward-mode
and higher-order differentiation through the NumPy path are unavailable.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import jax
import numpy as np

from . import _components
from . import _numpy_components as N
from ._entries import _UPSTREAM, _copy_column_function, used_inputs


@functools.cache
def _host_function(group):
    function = _components.COLD_FUNCTIONS[group]
    return _copy_column_function(
        function,
        {
            _UPSTREAM: {"jnp": N, "standardize_output": N.standardize_output},
            _components.__name__: {"jnp": N, "_cos_asin": N.cos_asin},
        },
    )


@functools.cache
def host_used_inputs(group, n):
    """``_entries.used_inputs`` from one NumPy evaluation on taped columns: the inputs that
    an output reaches through the tape's edges. Much cheaper than tracing a jaxpr. A
    function that the NumPy columns cannot evaluate uses the jaxpr analysis."""
    tape = []
    inputs = tuple(N.Column(np.full(1, 0.5), tape) for _ in range(n))
    try:
        with np.errstate(all="ignore"):
            outputs = _host_function(group)(inputs)
    except Exception:  # noqa: BLE001
        return used_inputs(group, n)
    reached = {id(output) for output in outputs if isinstance(output, N.Column)}
    for node in reversed(tape):
        if id(node) in reached:
            reached.update(id(parent) for parent, _ in node.edges)
    tape.clear()
    return tuple(id(column) in reached for column in inputs)


@dataclass(frozen=True)
class _Group:
    index: int
    sweep_dependent: bool
    inputs: np.ndarray
    selected: np.ndarray
    entry: np.ndarray
    output: np.ndarray


def _groups(plan):
    offset = 0
    for index, ids, dependent in plan.groups:
        end = offset + 4 * ids.size
        selected = np.flatnonzero((plan.gather >= offset) & (plan.gather < end))
        entries, outputs = np.divmod(plan.gather[selected] - offset, 4)
        if selected.size:
            yield _Group(index, dependent, plan.fii[ids], selected, entries, outputs)
        offset = end


def _columns(group, parameters):
    source = parameters if group.sweep_dependent else parameters[:1]
    return source[:, group.inputs]


def _evaluate(groups, shape, parameters):
    parameters = np.asarray(parameters)
    result = np.empty(shape, np.complex128)
    for group in groups:
        columns = _columns(group, parameters)
        output = _host_function(group.index)(np.moveaxis(columns, -1, 0))
        for i, column in enumerate(output):
            mask = group.output == i
            result[:, group.selected[mask]] = np.broadcast_to(column, columns.shape[:2])[:, group.entry[mask]]
    return result


def _transpose(groups, parameters, cotangent):
    parameters, cotangent = np.asarray(parameters), np.asarray(cotangent)
    result = np.zeros_like(parameters)
    for group in groups:
        columns = _columns(group, parameters)
        tape = []
        inputs = tuple(N.Column(value, tape) for value in np.moveaxis(columns, -1, 0))
        outputs = _host_function(group.index)(inputs)

        selected = cotangent[:, group.selected]
        if not group.sweep_dependent:
            selected = selected.sum(axis=0, keepdims=True)
        rows = np.arange(columns.shape[0])[:, None]
        seeds = np.zeros((4, *columns.shape[:2]), dtype=cotangent.dtype)
        np.add.at(seeds, (group.output, rows, group.entry), selected)
        N.transpose(tape, outputs, seeds)
        for indices, leaf in zip(group.inputs.T, inputs):
            if leaf.cotangent is not None:
                contribution = leaf.cotangent
                if not np.iscomplexobj(parameters):
                    contribution = contribution.real
                np.add.at(result, (rows, indices), contribution)
    return result


def host_entries(plan, parameters):
    groups = tuple(_groups(plan))
    result_spec = jax.ShapeDtypeStruct((parameters.shape[0], plan.gather.size), np.complex128)
    parameter_spec = jax.ShapeDtypeStruct(parameters.shape, parameters.dtype)

    @jax.custom_vjp
    def evaluate(p):
        return jax.pure_callback(
            functools.partial(_evaluate, groups, result_spec.shape),
            result_spec,
            p,
            vmap_method="sequential",
        )

    def forward(p):
        return evaluate(p), p

    def backward(p, ct):
        return (
            jax.pure_callback(
                functools.partial(_transpose, groups),
                parameter_spec,
                p,
                ct,
                vmap_method="sequential",
            ),
        )

    evaluate.defvjp(forward, backward)
    return evaluate(parameters)
