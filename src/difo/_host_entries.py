"""Cold CPU experiment: evaluate optical columns and their VJP in NumPy.

The callbacks support first-order reverse mode and sequential vmap. Forward-mode
and higher-order differentiation through the NumPy path are unavailable.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from . import _components
from . import _numpy_components as N
from ._entries import _UPSTREAM, _copy_column_function, used_inputs
from ._lazy import jax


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


@dataclass(frozen=True)
class _Reduction:
    """Sum contributions to duplicate destinations in their original order."""

    targets: np.ndarray
    order: np.ndarray | None = None
    starts: np.ndarray | None = None

    @classmethod
    def from_indices(cls, indices):
        targets, counts = np.unique(indices, return_counts=True)
        if targets.size == indices.size:
            return cls(indices)
        return cls(targets, indices.argsort(kind="stable"), counts.cumsum() - counts)

    def sum(self, values):
        return values if self.order is None else np.add.reduceat(values[self.order], self.starts, axis=0)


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
    # Entry, parameter and seed rows gather whole contiguous frequency vectors.
    result = np.zeros(parameters.T.shape, dtype=parameters.dtype)
    complex_parameters = np.iscomplexobj(parameters)
    for group, seed_reduction, input_reductions in groups:
        columns = _columns(group, parameters)
        tape = []
        inputs = tuple(N.Column(value, tape) for value in np.moveaxis(columns, -1, 0))
        outputs = _host_function(group.index)(inputs)

        selected = cotangent[:, group.selected].T
        destination = result
        if not group.sweep_dependent:
            selected = selected.sum(axis=1, keepdims=True)
            destination = result[:, :1]
        rows, entries = columns.shape[:2]
        seeds = np.zeros((4 * entries, rows), dtype=cotangent.dtype)
        seeds[seed_reduction.targets] = seed_reduction.sum(selected)
        N.transpose(tape, outputs, seeds.reshape(4, entries, rows).swapaxes(1, 2))
        for reduction, leaf in zip(input_reductions, inputs):
            if leaf.cotangent is not None:
                contribution = leaf.cotangent.T
                if not complex_parameters:
                    contribution = contribution.real
                destination[reduction.targets] += reduction.sum(contribution)
    return result.T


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
        transpose_groups = tuple(
            (
                group,
                _Reduction.from_indices(group.output * group.inputs.shape[0] + group.entry),
                tuple(_Reduction.from_indices(indices) for indices in group.inputs.T),
            )
            for group in groups
        )
        return (
            jax.pure_callback(
                functools.partial(_transpose, transpose_groups),
                parameter_spec,
                p,
                ct,
                vmap_method="sequential",
            ),
        )

    evaluate.defvjp(forward, backward)
    return evaluate(parameters)
