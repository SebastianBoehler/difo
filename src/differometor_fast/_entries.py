"""Grouped evaluation of differometor's component functions.

differometor evaluates ``vmap(lambda i, x: lax.switch(i, FUNCTIONS, x))`` with a batched
function index, which lowers to every branch for every matrix entry and every sweep row,
followed by a select.  Here the function indices are concrete build-time constants: each
``FUNCTIONS[g]`` runs only on its own entries, and entries that do not read a swept
parameter (e.g. the frequency) are evaluated once instead of once per sweep row.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import vmap

from differometor.components import FUNCTIONS

from . import _indexing as C


@dataclass(frozen=True)
class EntryPlan:
    groups: tuple  # ((function_index, entry_ids, depends_on_sweep), ...)
    gather: np.ndarray  # (M,) flat position of output m among the concatenated group outputs
    fii: np.ndarray  # function input indices (K, n_inputs)
    rows: np.ndarray  # (M,) matrix row of output m
    cols: np.ndarray  # (M,) matrix column of output m


def make_entry_plan(fii, fidx, out, mat, shape, changing):
    """Group the K component evaluations by function index and by sweep dependence."""
    fii, fidx, out, mat = (C.static(v) for v in (fii, fidx, out, mat))
    fidx = np.clip(fidx, 0, len(FUNCTIONS) - 1)  # lax.switch clamps out-of-range indices
    dep = np.isin(fii, np.asarray(changing).ravel()).any(axis=1) if fii.size else np.zeros(len(fidx), bool)
    groups, offset, slot = [], 0, np.full((len(fidx), 4), -1)
    for g in np.unique(fidx):
        for is_dep in (False, True):
            ks = np.nonzero((fidx == g) & (dep == is_dep))[0]
            if ks.size:
                groups.append((int(g), ks, is_dep))
                slot[ks] = offset + 4 * np.arange(ks.size)[:, None] + np.arange(4)
                offset += 4 * ks.size
    gather = slot[out[0], out[1]] if out.size else np.zeros(0, np.int64)
    assert (gather >= 0).all()
    return EntryPlan(tuple(groups), gather, fii, mat[0] % shape[0], mat[1] % shape[1])


def eval_entries(plan: EntryPlan, parameters):
    """Values (R, M) of the updated matrix entries; sweep-independent groups use row 0 only."""
    r = parameters.shape[0]
    parts = []
    for g, ks, is_dep in plan.groups:
        x = C.take(parameters if is_dep else parameters[:1], plan.fii[ks], 1)
        y = vmap(vmap(FUNCTIONS[g]))(x)
        parts.append(jnp.broadcast_to(y, (r, *y.shape[1:])).reshape(r, -1))
    if not parts:
        return jnp.zeros((r, 0), jnp.complex128)
    return C.take(jnp.concatenate(parts, axis=1), plan.gather, 1)
