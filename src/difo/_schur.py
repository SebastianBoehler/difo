"""Exact block elimination of unit-pivot rows, leaving a smaller Schur system.

Every interferometer row reads ``x_i - sum_j t_ij x_j = b_i`` (static unit diagonal).
A set E of rows whose block A_EE is the identity (static unit diagonal, no static or
dynamic coupling between E rows) is eliminated without any division:

    A = [[A_KK, A_KE], [A_EK, I]]
    S = A_KK - A_KE A_EK,        S x_K = b_K - A_KE b_E,     x_E = b_E - A_EK x_K
    S^H y_K = c_K - A_EK^H c_E,  y_E = c_E - A_KE^H y_K               (adjoint)

Source rows (x_s = b_s) are the special case A_EK = 0.  S keeps its sparse description
(values ``s`` at positions ``s_rows``/``s_cols``) for the implicit-differentiation matvec
and for the sparse LU; it is assembled densely only for the dense fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import lax

from . import _indexing as C


@dataclass(frozen=True)
class SchurPlan:
    n: int
    keep: np.ndarray  # K (original indices)
    elim: np.ndarray  # E
    u_static: np.ndarray  # static nonzero values of A (first part of u)
    a_sel: np.ndarray  # dynamic A entries: indices into w (second part of u)
    s_rows: np.ndarray  # Schur entries (K numbering)
    s_cols: np.ndarray
    direct: tuple  # (u_idx, s_slot)
    product: tuple  # (u_idx_KE, u_idx_EK, s_slot): s -= u1 * u2
    ke: tuple  # (u_idx, k (K numbering), e (full))
    ek: tuple  # (u_idx, e (full), k (K numbering))
    b_static: np.ndarray
    b_dyn: tuple  # (w_idx, row)
    u_rows: np.ndarray  # positions of u in the full A (static nonzeros, then dynamic entries)
    u_cols: np.ndarray


def make_plan(static_aug, d_rows, d_cols):
    """static_aug: static [A | b] (n, n + 1); d_rows/d_cols: positions of the dynamic entries."""
    st = np.array(static_aug, dtype=np.complex128)
    n = st.shape[0]
    st[d_rows, d_cols] = 0
    sa = st[:, :n]
    in_a = d_cols < n
    sr, sc = np.nonzero(sa)
    a_sel = np.nonzero(in_a)[0]
    u_rows = np.concatenate([sr, d_rows[a_sel]])
    u_cols = np.concatenate([sc, d_cols[a_sel]])
    structure = np.zeros((n, n), bool)
    structure[u_rows, u_cols] = True
    dyn_diag = np.zeros(n, bool)
    dyn_diag[d_rows[a_sel][d_rows[a_sel] == d_cols[a_sel]]] = True
    off = structure.copy()
    np.fill_diagonal(off, False)
    # Greedy E: unit-diagonal rows in (pure source rows first, index) order, each taken if it
    # has no off-diagonal coupling to the rows already taken (adjacency as integer bitsets).
    coupled = off | off.T
    has_off = off.any(1)
    cand = np.flatnonzero((np.diagonal(sa) == 1) & ~dyn_diag)
    cand = cand[np.argsort(has_off[cand], kind="stable")]
    packed = np.packbits(coupled[cand], axis=1, bitorder="little")
    taken = 0
    in_e = np.zeros(n, bool)
    for i, row in zip(cand.tolist(), packed):
        if not int.from_bytes(row.tobytes(), "little") & taken:
            taken |= 1 << i
            in_e[i] = True
    keep, elim = np.nonzero(~in_e)[0], np.nonzero(in_e)[0]
    kpos = np.full(n, -1)
    kpos[keep] = np.arange(keep.size)
    rk, ck = ~in_e[u_rows], ~in_e[u_cols]
    j_kk, j_ke, j_ek = np.nonzero(rk & ck)[0], np.nonzero(rk & ~ck)[0], np.nonzero(~rk & ck)[0]
    p1, p2 = C.cross_pairs(j_ke, u_cols[j_ke], j_ek, u_rows[j_ek], n)  # pairs (k, e) x (e, k')
    targets = np.concatenate(
        [np.stack([kpos[u_rows[j_kk]], kpos[u_cols[j_kk]]], 1), np.stack([kpos[u_rows[p1]], kpos[u_cols[p2]]], 1)]
    ).reshape(-1, 2)
    slots, slot_of = np.unique(targets, axis=0, return_inverse=True)
    slot_of = slot_of.ravel()
    b_sel = np.nonzero(~in_a)[0]
    return SchurPlan(
        n,
        keep,
        elim,
        sa[sr, sc],
        a_sel,
        slots[:, 0],
        slots[:, 1],
        (j_kk, slot_of[: j_kk.size]),
        (p1, p2, slot_of[j_kk.size :]),
        (j_ke, kpos[u_rows[j_ke]], u_cols[j_ke]),
        (j_ek, u_rows[j_ek], kpos[u_cols[j_ek]]),
        st[:, n],
        (b_sel, d_rows[b_sel]),
        u_rows,
        u_cols,
    )


# ------------------------------------------------------------------ values over R sweep rows
def u_values(plan: SchurPlan, w):
    r = w.shape[0]
    return jnp.concatenate(
        [jnp.broadcast_to(jnp.asarray(plan.u_static), (r, plan.u_static.size)), C.take(w, plan.a_sel, 1)], 1
    )


def s_values(plan: SchurPlan, u):
    (dj, ds), (p1, p2, ps) = plan.direct, plan.product
    s = C.add_at(jnp.zeros((u.shape[0], plan.s_rows.size), u.dtype), ds, C.take(u, dj, 1), 1)
    return C.add_at(s, ps, -C.take(u, p1, 1) * C.take(u, p2, 1), 1)


def rhs(plan: SchurPlan, w):
    sel, rows = plan.b_dyn
    b = jnp.broadcast_to(jnp.asarray(plan.b_static), (w.shape[0], plan.n))
    return C.set_at(b, rows, C.take(w, sel, 1), 1) if rows.size else b


def dense_schur(plan: SchurPlan, s):
    """Dense S (R, nk, nk) by one gather (stop-gradient).  Built as S^T and swapped so that
    LAPACK on CPU gets a column-major operand; on GPU the swap is one transpose."""
    s = lax.stop_gradient(s)
    r, nk = s.shape[0], plan.keep.size
    m = np.full(nk * nk, plan.s_rows.size, np.int64)  # (c, r) -> slot of S[r, c], or the zero pad
    m[plan.s_cols * nk + plan.s_rows] = np.arange(plan.s_rows.size)
    st = C.take(jnp.concatenate([s, jnp.zeros((r, 1), s.dtype)], 1), m, 1)
    return jnp.swapaxes(st.reshape(r, nk, nk), 1, 2)


# ------------------------------------------------------------------ per sweep row
def rhs_core(plan, u, b):
    """b_K - A_KE b_E   (b: (n,) or (n, k))."""
    j, k, e = plan.ke
    return C.take(b, plan.keep) - C.spmv(k, e, C.take(u, j), b, plan.keep.size)


def _merge(plan, x_k, x_e):
    """Full vector from its K and E parts (a permutation gather, no scatter)."""
    src = np.empty(plan.n, np.int64)
    src[plan.keep] = np.arange(plan.keep.size)
    src[plan.elim] = plan.keep.size + np.arange(plan.elim.size)
    return C.take(jnp.concatenate([x_k, x_e], 0), src)


def _ek_product(rows_e, cols_k, vals, x_k, plan):
    """(A_EK x_K) restricted to E rows, computed directly in E numbering."""
    epos = np.full(plan.n, -1, np.int64)
    epos[plan.elim] = np.arange(plan.elim.size)
    return C.spmv(epos[rows_e], cols_k, vals, x_k, plan.elim.size)


def expand(plan, u, x_k, b):
    """Full x from x_K: x_E = b_E - A_EK x_K."""
    j, e, k = plan.ek
    return _merge(plan, x_k, C.take(b, plan.elim) - _ek_product(e, k, C.take(u, j), x_k, plan))


def rhs_core_h(plan, u, c):
    """c_K - A_EK^H c_E."""
    j, e, k = plan.ek
    return C.take(c, plan.keep) - C.spmv(k, e, jnp.conj(C.take(u, j)), c, plan.keep.size)


def expand_h(plan, u, y_k, c):
    """Full y from y_K: y_E = c_E - A_KE^H y_K."""
    j, k, e = plan.ke
    return _merge(plan, y_k, C.take(c, plan.elim) - _ek_product(e, k, jnp.conj(C.take(u, j)), y_k, plan))
