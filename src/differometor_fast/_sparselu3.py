"""Round-3 extensions of the static-pattern sparse LU (``_sparselu`` stays the v1 engine).

* ``make_lu_plan(n, rows, cols, root_min)``: as v1, but the dense root is at least
  ``root_min`` wide.  A wider root trades dense O(m^3) work for fewer sequential sparse
  levels (UIFO topology 42, q setup: root 2 -> 49 levels, 32 -> 22, 64 -> 17).
* ``ScanTables``: the elementwise level form stacked into padded (levels, ...) arrays,
  so factor and triangular solves run as ``lax.scan`` loops instead of unrolled code
  (compile time; one while loop per pass instead of one kernel per level).
* ``factor`` also returns the solve coefficients (L/U ratios), so every later solve
  skips the ``lu[TL] / lu[TD]`` division pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import lax

from . import _sparselu as SL
from ._linalg import lu_solve


def make_lu_plan(n, rows, cols, root_min=0):
    """v1 ``make_lu_plan`` with a dense root of at least ``root_min`` (0: v1 behaviour)."""
    rows, cols = np.asarray(rows), np.asarray(cols)
    pat = np.zeros((n, n), bool)
    pat[rows, cols] = True
    np.fill_diagonal(pat, True)
    order = SL.min_degree_order(pat)
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    filled = SL.symbolic_fill(pat[np.ix_(order, order)])
    m = max(SL.dense_tail(filled), min(int(root_min), n))
    m = m if m > 1 else 0
    n0 = n - m
    filled[n0:, n0:] = True
    slot = np.full((n, n), -1, np.int64)
    fr, fc = np.nonzero(filled)
    slot[fr, fc] = np.arange(fr.size)
    level = np.zeros(n, np.int64)
    for k in range(n0):
        dep = np.nonzero(filled[k, :k] | filled[:k, k])[0]
        level[k] = 1 + (level[dep].max() if dep.size else 0)
    n_levels = int(level.max()) if n0 else 0
    lower, upper = fr > fc, fr < fc
    in_root = (fr >= n0) & (fc >= n0)
    factor_levels, fwd, bwd, fwd_t, bwd_t = [], [], [], [], []
    for t in range(1, n_levels + 1):
        piv = np.nonzero((level == t) & (np.arange(n) < n0))[0]
        lm = lower & np.isin(fc, piv)
        l_slots = slot[fr[lm], fc[lm]]
        tg, ls, us, ds = [], [], [], []
        for j in piv:
            r = np.nonzero(filled[j + 1 :, j])[0] + j + 1
            c = np.nonzero(filled[j, j + 1 :])[0] + j + 1
            if r.size and c.size:
                rr, cc = np.repeat(r, c.size), np.tile(c, r.size)
                tg.append(slot[rr, cc])
                ls.append(slot[rr, j])
                us.append(slot[j, cc])  # noqa: E702
                ds.append(np.full(rr.size, slot[j, j]))
        factor_levels.append((l_slots, slot[fc[lm], fc[lm]], SL._cat(tg), SL._cat(ls), SL._cat(us), SL._cat(ds)))
        fwd.append((fc[lm], fr[lm], l_slots))
        um = upper & np.isin(fc, piv)
        bwd.append((fc[um], fr[um], slot[fr[um], fc[um]]))
        ur = upper & np.isin(fr, piv)
        fwd_t.append((fr[ur], fc[ur], slot[fr[ur], fc[ur]]))
        lr = lower & np.isin(fr, piv)
        bwd_t.append((fr[lr], fc[lr], slot[fr[lr], fc[lr]]))
    u12 = upper & (fc >= n0) & ~in_root
    l21 = lower & (fr >= n0) & ~in_root
    bwd.append((fc[u12], fr[u12], slot[fr[u12], fc[u12]]))
    bwd_t.append((fr[l21], fc[l21], slot[fr[l21], fc[l21]]))
    entry_slot = slot[pos[rows], pos[cols]]
    assert (entry_slot >= 0).all()
    ridx = np.arange(n0, n)
    nnz, diag = int(fr.size), slot[np.arange(n), np.arange(n)]
    entry_map = np.full(nnz + 2, rows.size, np.int64)
    entry_map[entry_slot] = np.arange(rows.size)
    entry_map[nnz + 1] = rows.size + 1
    ff = tuple(SL._fuse_factor(nnz, *lv) for lv in factor_levels)
    bwd, bwd_t = bwd[::-1], bwd_t[::-1]

    def lo(src, dst, sl):
        return SL._fuse_solve(n, nnz, None, n0, src, dst, sl)

    def up(src, dst, sl):
        return SL._fuse_solve(n, nnz, diag, n0, src, dst, sl)

    fs = {
        0: ([lo(*op) for op in fwd], [up(*op) for op in bwd]),
        1: ([up(*op) for op in fwd_t], [lo(*op) for op in bwd_t]),
    }
    ef = tuple(SL._full_factor(nnz, op) for op in ff)
    sco, es = {}, {}
    for k, (pre, post) in fs.items():
        ops = list(pre) + list(post)
        offs = np.cumsum([1] + [op[2].size for op in ops])
        sco[k] = (
            SL._cat([[nnz]] + [op[2].ravel() for op in ops]),
            SL._cat([[nnz + 1]] + [op[3].ravel() for op in ops]),
            offs,
        )
        full = [SL._full_solve(n, op, offs[i]) for i, op in enumerate(ops)]
        es[k] = (tuple(full[: len(pre)]), tuple(full[len(pre) :]))
    return SL.LUPlan(n, order, nnz, diag, n0, slot[np.ix_(ridx, ridx)], n_levels, entry_map, ff, fs, ef, es, sco)


# ------------------------------------------------------------------ scan tables
@dataclass(frozen=True)
class ScanTables:
    fden: np.ndarray  # (L, S)
    ftl: np.ndarray  # (L, S, K) padded
    ftd: np.ndarray
    ftu: np.ndarray
    solve: dict  # trans -> ((TS_pre, CI_pre), (TS_post, CI_post)), each (ops, n+1, K)


def _stack(tables, pads):
    k = max((t[0].shape[-1] for t in tables), default=1)
    out = []
    for i, p in enumerate(pads):
        arrs = [np.pad(t[i], [(0, 0)] * (t[i].ndim - 1) + [(0, k - t[i].shape[-1])], constant_values=p) for t in tables]
        out.append(np.stack(arrs) if arrs else None)
    return out


def scan_tables(plan: SL.LUPlan):
    nnz, n = plan.nnz, plan.n
    zero, one = nnz, nnz + 1
    fden = np.stack([d for d, *_ in plan.efactor]) if plan.efactor else np.zeros((0, nnz + 2), np.int32)
    ftl, ftd, ftu = _stack([t[1:] for t in plan.efactor], (zero, one, zero)) if plan.efactor else (None,) * 3
    solve = {}
    for k, (pre, post) in plan.esolve.items():
        solve[k] = tuple(tuple(_stack(list(ops), (n, 0))) if ops else (None, None) for ops in (pre, post))
    return ScanTables(fden, ftl, ftd, ftu, solve)


# ------------------------------------------------------------------ numeric phase
def factor(plan: SL.LUPlan, values, mode="auto", tables: ScanTables | None = None):
    """values -> (packed L\\U, root LU, root perm, coef0, coef1): v1 factors plus the
    solve coefficients of trans 0 and 1 (trans 2 uses conj(coef1))."""
    v = jnp.concatenate([values, jnp.zeros(1, values.dtype), jnp.ones(1, values.dtype)])
    a = v[plan.entry_map]
    if tables is not None:
        if tables.fden.shape[0]:

            def body(a, t):
                den, tl, td, tu = t
                return a / a[den] - jnp.sum(a[tl] / a[td] * a[tu], axis=-1), None

            a, _ = lax.scan(body, a, (tables.fden, tables.ftl, tables.ftd, tables.ftu))
    elif SL._mode(mode) == "elementwise":
        for den, tl, td, tu in plan.efactor:
            a = a / a[den] - jnp.sum(a[tl] / a[td] * a[tu], axis=-1)
    else:
        for l_num, l_den, t, tl, td, tu, out in plan.ffactor:
            lv = a[l_num] / a[l_den]
            tv = a[t] - jnp.sum(a[tl] / a[td] * a[tu], axis=-1)
            a = jnp.concatenate([a, lv, tv])[out]
    if plan.root_slots.size:
        rlu, _, rperm = lax.linalg.lu(a[plan.root_slots])
    else:
        rlu, rperm = jnp.zeros((0, 0), a.dtype), jnp.zeros(0, jnp.int32)
    c0 = a[plan.scoef[0][0]] / a[plan.scoef[0][1]]
    c1 = a[plan.scoef[1][0]] / a[plan.scoef[1][1]]
    return a, rlu, rperm, c0, c1


def _scan_run(tab, coef, x):
    ts, ci = tab
    if ts is None:
        return x

    def body(x, t):
        tsl, cil = t
        return x - jnp.sum(coef[cil][..., None] * x[tsl], axis=1), None

    return lax.scan(body, x, (ts, ci))[0]


def _run_c(ops, coef, x, offs, base):
    """The "concat" level form (the default engine dropped it; the round-3 engines keep it).
    x: (n+1, k) with a zero last row; coef: all coefficients, op i at offs[base+i]."""
    for i, (t, ts, tl, td, out) in enumerate(ops):
        c = coef[offs[base + i] : offs[base + i + 1]].reshape(tl.shape)
        tv = x[t] - jnp.sum(c[..., None] * x[ts], axis=1)
        x = jnp.concatenate([x, tv], 0)[out]
    return x


def solve(plan: SL.LUPlan, factors, b, trans=0, mode="auto", tables: ScanTables | None = None):
    """As v1 ``solve`` with precomputed coefficients (and optionally scanned levels)."""
    lu, rlu, rperm, c0, c1 = factors
    coef = c0 if trans == 0 else (c1 if trans == 1 else jnp.conj(c1))
    lu = jnp.conj(lu) if trans == 2 else lu
    vec = b.ndim == 1
    x = b[plan.order][:, None] if vec else b[plan.order]
    x = jnp.concatenate([x, jnp.zeros((1, x.shape[1]), x.dtype)], 0)
    n0, n = plan.n0, plan.n
    scale = np.full(n + 1, plan.nnz + 1, np.int32)
    scale[:n0] = plan.diag[:n0]
    if trans:
        x = x / lu[scale][:, None]
    if tables is not None:
        pre_t, post_t = tables.solve[min(trans, 1)]
        x = _scan_run(pre_t, coef, x)
    else:
        ew = SL._mode(mode) == "elementwise"
        pre, post = (plan.esolve if ew else plan.fsolve)[min(trans, 1)]
        x = (SL._run_e if ew else _run_c)(pre, coef, x, plan.scoef[min(trans, 1)][2], 0)
    if n0 < n:
        x = jnp.concatenate([x[:n0], lu_solve(rlu, rperm, x[n0:n], trans), x[n:]], 0)
    if not trans:
        x = x / lu[scale][:, None]
    if tables is not None:
        x = _scan_run(post_t, coef, x)
    else:
        x = (SL._run_e if ew else _run_c)(post, coef, x, plan.scoef[min(trans, 1)][2], len(pre))
    x = x[np.argsort(plan.order)]
    return x[:, 0] if vec else x
