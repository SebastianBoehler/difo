"""Static-pattern sparse LU with a level-scheduled numeric phase and a dense root block.

Build time (numpy, once per topology): a fill-reducing elimination order from the
sparsity pattern (minimum degree on the symmetrised graph), the exact structural fill of
P A P^T under that order, and a level schedule: pivot k depends on j < k when L[k, j] or
U[j, k] is structurally nonzero, so the pivots of one level are independent.  The
trailing block that the fill makes completely dense (the root separator, m x m) is split
off, because eliminating it pivot by pivot would add m sequential levels.

Run time (jax, fixed shapes, no data-dependent control flow): the values live in one
flat vector over the filled pattern.  Each sparse level is one gather-only pass (L
columns divided by their pivot, rank-1 updates of the trailing entries); the root block
then holds its Schur complement and gets a dense LU with partial pivoting.  Triangular
solves are level-scheduled pushes along L/U columns (rows for the transpose) around one
dense root solve.

Sparse pivots are static (never re-pivoted), so stability rests on the matrix family.
``pivot_stats`` reports the smallest |u_kk| and the growth; ``health.screen`` gates on
them and on the backward error, and the engine refines every core solve.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import _indexing as C
from ._lazy import jax, jnp, lax
from ._linalg import lu_solve
from ._profile import cold_level_mode


# ------------------------------------------------------------------ symbolic phase
def min_degree_order(pattern):
    """Greedy minimum-degree order on the symmetrised graph (ties: lowest index).

    Adjacency rows are Python integer bitsets: eliminating v only changes the rows of
    its neighbours (the clique), so only their degrees are recounted."""
    n = pattern.shape[0]
    g = pattern | pattern.T
    np.fill_diagonal(g, False)
    packed = np.packbits(g, axis=1, bitorder="little")
    adj = [int.from_bytes(row.tobytes(), "little") for row in packed]
    degree = g.sum(1).astype(np.int64)
    order = np.empty(n, np.int64)
    for i in range(n):
        v = int(np.argmin(degree))
        order[i] = v
        clique = adj[v]
        rest, keep = clique, ~(1 << v)
        while rest:
            low = rest & -rest
            rest ^= low
            u = low.bit_length() - 1
            row = (adj[u] | clique) & keep & ~low
            adj[u] = row
            degree[u] = row.bit_count()
        adj[v] = 0
        degree[v] = n + 1  # eliminated
    return order


def symbolic_fill(pattern):
    """Structural fill of LU without pivoting (pattern already permuted, diagonal set).

    Rows and columns are kept as integer bitsets: eliminating k sets the block
    (rows below k in column k) x (columns right of k in row k)."""
    n = pattern.shape[0]
    rows = [int.from_bytes(r.tobytes(), "little") for r in np.packbits(pattern, axis=1, bitorder="little")]
    cols = [int.from_bytes(c.tobytes(), "little") for c in np.packbits(pattern.T, axis=1, bitorder="little")]
    for k in range(n):
        later = -1 << (k + 1)
        below, right = cols[k] & later, rows[k] & later
        if below and right:
            for bits, mask, lines in ((below, right, rows), (right, below, cols)):
                while bits:
                    low = bits & -bits
                    bits ^= low
                    i = low.bit_length() - 1
                    lines[i] |= mask
    width = (n + 7) // 8
    packed = np.frombuffer(b"".join(r.to_bytes(width, "little") for r in rows), np.uint8).reshape(n, width)
    return np.unpackbits(packed, axis=1, count=n, bitorder="little").astype(bool)


def dense_tail(filled):
    """Largest m such that the trailing m x m block of the filled pattern is dense."""
    n, m = filled.shape[0], 1
    while m < n and filled[n - m - 1 :, n - m - 1 :].all():
        m += 1
    return m


@dataclass(frozen=True)
class LUPlan:
    n: int
    order: np.ndarray  # permuted position p holds original unknown order[p]
    nnz: int  # slots of the filled pattern (+2 pads: slot nnz holds 0, nnz+1 holds 1)
    diag: np.ndarray  # (n,) slot of u_pp
    n0: int  # sparse pivots 0..n0-1, dense root n0..n-1
    root_slots: np.ndarray  # (m, m)
    n_levels: int
    entry_map: np.ndarray  # (nnz+2,) slot -> input entry (pads: zero, one)
    ffactor: tuple  # fused levels: (l_num, l_den, t_slot, t_l, t_d, t_u, out_map)
    fsolve: dict  # trans -> (pre ops, post ops); op: (t, ts, tl, td, out_map)
    scoef: dict  # trans -> (TL, TD, offsets): every solve coefficient lu[TL] / lu[TD]

    @cached_property
    def efactor(self):
        return tuple(_full_factor(self.nnz, op) for op in self.ffactor)

    @cached_property
    def esolve(self):
        levels = {}
        for k, (pre, post) in self.fsolve.items():
            offsets = self.scoef[k][2]
            full = tuple(_full_solve(self.n, op, offsets[i]) for i, op in enumerate([*pre, *post]))
            levels[k] = full[: len(pre)], full[len(pre) :]
        return levels

    @cached_property
    def host_solves(self):
        return {trans: _host_solve_tables(self, trans) for trans in (0, 1)}

    @cached_property
    def loop_tables(self):
        return _make_loop_tables(self)


def diag_slots(slot, n):
    return slot[np.arange(n), np.arange(n)]


def _cat(v):
    return np.concatenate(v) if v else np.zeros(0, np.int64)


def make_lu_plan(n, rows, cols, root_min=0):
    """Build the schedule for unique entries in original numbering.

    Use a dense root of at least ``root_min`` rows when the matrix is large enough.
    """
    rows, cols = np.asarray(rows), np.asarray(cols)
    pat = np.zeros((n, n), bool)
    pat[rows, cols] = True
    np.fill_diagonal(pat, True)
    order = min_degree_order(pat)
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    filled = symbolic_fill(pat[np.ix_(order, order)])
    m = max(dense_tail(filled), min(int(root_min), n))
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
    # Rank-1 update terms of every sparse pivot j: (r, j) x (j, c), pivots ascending, r-major.
    # Slot i is the i-th nonzero of the filled pattern, so entry indices are slots.
    col_level, row_level = level[fc], level[fr]
    below = np.flatnonzero(lower & (fc < n0))
    right = np.flatnonzero(upper & (fr < n0))
    ls_all, us_all = C.cross_pairs(below, fc[below], right, fr[right], n)
    pivot = fc[ls_all]
    tg_all, ds_all, term_level = slot[fr[ls_all], fc[us_all]], diag_slots(slot, n)[pivot], level[pivot]
    for t in range(1, n_levels + 1):
        lm = lower & (col_level == t)
        l_slots = slot[fr[lm], fc[lm]]
        terms = term_level == t
        factor_levels.append(
            (l_slots, slot[fc[lm], fc[lm]], tg_all[terms], ls_all[terms], us_all[terms], ds_all[terms])
        )
        fwd.append((fc[lm], fr[lm], l_slots))
        um = upper & (col_level == t)
        bwd.append((fc[um], fr[um], slot[fr[um], fc[um]]))
        ur = upper & (row_level == t)
        fwd_t.append((fr[ur], fc[ur], slot[fr[ur], fc[ur]]))
        lr = lower & (row_level == t)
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
    ff = tuple(_fuse_factor(nnz, *lv) for lv in factor_levels)
    bwd, bwd_t = bwd[::-1], bwd_t[::-1]

    def lo(src, dst, sl):
        return _fuse_solve(n, nnz, None, n0, src, dst, sl)

    def up(src, dst, sl):
        return _fuse_solve(n, nnz, diag, n0, src, dst, sl)

    fs = {
        0: ([lo(*op) for op in fwd], [up(*op) for op in bwd]),
        1: ([up(*op) for op in fwd_t], [lo(*op) for op in bwd_t]),
    }
    sco = {}
    for k, (pre, post) in fs.items():
        ops = list(pre) + list(post)
        offs = np.cumsum([1] + [op[2].size for op in ops])  # coef[0] = 0 / 1 is the pad
        sco[k] = (
            _cat([[nnz]] + [op[2].ravel() for op in ops]),
            _cat([[nnz + 1]] + [op[3].ravel() for op in ops]),
            offs,
        )
    return LUPlan(n, order, nnz, diag, n0, slot[np.ix_(ridx, ridx)], n_levels, entry_map, ff, fs, sco)


# ------------------------------------------------------------------ fused (gather-only) levels
def _ell(dst, cols, pads):
    """Group contributions by destination: unique dst (T,) and (T, K) padded columns."""
    dst = np.asarray(dst, np.int64)
    if dst.size == 0:
        return dst, [np.zeros((0, 1), np.int64) for _ in cols]
    u, inv, cnt = np.unique(dst, return_inverse=True, return_counts=True)
    srt = np.argsort(inv, kind="stable")
    rank = np.arange(dst.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    out = []
    for c, p in zip(cols, pads):
        mat = np.full((u.size, cnt.max()), p, np.int64)
        mat[inv[srt], rank] = np.asarray(c, np.int64)[srt]
        out.append(mat)
    return u, out


def _out_map(size, *written):
    m, off = np.arange(size), size
    for w in written:
        m[w] = off + np.arange(w.size)
        off += w.size
    return m


def _fuse_factor(nnz, l_slots, l_diag, tg, ls, us, ds):
    zero, one = nnz, nnz + 1
    t, (tl, td, tu) = _ell(tg, (ls, ds, us), (zero, one, zero))
    return l_slots, l_diag, t, tl, td, tu, _out_map(nnz + 2, l_slots, t)


def _fuse_solve(n, nnz, diag, n0, src, dst, sl):
    """x[dst] -= sum coef * x[src], coef = lu[sl] / d.  L pushes (diag None): d = 1.
    U pushes: d = u_dst,dst for sparse destinations (x is pre-scaled by 1/u there), so
    no level divides: U x = y  <=>  x_r = y_r / u_rr - sum_c (u_rc / u_rr) x_c."""
    dst = np.asarray(dst, np.int64)
    sd = np.full(dst.size, nnz + 1) if diag is None else np.where(dst < n0, diag[np.minimum(dst, n - 1)], nnz + 1)
    t, (ts, tl, td) = _ell(dst, (src, sl, sd), (n, nnz, nnz + 1))
    return t, ts, tl, td, _out_map(n + 1, t)


def _full_factor(nnz, op):
    """A fused level as one elementwise pass over all slots: a <- a / a[den] - sum a[TL] / a[TD] * a[TU]."""
    l_num, l_den, t, tl, td, tu, _ = op
    size, zero, one = nnz + 2, nnz, nnz + 1
    den = np.full(size, one, np.int32)
    den[l_num] = l_den
    k = tl.shape[1]
    TL, TD, TU = (np.full((size, k), p, np.int32) for p in (zero, one, zero))
    TL[t], TD[t], TU[t] = tl, td, tu
    return den, TL, TD, TU


def _full_solve(n, op, off):
    """x <- x - sum coef[CI] * x[TS] over all n+1 rows (coef[0] = 0 is the pad)."""
    t, ts, tl, td, _ = op
    k = ts.shape[1]
    TS, CI = np.full((n + 1, k), n, np.int32), np.full((n + 1, k), 0, np.int32)
    TS[t] = ts
    CI[t] = off + np.arange(tl.size).reshape(tl.shape)
    return TS, CI


# ------------------------------------------------------------------ numeric phase (one matrix)
# Two level forms with the same arithmetic per written slot (unwritten slots get
# x / 1 - 0 = x exactly); XLA may fuse, reduce and contract them differently, so their
# results agree to round-off, not bit for bit:
# * "scatter": gather the T written slots, compute, write them in place (work ~ T K; on GPU
#   through a float64 (re, im) view, since XLA:GPU serialises complex128 scatters);
# * "elementwise": one pass over all slots with padded tables (work ~ nnz K, a single
#   loop fusion per level: faster on a GPU while it is launch-bound, i.e. at batch 1-2).
# "auto" uses the form set per backend by ``set_level_mode``: scatter, except elementwise on
# GPU (docs/profile-2026-10-24.md has the measurements).
_AUTO = {"gpu": "elementwise"}
LEVEL_MODES = ("scatter", "elementwise", "loop", "host")


def set_level_mode(mode, backend="cpu"):
    """Level form that ``mode="auto"`` uses on ``backend`` for factors and solves traced
    afterwards; returns the previous one."""
    if mode not in LEVEL_MODES:
        raise ValueError(f"mode must be one of {LEVEL_MODES}, got {mode!r}")
    old = level_mode(backend)
    _AUTO[backend] = mode
    return old


def level_mode(backend=None):
    backend = backend or jax.default_backend()
    return _AUTO.get(backend) or cold_level_mode(backend) or "scatter"


@contextlib.contextmanager
def level_mode_as(mode):
    """Trace the block with level form ``mode`` on the current backend (None: unchanged)."""
    if mode is None:
        yield
        return
    backend = jax.default_backend()
    old = _AUTO.get(backend)
    set_level_mode(mode, backend)
    try:
        yield
    finally:
        if old is None:
            _AUTO.pop(backend, None)
        else:
            _AUTO[backend] = old


def _mode(mode):
    return level_mode() if mode == "auto" else mode


def _set(a, idx, v):
    """a[idx] = v for static, sorted, unique idx (an in-place scatter; float64 pairs on GPU)."""
    kw = dict(indices_are_sorted=True, unique_indices=True)
    if jnp.iscomplexobj(a) and jax.default_backend() == "gpu":
        return C.cx(C.ri(a).at[idx].set(C.ri(v), **kw))
    return a.at[idx].set(v, **kw)


# ------------------------------------------------------------------ "loop" form
# The scatter form's levels as a few ``fori_loop``s: consecutive levels are grouped into
# segments (``_segments``), each level of a segment padded to the segment's widest level,
# so XLA emits one loop body per segment instead of kernels per level (compile time
# scales with the number of kernels; the plans here have ~55 levels per sweep).  Pads read
# the zero / one slots (rows) and write to their own scratch slots past the real ones, so
# every written slot gets the scatter form's arithmetic (plus exact zero terms).
LOOP_KERNEL_COST = 4096  # padded element-ops one extra segment is worth


def _segments(rows, widths, kernel_cost=None):
    """Split consecutive levels (rows[i] x widths[i] work) into segments minimising
    sum(len * max_rows * max_width) + kernel_cost per segment (dynamic programming)."""
    c = LOOP_KERNEL_COST if kernel_cost is None else kernel_cost
    n = len(rows)
    best, cut = [0.0] + [np.inf] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        r = w = 0
        for i in range(j - 1, -1, -1):
            r, w = max(r, rows[i]), max(w, widths[i])
            cost = best[i] + (j - i) * max(r, 1) * max(w, 1) + c
            if cost < best[j]:
                best[j], cut[j] = cost, i
    out, j = [], n
    while j:
        out.append((cut[j], j))
        j = cut[j]
    return out[::-1]


def _pad_stack(mats, shape, fill):
    out = np.full((len(mats), *shape), fill, np.int64)
    for i, m in enumerate(mats):
        out[(i, *(slice(0, s) for s in m.shape))] = m
    return out


def _loop_factor(plan):
    """Segments of the factor levels: (single op) or (stacked padded tables)."""
    zero, one, scratch = plan.nnz, plan.nnz + 1, plan.nnz + 2
    ff = plan.ffactor
    rows = [op[0].size + op[2].size for op in ff]
    widths = [max(op[3].shape[1], 1) for op in ff]
    segs = []
    for i, j in _segments(rows, widths):
        ops = ff[i:j]
        lmax = max(op[0].size for op in ops)
        tmax = max(op[2].size for op in ops)
        kmax = max(op[3].shape[1] for op in ops)
        ln_r, ln_w, ld, t_r, t_w = [], [], [], [], []
        for l_num, l_den, t, *_ in ops:
            pad_l, pad_t = lmax - l_num.size, tmax - t.size
            ln_r.append(np.concatenate([l_num, np.full(pad_l, zero)]))
            ln_w.append(np.concatenate([l_num, scratch + np.arange(pad_l)]))
            ld.append(np.concatenate([l_den, np.full(pad_l, one)]))
            t_r.append(np.concatenate([t, np.full(pad_t, zero)]))
            t_w.append(np.concatenate([t, scratch + lmax + np.arange(pad_t)]))
        tl = _pad_stack([op[3] for op in ops], (tmax, kmax), zero)
        td = _pad_stack([op[4] for op in ops], (tmax, kmax), one)
        tu = _pad_stack([op[5] for op in ops], (tmax, kmax), zero)
        w = np.concatenate([np.stack(ln_w), np.stack(t_w)], 1)
        segs.append(
            tuple(np.asarray(x, np.int32) for x in (np.stack(ln_r), np.stack(ld), np.stack(t_r), tl, td, tu, w))
        )
    n_scratch = max((s[6].shape[1] for s in segs), default=0)
    return tuple(segs), n_scratch


def _loop_solve(plan, ops, base):
    """Segments of solve ops (t, ts, tl, td, out) with coefficient offsets from ``base``."""
    n = plan.n
    rows = [op[0].size for op in ops]
    widths = [max(op[1].shape[1], 1) for op in ops]
    segs = []
    for i, j in _segments(rows, widths):
        seg = ops[i:j]
        tmax = max(max(op[0].size for op in seg), 1)
        kmax = max(op[1].shape[1] for op in seg)
        t_r, t_w, ts, ci = [], [], [], []
        for q, (t, s, *_rest) in enumerate(seg):
            pad = tmax - t.size
            t_r.append(np.concatenate([t, np.full(pad, n)]))
            t_w.append(np.concatenate([t, n + 1 + np.arange(pad)]))
            k = s.shape[1]
            ts.append(np.pad(s, ((0, pad), (0, kmax - k)), constant_values=n))
            c = np.zeros((tmax, kmax), np.int64)
            c[: t.size, :k] = base[i + q] + np.arange(t.size * k).reshape(t.size, k)
            ci.append(c)
        segs.append(tuple(np.asarray(np.stack(x), np.int32) for x in (t_r, t_w, ts, ci)))
    return tuple(segs)


def loop_plan(plan: LUPlan):
    return plan.loop_tables


def _make_loop_tables(plan: LUPlan):
    fac = _loop_factor(plan)
    sol = {}
    for k, (pre, post) in plan.fsolve.items():
        _, _, offs = plan.scoef[k]
        ops = list(pre) + list(post)
        base = list(offs[:-1])
        sol[k] = (
            _loop_solve(plan, ops[: len(pre)], base[: len(pre)]),
            _loop_solve(plan, ops[len(pre) :], base[len(pre) :]),
        )
    return fac, sol


def _run_loop(segs, step, carry):
    for seg in segs:
        if seg[0].shape[0] == 1:
            carry = step(tuple(x[0] for x in seg), carry)
        else:
            carry = lax.fori_loop(
                0, seg[0].shape[0], lambda i, c, seg=seg: step(tuple(jnp.asarray(x)[i] for x in seg), c), carry
            )
    return carry


def _factor_loop(plan, a):
    segs, n_scratch = loop_plan(plan)[0]
    a = jnp.concatenate([a, jnp.zeros(n_scratch, a.dtype)])

    def step(tables, a):
        ln_r, ld, t_r, tl, td, tu, w = tables
        lv = a[ln_r] / a[ld]
        tv = a[t_r] - jnp.sum(a[tl] / a[td] * a[tu], axis=-1)
        return a.at[w].set(jnp.concatenate([lv, tv]), unique_indices=True, mode="promise_in_bounds")

    return _run_loop(segs, step, a)[: plan.nnz + 2]


def _solve_loop(segs, coef, x):
    n_scratch = max((s[0].shape[1] for s in segs), default=0)
    m = x.shape[0]
    x = jnp.concatenate([x, jnp.zeros((n_scratch, x.shape[1]), x.dtype)], 0)

    def step(tables, x):
        t_r, t_w, ts, ci = tables
        v = x[t_r] - jnp.sum(coef[ci][..., None] * x[ts], axis=1)
        return x.at[t_w].set(v, unique_indices=True, mode="promise_in_bounds")

    return _run_loop(segs, step, x)[:m]


# ------------------------------------------------------------------ "host" form
# The scatter form's level loop in NumPy behind ``jax.pure_callback`` (vectorised over any
# leading batch axes, i.e. the sweep rows): XLA compiles one host call per factor / solve
# half instead of ~4 kernels per level, and the loop does not depend on XLA's code
# quality (e.g. ``--xla_backend_optimization_level=0``).  The callbacks sit under
# ``stop_gradient`` (factor) and inside ``custom_linear_solve`` (solves), so they are never
# differentiated.  The factor callback also inverts the dense root block with NumPy, and
# each solve is one callback (levels, root product, diagonal scaling), so the program
# contains no LAPACK call: lowering one makes jaxlib import SciPy (about 0.1 s on one
# core).  ``pivot_stats`` factors the root block with a NumPy partially pivoted LU.  Same
# arithmetic per written slot as the scatter form; NumPy and XLA may round the K-term sums
# differently, and the root solve multiplies by the inverse (the engine refines every
# core solve).
# Caveat: with asynchronous CPU dispatch and one core, tracing / compiling another program
# while such an executable runs can deadlock (the callback waits for the GIL, the main
# thread for XLA's single worker); block on the results first, or set
# ``jax_cpu_enable_async_dispatch`` to False before the backend starts.
def _batch_last(v, lead):
    """(*batch, *lead) -> (*lead, nb), a C-contiguous copy (one slot's / unknown's batch values
    are contiguous).  Callback arguments may be read-only jax Arrays."""
    v = np.asarray(v)
    batch = v.shape[: v.ndim - len(lead)]
    nb = int(np.prod(batch, dtype=np.int64))
    flat = v.reshape(nb, -1).T if len(lead) == 1 else np.moveaxis(v.reshape(nb, *lead), 0, -1)
    return np.array(flat, order="C"), batch  # always a writable copy


def _np_factor(plan, a):
    """The scatter form's factor levels on (..., nnz+2) values, batch axes kept last inside."""
    shape = np.shape(a)
    at, _ = _batch_last(a, shape[-1:])  # (nnz+2, nb), a copy
    for l_num, l_den, t, tl, _, tu, _ in plan.ffactor:
        # The L slots are disjoint from this level's update targets and U slots.
        # Divide each multiplier once and reuse it for every trailing update.
        at[l_num] = at[l_num] / at[l_den]
        products = at[tl]
        products *= at[tu]
        at[t] -= products.sum(axis=1)
    return at.T.reshape(shape)


def _host_solve_tables(plan, trans):
    """Pack real contributions in level and destination order, omitting the zero padding."""
    pre, post = plan.fsolve[trans]
    numerators, denominators = [], []
    offset = 0

    def pack(ops):
        nonlocal offset
        for dst, src, tl, td, _ in ops:
            if not dst.size:
                continue
            valid = tl != plan.nnz
            src = src[valid]
            counts = valid.sum(axis=1)
            starts = None if src.size == dst.size else counts.cumsum() - counts
            coefficients = slice(offset, offset + src.size)
            numerators.append(tl[valid])
            denominators.append(td[valid])
            offset += src.size
            yield dst, src, starts, coefficients

    levels = tuple(pack(pre)), tuple(pack(post))
    return _cat(numerators), _cat(denominators), levels


def _np_levels(ops, ct, xt):
    """Apply each sparse push in place, with contiguous batch values per unknown."""
    for dst, src, starts, coefficients in ops:
        products = ct[coefficients, None] * xt[src]
        if starts is not None:
            products = np.add.reduceat(products, starts, axis=0)
        xt[dst] -= products


def _host(fn, out, *args):
    spec = jax.tree.map(lambda o: jax.ShapeDtypeStruct(o.shape, o.dtype), out)
    return jax.pure_callback(fn, spec, *args, vmap_method="broadcast_all")


def _np_lu(a):
    """Batched LU with partial pivoting, (..., m, m) -> (packed L\\U, permutation) as
    ``lax.linalg.lu`` returns them (pivot: largest |re| + |im|, as LAPACK's izamax)."""
    shape, m = a.shape, a.shape[-1]
    lu = np.array(a, order="C").reshape(-1, m, m)
    nb = lu.shape[0]
    perm = np.tile(np.arange(m, dtype=np.int32), (nb, 1))
    rows = np.arange(nb)
    for k in range(m):
        col = lu[:, k:, k]
        p = k + np.argmax(np.abs(col.real) + np.abs(col.imag), axis=1)
        swap = p != k
        if swap.any():
            r, q = rows[swap], p[swap]
            lu[r, k], lu[r, q] = lu[r, q], lu[r, k].copy()
            perm[r, k], perm[r, q] = perm[r, q], perm[r, k].copy()
        lu[:, k + 1 :, k] /= lu[:, k, k, None]
        lu[:, k + 1 :, k + 1 :] -= lu[:, k + 1 :, k, None] * lu[:, k, None, k + 1 :]
    return lu.reshape(shape), perm.reshape(shape[:-1])


def _host_scale(plan):
    """Slots of the diagonal that the solves divide by (pads and root rows: the one slot)."""
    scale = np.full(plan.n + 1, plan.nnz + 1, np.int32)
    scale[: plan.n0] = plan.diag[: plan.n0]
    return scale


def _np_unit_schur_inverse(a):
    """Invert a carrier matrix by removing a disjoint set of unit-pivot rows."""
    structure = a != 0
    neighbors = structure | structure.T
    np.fill_diagonal(neighbors, False)
    keep = np.diag(a) != 1
    for i in range(a.shape[0]):
        if not keep[i]:
            keep |= neighbors[i]
    k, e = np.flatnonzero(keep), np.flatnonzero(~keep)
    if not e.size:
        return np.linalg.inv(a)

    # Permuted A = [[Akk, B], [C, I]]. W = inv(Akk - B @ C).
    # The off-diagonal blocks are sparse in the carrier system.
    b, c = a[np.ix_(k, e)], a[np.ix_(e, k)]
    br, bc = b.nonzero()
    cr, cc = c.nonzero()
    bv, cv = b[br, bc, None], c[cr, cc, None]
    schur = a[np.ix_(k, k)]
    np.add.at(schur, br, -(bv * c[bc]))
    w = np.linalg.inv(schur)

    inv = np.empty_like(a)
    inv[np.ix_(k, k)] = w
    x = np.zeros((e.size, k.size), dtype=a.dtype)
    np.add.at(x, cr, -(cv * w[cc]))
    inv[np.ix_(e, k)] = x
    y = np.zeros_like(x)
    np.add.at(y, bc, -(bv * w.T[br]))
    inv[np.ix_(k, e)] = y.T
    z = np.eye(e.size, dtype=a.dtype)
    np.add.at(z, cr, -(cv * y.T[cc]))
    inv[np.ix_(e, e)] = z
    return inv


def _np_carrier_inverse(a):
    a = np.asarray(a)
    result = np.empty_like(a)
    for index in np.ndindex(a.shape[:-2]):
        result[index] = _np_unit_schur_inverse(a[index])
    return result


def host_inverse(a):
    """Carrier inverse in a NumPy callback with a pivoted dense Schur complement."""
    return _host(_np_carrier_inverse, a, a)


def _np_factor_coefs(plan, a):
    """Host factor plus the root block's inverse, both solves' L/U ratios (``lu[tl] / lu[td]``,
    trans 0 and 1) and the diagonal the solves divide by, so the solves need no XLA
    gather-divide (slow at -O0) and no LAPACK call."""
    a = _np_factor(plan, a)
    root = a[..., plan.root_slots]
    rinv = np.linalg.inv(root) if plan.root_slots.size else root
    coefs = tuple(a[..., tl] / a[..., td] for tl, td, _ in plan.host_solves.values())
    return a, rinv, *coefs, a[..., _host_scale(plan)]


def _np_solve(plan, trans, coef, d, rinv, x):
    """One host solve on x (..., n+1, k) in the permuted numbering: the scatter form's
    levels around the root product (``rinv`` or its (conjugate) transpose) and the U scaling."""
    shape, n0, n = np.shape(x), plan.n0, plan.n
    xt, _ = _batch_last(x, shape[-2:])  # (n+1, k, nb)
    ct, _ = _batch_last(coef, np.shape(coef)[-1:])  # (C, nb)
    dt, _ = _batch_last(d, np.shape(d)[-1:])  # (n+1, nb)
    r = np.asarray(rinv).reshape(xt.shape[-1], n - n0, n - n0)  # same batch as x
    if trans == 2:
        np.conj(ct, out=ct)
        np.conj(dt, out=dt)
        r = np.conj(r)
    if trans:
        r = np.swapaxes(r, -1, -2)
    _, _, (pre, post) = plan.host_solves[min(trans, 1)]
    if trans:  # U^T first: pre-scale sparse rows by 1/u_rr
        xt /= dt[:, None]
    _np_levels(pre, ct, xt)
    if n0 < n:
        y = np.ascontiguousarray(np.moveaxis(xt[n0:n], -1, 0))  # (nb, m, k)
        xt[n0:n] = np.moveaxis(r @ y, 0, -1)
    if not trans:  # U last
        xt /= dt[:, None]
    _np_levels(post, ct, xt)
    return np.moveaxis(xt, -1, 0).reshape(shape)


def factor(plan: LUPlan, values, mode="auto"):
    """values (m_in,) -> (packed L\\U (nnz+2,), root LU (m, m), root perm (m,)).  vmap for batches.

    The host form returns five host factors instead: L\\U, the root inverse (m, m), the
    solve coefficients for trans 0 and 1 and the diagonal the solves divide by (n+1,)."""
    v = jnp.concatenate([values, jnp.zeros(1, values.dtype), jnp.ones(1, values.dtype)])
    a = v[plan.entry_map]
    mode = _mode(mode)
    if mode == "loop":
        a = _factor_loop(plan, a)
    elif mode == "host":
        m = plan.root_slots.shape[0]
        z = lambda *s: jax.ShapeDtypeStruct(s, a.dtype)  # noqa: E731
        shapes = (a, z(m, m), *(z(tl.size) for tl, _, _ in plan.host_solves.values()), z(plan.n + 1))
        return _host(lambda v: _np_factor_coefs(plan, v), shapes, a)
    elif mode == "elementwise":
        for den, tl, td, tu in plan.efactor:
            a = a / a[den] - jnp.sum(a[tl] / a[td] * a[tu], axis=-1)
    else:
        for l_num, l_den, t, tl, td, tu, _ in plan.ffactor:
            lv = a[l_num] / a[l_den]
            tv = a[t] - jnp.sum(a[tl] / a[td] * a[tu], axis=-1)
            a = _set(_set(a, l_num, lv), t, tv)
    if plan.root_slots.size:
        rlu, _, rperm = lax.linalg.lu(a[plan.root_slots])
    else:
        rlu, rperm = jnp.zeros((0, 0), a.dtype), jnp.zeros(0, jnp.int32)
    return a, rlu, rperm


def _run_e(ops, coef, x, offs, base):
    for ts, ci in ops:
        x = x - jnp.sum(coef[ci][..., None] * x[ts], axis=1)
    return x


def _run_s(ops, coef, x, offs, base):
    """x: (n+1, k) with a zero last row; coef: all coefficients, op i at offs[base+i]; the T
    rows of each level are written in place."""
    for i, (t, ts, tl, _td, _out) in enumerate(ops):
        c = coef[offs[base + i] : offs[base + i + 1]].reshape(tl.shape)
        x = _set(x, t, x[t] - jnp.sum(c[..., None] * x[ts], axis=1))
    return x


def solve(plan: LUPlan, factors, b, trans=0, mode="auto"):
    """Solve A x = b (trans 0), A^T x = b (1) or A^H x = b (2).  b: (n,) or (n, k)."""
    host = len(factors) == 5  # host factors: the whole solve is one callback
    if not host:
        lu, rlu, rperm = factors
        lu = jnp.conj(lu) if trans == 2 else lu
    vec = b.ndim == 1
    x = b[plan.order][:, None] if vec else b[plan.order]
    x = jnp.concatenate([x, jnp.zeros((1, x.shape[1]), x.dtype)], 0)
    if host:
        _, rinv, *coefs, d = factors
        x = _host(lambda c, d_, r, y: _np_solve(plan, trans, c, d_, r, y), x, coefs[min(trans, 1)], d, rinv, x)
        x = x[np.argsort(plan.order)]
        return x[:, 0] if vec else x
    mode = _mode(mode)
    ew = mode == "elementwise"
    pre, post = (plan.esolve if ew else plan.fsolve)[min(trans, 1)]
    tl, td, offs = plan.scoef[min(trans, 1)]
    coef = lu[tl] / lu[td]  # every L/U ratio of this solve, divided once
    run = _run_e if ew else _run_s
    if mode == "loop":
        lpre, lpost = loop_plan(plan)[1][min(trans, 1)]
        pre, post = (lpre,), (lpost,)

        def run(ops, coef, x, offs, base):
            return _solve_loop(ops[0], coef, x)

    n0, n = plan.n0, plan.n
    scale = np.full(n + 1, plan.nnz + 1, np.int32)
    scale[:n0] = plan.diag[:n0]
    if trans:  # U^T first: pre-scale sparse rows by 1/u_rr
        x = x / lu[scale][:, None]
    x = run(pre, coef, x, offs, 0)
    if n0 < n:
        x = jnp.concatenate([x[:n0], lu_solve(rlu, rperm, x[n0:n], trans), x[n:]], 0)
    if not trans:  # U last
        x = x / lu[scale][:, None]
    x = run(post, coef, x, offs, len(pre))[np.argsort(plan.order)]
    return x[:, 0] if vec else x


def pivot_stats(plan: LUPlan, factors, values):
    """Static-pivot health: min |u_kk| / max|A| over sparse and root pivots, and the
    growth max(|L\\U|) / max|A|."""
    lu = factors[0]
    if len(factors) == 5:  # host factors: factor the root again for these statistics only
        root = lu[..., plan.root_slots]
        rlu = _host(lambda r: _np_lu(r)[0], root, root) if plan.n0 < plan.n else None
    else:
        rlu = factors[1]
    amax = jnp.max(jnp.abs(values), axis=-1)
    piv = jnp.abs(lu[..., plan.diag[: plan.n0]])
    big = jnp.max(jnp.abs(lu[..., : plan.nnz]), axis=-1)
    if plan.n0 < plan.n:
        rd = jnp.abs(jnp.diagonal(rlu, axis1=-2, axis2=-1))
        piv = jnp.concatenate([piv, rd], axis=-1)
        big = jnp.maximum(big, jnp.max(jnp.abs(rlu), axis=(-2, -1)))
    return jnp.min(piv, axis=-1) / amax, big / amax
