"""Fused CPU engine: differometor's simulate and VJP as host callbacks.

The traced programs then hold only the parameter insertion, the linking functions and two
callbacks, which removes nearly all trace, lowering and compile time on CPU. The native
kernel also supports carrier sweeps. The NumPy kernel handles one carrier row and any
number of signal rows. Both use the same model:

* carrier: dense ``A c = b``;
* signal: static-pattern sparse LU;
* every solve refined on a double-double residual until each component has settled
  (``_compensated``; the native kernel runs the same algorithm);
* noise: ``W = S^-H s``, ``cov = S^-1 (M W)``, ``noise = sqrt(2 K sum Re(cov conj(s)))``.

The reverse pass is the adjoint of each step (JAX's linear-transpose convention for complex
values). Both backends take component derivatives from the same formulas.
"""

from __future__ import annotations

import numpy as np

from . import _compensated as K
from . import _host_entries as H
from . import _profile
from . import _sparselu as SL
from ._entries import make_entry_plan
from ._lru import LRU, frozen
from ._native_plan import winners
from .components import F0, H_PLANCK, UNIT_VACUUM

_K = UNIT_VACUUM * H_PLANCK * F0 * 0.25
_MAX_REFINE = 10  # refinement steps at most (each solve stops once settled)


def _native_supported(a):
    from . import _native

    if _profile.device() == "metal":
        if not _native.supports(a):
            raise ValueError("Metal needs one carrier row or one signal row and static detector dimensions")
        return True
    return _native.available() and _native.supports(a)


class _Entries:
    """One matrix's component evaluations: ``eval`` (R, P) -> (R, M) and its transpose."""

    def __init__(self, a, prefix, indices_key, shape, changing):
        plan = make_entry_plan(
            a[f"{prefix}_function_input_indices"],
            a[f"{prefix}_function_indices"],
            a[f"{prefix}_output_indices"],
            a[indices_key],
            shape,
            changing,
        )
        self.size = plan.gather.size
        self.keep = winners(plan.rows * shape[1] + plan.cols)
        self.rows, self.cols = plan.rows[self.keep], plan.cols[self.keep]
        self.groups = tuple(H._groups(plan))
        self.tgroups = tuple(
            (
                g,
                H._Reduction.from_indices(g.output * g.inputs.shape[0] + g.entry),
                tuple(H._Reduction.from_indices(i) for i in g.inputs.T),
            )
            for g in self.groups
        )

    def eval(self, p):
        return H._evaluate(self.groups, (p.shape[0], self.size), p)[:, self.keep]

    def vjp(self, p, ct_kept):
        ct = np.zeros((p.shape[0], self.size), np.complex128)
        ct[:, self.keep] = ct_kept
        return H._transpose(self.tgroups, p, ct)


class _Pattern:
    """Static sparsity pattern (row, col) with sorted-segment mat-vecs in both directions."""

    def __init__(self, rows, cols, n):
        self.rows, self.cols, self.n = rows, cols, n
        self._fwd = self._segments(rows)
        self._tr = self._segments(cols)

    @staticmethod
    def _segments(keys):
        order = np.argsort(keys, kind="stable")
        targets, counts = np.unique(keys[order], return_counts=True)
        return order, targets, counts.cumsum() - counts

    def _apply(self, seg, vals, x, src):
        order, targets, starts = seg
        products = vals[:, order] * x[:, src[order]]
        y = np.zeros((vals.shape[0], self.n), np.complex128)
        y[:, targets] = np.add.reduceat(products, starts, axis=1)
        return y

    def matvec(self, vals, x):  # (R, nz), (R, n) -> A x
        return self._apply(self._fwd, vals, x, self.cols)

    def rmatvec(self, vals, x):  # A^T x
        return self._apply(self._tr, vals, x, self.rows)

    def outer(self, u, v):  # values of u v^T on the pattern, (R, nz)
        return u[:, self.rows] * v[:, self.cols]


class _SparseLU:
    def __init__(self, pattern: _Pattern):
        self.p = pattern
        self.plan = SL.make_lu_plan(pattern.n, pattern.rows, pattern.cols)
        self.order = self.plan.order
        self.back = np.argsort(self.order)
        n = pattern.n
        self.rows = (K.Rows(pattern.rows, pattern.cols, n), K.Rows(pattern.cols, pattern.rows, n))

    def factor(self, vals):
        v = np.concatenate([vals, np.zeros((vals.shape[0], 1)), np.ones((vals.shape[0], 1))], axis=1)
        _, rinv, c0, c1, d = SL._np_factor_coefs(self.plan, v[:, self.plan.entry_map])
        return vals, rinv, (c0, c1), d

    def _solve(self, f, b, trans):
        _, rinv, coefs, d = f
        x = np.concatenate([b[:, self.order], np.zeros((b.shape[0], 1))], axis=1)[:, :, None]
        x = SL._np_solve(self.plan, trans, coefs[min(trans, 1)], d, rinv, x)
        return x[:, : self.p.n, 0][:, self.back]

    def solve(self, f, b, trans=0):
        """A x = b (0), A^T x = b (1), A^H x = b (2) for b (R, n), refined on a compensated
        residual until settled (``_compensated.refine``)."""
        rows = self.rows[min(trans, 1)]
        prepared = rows.prepare(f[0], conj=trans == 2)

        def residual(rhs, hi, lo):
            return rows.residual(prepared, rhs, hi, lo)

        return K.refine(lambda r: self._solve(f, r, trans), residual, b, _MAX_REFINE)[0]


def _dense_solve(a, b, rows):
    """``a x = b`` (dense ``a``, ``rows``: the ``K.Rows`` of its nonzeros), refined on a
    compensated residual until settled."""
    prepared = rows.prepare(a[rows.rows, rows.cols])

    def residual(rhs, hi, lo):
        return rows.residual(prepared, rhs, hi, lo)

    return K.refine(lambda r: np.linalg.solve(a, r), residual, b, _MAX_REFINE)[0]


class Context:
    """Static plans for one set of build arrays; ``forward`` and ``backward`` run on the host."""

    def __init__(self, a):
        self._native = None
        self.ns = a["signal_matrix"].shape[0]
        self.carrier_rows = 1
        if _native_supported(a):
            if _profile.device() == "metal":
                from .metal.context import Context as Solver
            else:
                from ._native import Context as Solver

            self._native = Solver(a)
            self.nc, self.R, self.D = self._native.nc, self._native.R, self._native.D
            self.carrier_rows = self._native.carrier_rows
            self.complex_sweep = self._native.complex_sweep
            return

        n_sig = self.ns
        self.cci = np.asarray(a["carrier_changing_parameter_indices"])
        self.ccv = np.asarray(a["carrier_changing_values"])[:, 0]
        self.sci = np.asarray(a["signal_changing_parameter_indices"])
        self.scv = np.asarray(a["signal_changing_values"]).T  # (R, SCP)
        self.R = self.scv.shape[0]
        self.complex_sweep = bool(np.any(np.imag(self.ccv) != 0) or np.any(np.imag(self.scv) != 0))

        cm = np.asarray(a["carrier_matrix"]).astype(np.complex128)
        self.cm = cm
        self.nc = cm.shape[0]
        self.car = _Entries(a, "carrier", "carrier_matrix_indices", cm.shape, self.cci)
        nc = self.nc
        static = cm[:, :nc] != 0
        inside = self.car.cols < nc
        static[self.car.rows[inside], self.car.cols[inside]] = True
        r, c = np.nonzero(static)
        self.carrier_pattern = (K.Rows(r, c, nc), K.Rows(c, r, nc))
        sm = np.asarray(a["signal_matrix"]).astype(np.complex128)
        self.sig = _Entries(a, "signal", "signal_matrix_indices", sm.shape, self.sci)
        nm = np.asarray(a["noise_matrix"]).astype(np.complex128)
        self.noi = _Entries(a, "noise", "noise_system_matrix_indices", nm.shape, self.sci)

        # Signal augmented pattern: base nonzeros, component entries and carrier-scaled entries.
        pr, pc = np.asarray(a["signal_carrier_placing_indices"])
        width = sm.shape[1]
        base = np.flatnonzero(sm.ravel() != 0)
        flat = np.unique(np.concatenate([base, self.sig.rows * width + self.sig.cols, pr * width + pc]))
        rows, cols = np.divmod(flat, width)
        where = {f: i for i, f in enumerate(flat)}
        self.s_base = sm.ravel()[flat]
        self.s_entry = np.array([where[f] for f in self.sig.rows * width + self.sig.cols], np.int64)
        place = winners(pr * width + pc)
        self.p_slot = np.array([where[f] for f in (pr * width + pc)[place]], np.int64)
        self.p_carrier = np.asarray(a["signal_carrier_indices"]).ravel()[place]
        n = self.nc
        self.conj = (
            ((rows >= n) & (rows < 2 * n) & (cols >= n) & (cols < 2 * n))
            | ((rows >= 2 * n) & (cols < n))
            | ((rows >= n) & (rows < 2 * n) & (cols >= 2 * n))
        )
        self.mat = np.flatnonzero(cols < n_sig)
        self.rhs = np.flatnonzero(cols == n_sig)
        self.rhs_rows = rows[self.rhs]
        self.S = _Pattern(rows[self.mat], cols[self.mat], n_sig)
        self.lu = _SparseLU(self.S)

        # Noise source pattern.
        nwidth = nm.shape[1]
        nflat = np.unique(np.concatenate([np.flatnonzero(nm.ravel() != 0), self.noi.rows * nwidth + self.noi.cols]))
        nwhere = {f: i for i, f in enumerate(nflat)}
        self.n_base = nm.ravel()[nflat]
        self.n_entry = np.array([nwhere[f] for f in self.noi.rows * nwidth + self.noi.cols], np.int64)
        self.M = _Pattern(*np.divmod(nflat, nwidth), nm.shape[0])

        nsv = np.asarray(a["noise_selection_vectors"]).astype(np.complex128)
        self.nsv = nsv[:, 0, :]  # (D, N)
        self.D = nsv.shape[0]
        self.qpi = np.asarray(a["qhd_parameter_indices"]).ravel()
        self.qpl = np.asarray(a["qhd_placing_indices"]).reshape(-1, 3)
        self._last = None

    # ------------------------------------------------------------------ forward
    def _carrier_solve(self, A, b, trans=0):
        return _dense_solve(A.T if trans else A, b, self.carrier_pattern[1 if trans else 0])

    @staticmethod
    def _noise_sum(cov, s):
        return np.sum(np.real(cov * np.conj(s)), axis=1)

    def _run(self, p0):
        p0 = np.asarray(p0)
        key = p0.tobytes()
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        st = {}
        pc = p0[None].copy()
        if self.complex_sweep and not np.iscomplexobj(pc):
            pc = pc.astype(np.complex128)
        pc[0, self.cci] = self.ccv if np.iscomplexobj(pc) else self.ccv.real
        ac = self.cm.copy()
        ac[self.car.rows, self.car.cols] = self.car.eval(pc)[0]
        A, b = ac[:, :-1], ac[:, -1]
        c = self._carrier_solve(A, b)

        ps = np.repeat(pc, self.R, axis=0)
        ps[:, self.sci] = self.scv if np.iscomplexobj(ps) else self.scv.real
        v = np.broadcast_to(self.s_base, (self.R, self.s_base.size)).copy()
        v[:, self.s_entry] = self.sig.eval(ps)
        vpre = v[:, self.p_slot].copy()
        v[:, self.p_slot] = -vpre * c[self.p_carrier]
        v = np.where(self.conj, np.conj(v), v)
        svals = v[:, self.mat]
        bs = np.zeros((self.R, self.S.n), np.complex128)
        bs[:, self.rhs_rows] = v[:, self.rhs]
        f = self.lu.factor(svals)
        sig = self.lu.solve(f, bs)

        phase = np.exp(1j * (p0[self.qpi] * (np.pi / 180)))
        sel = self.nsv.copy()
        if self.qpl.size:
            sel[self.qpl[:, 0], self.qpl[:, 2]] *= phase
        n = self.nc
        s = sel.copy()
        s[:, :n] = sel[:, :n] * c
        s[:, n : 2 * n] = np.conj(sel[:, n : 2 * n] * c)

        mvals = np.broadcast_to(self.n_base, (self.R, self.n_base.size)).copy()
        mvals[:, self.n_entry] = self.noi.eval(ps)
        W, cov, noise = [], [], []
        for d in range(self.D):
            w = self.lu.solve(f, np.broadcast_to(s[d], (self.R, self.S.n)), trans=2)
            cv = self.lu.solve(f, self.M.matvec(mvals, w))
            W.append(w)
            cov.append(cv)
            noise.append(np.sqrt(2 * self._noise_sum(cv, s[d]) * _K))
        noise = np.stack(noise) if noise else np.empty((0, self.R), np.float64)
        st.update(
            pc=pc,
            A=A,
            c=c,
            ps=ps,
            vpre=vpre,
            f=f,
            sig=sig,
            sel=sel,
            s=s,
            phase=phase,
            mvals=mvals,
            W=W,
            cov=cov,
            noise=noise,
        )
        self._last = (key, st)
        return st

    def forward(self, p0):
        if self._native is not None:
            return self._native.forward(p0)
        st = self._run(p0)
        return st["c"][:, None].copy(), st["sig"].T.copy(), st["noise"].copy()

    # ------------------------------------------------------------------ reverse
    def backward(self, p0, ct_c, ct_sig, ct_noise):
        if self._native is not None:
            return self._native.backward(p0, ct_c, ct_sig, ct_noise)
        st = self._run(p0)
        c, f, s, sel = st["c"], st["f"], st["s"], st["sel"]
        n, R = self.nc, self.R
        ct_sig = np.asarray(ct_sig).T  # (R, N)
        ct_noise = np.asarray(ct_noise).reshape(self.D, R)

        s_bar = np.zeros_like(s)
        sv_bar = np.zeros((R, self.S.rows.size), np.complex128)
        m_bar = np.zeros((R, self.M.rows.size), np.complex128)
        for d in range(self.D):
            noise = st["noise"][d]
            with np.errstate(divide="ignore", invalid="ignore"):
                t_bar = np.where(noise > 0, ct_noise[d] * _K / noise, 0.0)  # (R,)
            cov, w = st["cov"][d], st["W"][d]
            cov_bar = t_bar[:, None] * np.conj(s[d])[None]
            s_bar[d] += np.sum(t_bar[:, None] * np.conj(cov), axis=0)
            lam = self.lu.solve(f, cov_bar, trans=1)  # src_bar
            sv_bar -= self.S.outer(lam, cov)
            m_bar += self.M.outer(lam, w)
            w_bar = self.M.rmatvec(st["mvals"], lam)
            mu = np.conj(self.lu.solve(f, np.conj(w_bar), trans=0))  # conj(S)^-1 w_bar
            s_bar[d] += mu.sum(axis=0)
            sv_bar -= np.conj(w)[:, self.S.rows] * np.conj(mu)[:, self.S.cols]

        lam = self.lu.solve(f, ct_sig, trans=1)
        sv_bar -= self.S.outer(lam, st["sig"])
        t_bar = np.zeros((R, self.s_base.size), np.complex128)
        t_bar[:, self.mat] = sv_bar
        t_bar[:, self.rhs] = lam[:, self.rhs_rows]
        t_bar = np.where(self.conj, np.conj(t_bar), t_bar)

        c_bar = np.asarray(ct_c)[:, 0].astype(np.complex128)
        placed = t_bar[:, self.p_slot]
        np.add.at(c_bar, self.p_carrier, -np.sum(placed * st["vpre"], axis=0))
        t_bar[:, self.p_slot] = -placed * c[self.p_carrier]

        ps_bar = self.sig.vjp(st["ps"], t_bar[:, self.s_entry])
        ps_bar = ps_bar + self.noi.vjp(st["ps"], m_bar[:, self.n_entry])
        ps_bar[:, self.sci] = 0
        pc_bar = ps_bar.sum(axis=0, keepdims=True)

        # s from sel and c
        sel_bar = np.zeros_like(sel)
        sel_bar[:, 2 * n :] = s_bar[:, 2 * n :]
        sel_bar[:, :n] = s_bar[:, :n] * c
        c_bar += np.sum(s_bar[:, :n] * sel[:, :n], axis=0)
        x_bar = np.conj(s_bar[:, n : 2 * n])
        sel_bar[:, n : 2 * n] = x_bar * c
        c_bar += np.sum(x_bar * sel[:, n : 2 * n], axis=0)

        lam_c = self._carrier_solve(st["A"], c_bar, trans=1)
        ac_bar = np.concatenate([-np.outer(lam_c, c), lam_c[:, None]], axis=1)
        pc_bar = pc_bar + self.car.vjp(st["pc"], ac_bar[self.car.rows, self.car.cols][None])
        pc_bar[0, self.cci] = 0
        p_bar = pc_bar[0]

        if self.qpl.size:
            nsv0 = self.nsv[self.qpl[:, 0], self.qpl[:, 2]]
            phase_bar = sel_bar[self.qpl[:, 0], self.qpl[:, 2]] * nsv0
            phase_bar = phase_bar * 1j * np.pi / 180 * st["phase"]
            np.add.at(p_bar, self.qpi, phase_bar if np.iscomplexobj(p_bar) else phase_bar.real)
        return p_bar if np.iscomplexobj(p0) else np.ascontiguousarray(p_bar.real)


_CONTEXTS = LRU(16)


def applicable(a, *, native_only=False) -> bool:
    return _native_supported(a) or (
        not native_only
        and np.shape(a["carrier_changing_values"])[1] == 1
        and np.ndim(a["noise_selection_vectors"]) == 3
        and np.shape(a["noise_selection_vectors"])[1] == 1
    )


def _context(a):
    key = _profile.device() == "metal", tuple((name, id(value)) for name, value in sorted(a.items()))
    hit = _CONTEXTS.get(key)
    if hit is None:
        hit = _CONTEXTS[key] = (Context(a), frozen(a.values()))  # keep ids alive
    return hit[0]


def fused_simulate(x, a, *, differentiable=False):
    from ._fused_jax import simulate

    return simulate(x, a, _context(a), differentiable=differentiable)
