#include "model.h"

#include <algorithm>

namespace dff {
void Model::reverse_signal(const Signal& st, const Carrier& cst, const Cx* ct_sig,
                           const double* ct_noise, Cx* c_bar, Int row) {
    // Transposes follow JAX's bilinear cotangent convention. The noise forward
    // solves use S^H, so their adjoints use S^T and conj(S), respectively.
    auto& w = scratch;
    w.rhs.resize(ns);
    w.x.resize(ns);
    w.y.resize(ns);
    w.matrix_ct.assign(s.entries.size(), {});
    w.noise_ct.assign(m.entries.size(), {});
    w.selector_ct.assign(std::size_t(nd) * ns, {});
    auto& s_bar = w.selector_ct;
    auto& lam = w.x;
    auto& mu = w.y;
    for (Int d = 0; d < nd; ++d) {
        const double t = st.noise[d] > 0 ? ct_noise[d * sweep_rows + row] * noise_scale / st.noise[d] : 0;
        if (t == 0) continue;
        const Cx* sel = st.selectors.data() + d * ns;
        const Cx* cv = st.covariance.data() + d * ns;
        const Cx* weights = st.weights.data() + d * ns;
        Cx* sel_grad = s_bar.data() + d * ns;
        for (Int i = 0; i < ns; ++i) {
            w.rhs[i] = t * std::conj(sel[i]);
            sel_grad[i] = t * std::conj(cv[i]);
        }
        signal_lu.solve(s, st.factor, w.rhs.data(), lam.data(), w.work, transpose);
        s.add_outer(w.matrix_ct, lam.data(), cv, -1);
        m.add_outer(w.noise_ct, lam.data(), weights, 1);
        m.multiply(st.mvals, lam.data(), w.rhs.data(), transpose);
        for (Cx& v : w.rhs) v = std::conj(v);
        signal_lu.solve(s, st.factor, w.rhs.data(), mu.data(), w.work);
        for (Int i = 0; i < ns; ++i) {
            mu[i] = std::conj(mu[i]);
            sel_grad[i] += mu[i];
        }
        s.add_outer(w.matrix_ct, weights, mu.data(), -1, true);
    }
    for (Int i = 0; i < ns; ++i) w.rhs[i] = ct_sig[i * sweep_rows + row];
    if (std::any_of(w.rhs.begin(), w.rhs.end(), [](Cx v) { return v != Cx{}; })) {
        signal_lu.solve(s, st.factor, w.rhs.data(), lam.data(), w.work, transpose);
        s.add_outer(w.matrix_ct, lam.data(), st.solution.data(), -1);
    } else {
        std::fill(lam.begin(), lam.end(), Cx{});
    }

    auto& entry_ct = w.signal_ct;
    entry_ct.assign(signal_base.size(), {});
    for (std::size_t i = 0; i < signal_matrix.size(); ++i) entry_ct[signal_matrix[i]] = w.matrix_ct[i];
    for (std::size_t i = 0; i < signal_rhs.size(); i += 2) entry_ct[signal_rhs[i]] = lam[signal_rhs[i + 1]];
    for (std::size_t i = 0; i < entry_ct.size(); ++i)
        if (signal_conj[i]) entry_ct[i] = std::conj(entry_ct[i]);
    for (std::size_t i = 0; i < placements.size(); i += 2) {
        Int slot = placements[i], j = placements[i + 1];
        c_bar[j] -= entry_ct[slot] * st.pre[i / 2];
        entry_ct[slot] *= -cst.solution[j];
    }
    for (Int d = 0; d < nd; ++d) {
        Cx* g = s_bar.data() + d * ns;
        const Cx* sel = phased_selectors.data() + d * ns;
        for (Int i = 0; i < nc; ++i) {
            Cx lower = std::conj(g[nc + i]);
            c_bar[i] += g[i] * sel[i] + lower * sel[nc + i];
            g[i] *= cst.solution[i];
            g[nc + i] = lower * cst.solution[i];
        }
    }
}

void Model::reverse_carrier(const Carrier& st, const Cx* c_bar, Cx* p_bar, bool cx) {
    auto& w = scratch;
    w.x.resize(nc);
    solve_carrier(st, c_bar, w.x.data(), transpose);
    w.carrier_ct.resize(std::size_t(nc) * (nc + 1));
    for (Int i = 0; i < nc; ++i) {
        Cx* v = w.carrier_ct.data() + i * (nc + 1);
        for (Int j = 0; j < nc; ++j) v[j] = -w.x[i] * st.solution[j];
        v[nc] = w.x[i];
    }
    carrier_entries.adjoint(programs, st.p.data(), cx, w.carrier_ct, p_bar, w.tape);
}

void Model::reverse(const Cx* ct_c, const Cx* ct_sig, const double* ct_noise, Cx* p_bar, bool cx) {
    auto& w = scratch;
    std::fill_n(p_bar, np, Cx{});
    w.carrier_bar.resize(std::size_t(nc_rows) * nc);
    for (Int j = 0; j < nc; ++j)
        for (Int r = 0; r < nc_rows; ++r) w.carrier_bar[r * nc + j] = ct_c[j * nc_rows + r];

    if (share_entries) {
        w.signal_const_ct.assign(signal_base.size(), {});
        w.noise_const_ct.assign(noise_base.size(), {});
    }
    constexpr Cx derivative(0, 3.14159265358979323846 / 180);
    for (Int r = 0; r < sweep_rows; ++r) {
        const Int cidx = nc_rows == 1 ? 0 : r;
        const auto& st = signals[r];
        reverse_signal(st, carriers[cidx], ct_sig, ct_noise, w.carrier_bar.data() + cidx * nc, r);

        w.grad_row.assign(np, {});
        const EntrySubset subset = share_entries ? swept_entries : all_entries;
        signal_entries.adjoint(programs, st.p.data(), cx, w.signal_ct, w.grad_row.data(), w.tape, subset);
        noise_entries.adjoint(programs, st.p.data(), cx, w.noise_ct, w.grad_row.data(), w.tape, subset);
        if (share_entries) {
            for (std::size_t i = 0; i < w.signal_ct.size(); ++i) w.signal_const_ct[i] += w.signal_ct[i];
            for (std::size_t i = 0; i < w.noise_ct.size(); ++i) w.noise_const_ct[i] += w.noise_ct[i];
        }
        if (nc_rows == 1 || r == 0) for (Int i : signal_changing) w.grad_row[i] = {};
        for (Int i : carrier_changing) w.grad_row[i] = {};
        for (Int i = 0; i < np; ++i) p_bar[i] += w.grad_row[i];

        for (std::size_t i = 0; i < phases.size(); i += 2) {
            Int slot = phases[i];
            Cx g = w.selector_ct[slot] * selectors[slot] * derivative * phase_values[i / 2];
            p_bar[phases[i + 1]] += cx ? g : Cx(g.real());
        }
    }

    w.grad_row.assign(np, {});
    if (share_entries) {
        const Cx* p = signals[0].p.data();
        signal_entries.adjoint(programs, p, cx, w.signal_const_ct, w.grad_row.data(), w.tape, constant_entries);
        noise_entries.adjoint(programs, p, cx, w.noise_const_ct, w.grad_row.data(), w.tape, constant_entries);
        for (Int i : signal_changing) w.grad_row[i] = {};
    }
    for (Int r = 0; r < nc_rows; ++r)
        reverse_carrier(carriers[r], w.carrier_bar.data() + r * nc, w.grad_row.data(), cx);
    for (Int i : carrier_changing) w.grad_row[i] = {};
    for (Int i = 0; i < np; ++i) p_bar[i] += w.grad_row[i];
}

void Model::backward(int batch, bool cx, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                     const double* ct_noise, Cx* gradient) {
    const std::lock_guard<std::mutex> lock(mutex);
    // Start with the design just evaluated by forward, so its factorization can be reused.
    while (batch-- > 0) {
        const auto design = static_cast<std::size_t>(batch);
        run(p + design * np, cx);
        reverse(ct_c + design * nc * nc_rows, ct_sig + design * ns * sweep_rows,
                ct_noise + design * nd * sweep_rows, gradient + design * np, cx);
    }
}
}
