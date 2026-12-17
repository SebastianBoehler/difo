#include "model.h"

#include <algorithm>

namespace difo {
void Model::reverse_signal(const State& state, Workspace& w, const Signal& st, const Carrier& cst,
                           const Cx* ct_sig, const double* ct_noise, Cx* c_bar, Int stride) const {
    // Transposes follow JAX's bilinear cotangent convention.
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
        const double t = st.noise[d] > 0 ? ct_noise[d * stride] * noise_scale / st.noise[d] : 0;
        if (t == 0) continue;
        const Cx* weights = st.weights.data() + d * ns;
        Cx* sel_grad = s_bar.data() + d * ns;
        // Re(w^H M w) depends on the Hermitian part of M, even for complex
        // designs that produce a non-Hermitian source matrix.
        m.multiply(st.mvals, weights, w.rhs.data());
        m.multiply(st.mvals, weights, mu.data(), hermitian);
        for (Int i = 0; i < ns; ++i) {
            w.rhs[i] = t * (w.rhs[i] + mu[i]);
            lam[i] = std::conj(weights[i]);
        }
        m.add_outer(w.noise_ct, lam.data(), weights, t);
        signal_lu.solve(s, st.factor, w.rhs.data(), mu.data(), w.work);
        for (Int i = 0; i < ns; ++i) sel_grad[i] = std::conj(mu[i]);
        s.add_outer(w.matrix_ct, lam.data(), mu.data(), -1);
    }
    for (Int i = 0; i < ns; ++i) w.rhs[i] = ct_sig[i * stride];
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
        const Cx* sel = state.phased_selectors.data() + d * ns;
        for (Int i = 0; i < nc; ++i) {
            Cx lower = std::conj(g[nc + i]);
            c_bar[i] += g[i] * sel[i] + lower * sel[nc + i];
            g[i] *= cst.solution[i];
            g[nc + i] = lower * cst.solution[i];
        }
    }
}

void Model::reverse_carrier(Workspace& w, const Carrier& st, const Cx* c_bar, Cx* p_bar, bool cx) const {
    w.x.resize(nc);
    carrier_lu.solve(a, st.factor, c_bar, w.x.data(), w.work, transpose);
    w.carrier_ct.resize(carrier_base.size());
    for (std::size_t i = 0; i < a.entries.size(); ++i) {
        auto [r, c] = a.entries[i];
        w.carrier_ct[carrier_matrix[i]] = -w.x[r] * st.solution[c];
    }
    for (std::size_t i = 0; i < carrier_rhs.size(); i += 2)
        w.carrier_ct[carrier_rhs[i]] = w.x[carrier_rhs[i + 1]];
    carrier_entries.adjoint(programs, st.p.data(), cx, w.carrier_ct, p_bar, w.tape);
}

void Model::reverse(const State& state, Workspace& w, const Cx* ct_c, const Cx* ct_sig,
                    const double* ct_noise, Cx* p_bar, bool cx, const Cx* stream, Readout* readout) const {
    DIFO_TIME(stat_adjoint_ns);
    const auto& carriers = state.carriers;
    const auto& signals = state.signals;
    std::fill_n(p_bar, np, Cx{});
    if (readout) {
        w.carrier_bar.assign(nc, {});
    } else {
        w.carrier_bar.resize(std::size_t(nc_rows) * nc);
        for (Int j = 0; j < nc; ++j)
            for (Int r = 0; r < nc_rows; ++r) w.carrier_bar[r * nc + j] = ct_c[j * nc_rows + r];
    }

    if (share_entries) {
        w.signal_const_ct.assign(signal_base.size(), {});
        w.noise_const_ct.assign(noise_base.size(), {});
        // prepare_stream already populated both tapes for this design.
        if (!stream) {
            signal_parameters(w.parameters, carriers[0], 0, cx);
            signal_entries.fill_tapes(programs, w.parameters.data(), cx, w.signal_parts);
            noise_entries.fill_tapes(programs, w.parameters.data(), cx, w.noise_parts);
        }
        w.signal_parts.reset_adjoint();
        w.noise_parts.reset_adjoint();
    }
    if (stream && nc_rows > 1) w.carrier_grad.assign(np, {});
    constexpr Cx derivative(0, 3.14159265358979323846 / 180);
    const Int start = readout ? readout->start : 0;
    const Int end = readout ? readout->end : sweep_rows;
    for (Int r = start; r < end; ++r) {
        const Int cidx = nc_rows == 1 ? 0 : r;
        const bool new_carrier = stream && nc_rows > 1 && r != start;
        if (new_carrier) run_carrier(state, w, w.streamed_carrier, stream, cidx, cx);
        const auto& carrier = new_carrier ? w.streamed_carrier : carriers[stream ? 0 : cidx];
        if (stream) run_signal(state, w, w.streamed_signal, carrier, r, cx);
        const auto& st = stream ? w.streamed_signal : signals[r];
        auto* c_bar = w.carrier_bar.data() + (readout ? 0 : cidx * nc);
        if (readout) {
            if (nc_rows > 1) std::fill_n(c_bar, nc, Cx{});
            readout->cotangents(w, st, carrier, c_bar, nc, ns, nd, sweep_rows);
            reverse_signal(state, w, st, carrier, w.loss_signal.data(), w.loss_noise.data(), c_bar, 1);
        } else {
            reverse_signal(state, w, st, carrier, ct_sig + r, ct_noise + (nd ? r : 0), c_bar, sweep_rows);
        }

        if (!stream) signal_parameters(w.parameters, carrier, r, cx);
        // During a hoisted sweep all active derivatives go to held operands.
        // Only the unplanned case needs a separate per-row gradient.
        const bool held = share_entries && signal_entries.width <= 32 && noise_entries.width <= 32;
        if (!held) w.grad_row.assign(np, {});
        const EntrySubset subset = !share_entries ? all_entries : (stream ? streamed_entries : swept_entries);
        signal_entries.adjoint(programs, w.parameters.data(), cx, w.signal_ct, w.grad_row.data(), w.tape, subset,
                               &w.signal_parts);
        noise_entries.adjoint(programs, w.parameters.data(), cx, w.noise_ct, w.grad_row.data(), w.tape, subset,
                              &w.noise_parts);
        if (share_entries) {
            for (Int i : signal_entries.constant_slots) w.signal_const_ct[i] += w.signal_ct[i];
            for (Int i : noise_entries.constant_slots) w.noise_const_ct[i] += w.noise_ct[i];
        }
        if (!held) {
            if (nc_rows == 1 || r == 0) for (Int i : signal_changing) w.grad_row[i] = {};
            for (Int i : carrier_changing) w.grad_row[i] = {};
            for (Int i = 0; i < np; ++i) p_bar[i] += w.grad_row[i];
        }

        for (std::size_t i = 0; i < phases.size(); i += 2) {
            Int slot = phases[i];
            Cx g = w.selector_ct[slot] * selectors[slot] * derivative * state.phase_values[i / 2];
            p_bar[phases[i + 1]] += cx ? g : Cx(g.real());
        }
        if (stream && nc_rows > 1) reverse_carrier(w, carrier, c_bar, w.carrier_grad.data(), cx);
    }

    w.grad_row.assign(np, {});
    if (share_entries) {
        signal_parameters(w.parameters, carriers[0], 0, cx);
        const Cx* p = w.parameters.data();
        signal_entries.adjoint(programs, p, cx, w.signal_const_ct, w.grad_row.data(), w.tape, constant_entries);
        noise_entries.adjoint(programs, p, cx, w.noise_const_ct, w.grad_row.data(), w.tape, constant_entries);
        signal_entries.adjoint_held(programs, cx, w.grad_row.data(), w.signal_parts);
        noise_entries.adjoint_held(programs, cx, w.grad_row.data(), w.noise_parts);
        for (Int i : signal_changing) w.grad_row[i] = {};
    }
    if (stream && nc_rows > 1) {
        w.grad_row.swap(w.carrier_grad);
    } else {
        for (Int r = 0; r < nc_rows; ++r)
            reverse_carrier(w, carriers[r], w.carrier_bar.data() + r * nc, w.grad_row.data(), cx);
    }
    for (Int i : carrier_changing) w.grad_row[i] = {};
    for (Int i = 0; i < np; ++i) p_bar[i] += w.grad_row[i];
}

void Model::prepare_stream(Lane& lane, const Cx* p, bool cx, Int start) const {
    auto& [state, w] = lane;
    prepare(state, p);
    state.carriers.resize(1);
    run_carrier(state, w, state.carriers[0], p, nc_rows == 1 ? 0 : start, cx);
    prepare_entries(state, w, state.carriers[0], cx);
}

void Model::reverse_stream(Lane& lane, const Cx* p, const Cx* ct_c, const Cx* ct_sig,
                           const double* ct_noise, Cx* p_bar, bool cx) const {
    prepare_stream(lane, p, cx, 0);
    reverse(lane.state, lane.scratch, ct_c, ct_sig, ct_noise, p_bar, cx, p);
}

}
