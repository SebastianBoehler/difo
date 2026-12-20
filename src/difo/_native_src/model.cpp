#include "model.h"
#include "workers.h"

#include <algorithm>
#include <stdexcept>

namespace difo {
namespace {
constexpr double radians = 3.14159265358979323846 / 180;

std::vector<Int> positions(Buffer<Int> flat, Int n, bool rhs) {
    std::vector<Int> result;
    for (std::size_t j = 0; j < flat.size; ++j)
        if ((flat.data[j] % (n + 1) == n) == rhs) result.push_back(static_cast<Int>(j));
    return result;
}

std::vector<Int> matrix_positions(Buffer<Int> flat, const std::vector<Int>& indices) {
    std::vector<Int> result;
    result.reserve(indices.size());
    for (Int j : indices) result.push_back(flat.data[j]);
    return result;
}

std::vector<Int> rhs_positions(Buffer<Int> flat, Int n) {
    std::vector<Int> result;
    for (Int slot : positions(flat, n, true)) {
        result.push_back(slot);
        result.push_back(flat.data[slot] / (n + 1));
    }
    return result;
}

void apply_parameters(Vec& p, const std::vector<Int>& indices, const Vec& values, Int row, bool cx) {
    for (std::size_t i = 0; i < indices.size(); ++i) {
        Cx v = values[row * indices.size() + i];
        p[indices[i]] = cx ? v : Cx(v.real());
    }
}

bool conjugate_slot(Int r, Int c, Int n) {
    return (r >= n && r < 2 * n && c >= n) || (r >= 2 * n && c < n);
}
}

Model::Model(const ModelSpec& spec)
    : np(spec.parameters), nc(spec.carrier_size), ns(spec.signal_size), nd(spec.detector_count),
      nc_rows(spec.carrier_rows), ns_rows(spec.signal_rows), sweep_rows(std::max(nc_rows, ns_rows)),
      noise_scale(spec.noise_scale), share_entries(nc_rows == 1 && ns_rows > 1),
      carrier_entries(spec.carrier_entries), signal_entries(spec.signal_entries), noise_entries(spec.noise_entries),
      carrier_changing(spec.carrier_changing.copy()), signal_changing(spec.signal_changing.copy()),
      placements(spec.placements.copy()), phases(spec.phases.copy()),
      carrier_rhs(rhs_positions(spec.carrier_positions, nc)),
      signal_rhs(rhs_positions(spec.signal_positions, ns)),
      carrier_matrix(positions(spec.carrier_positions, nc, false)),
      signal_matrix(positions(spec.signal_positions, ns, false)),
      carrier_values(spec.carrier_values.copy()), signal_values(spec.signal_values.copy()),
      carrier_base(spec.carrier_base.copy()), signal_base(spec.signal_base.copy()),
      noise_base(spec.noise_base.copy()), selectors(spec.selectors.copy()),
      a(nc, matrix_positions(spec.carrier_positions, carrier_matrix), nc + 1),
      s(ns, matrix_positions(spec.signal_positions, signal_matrix), ns + 1),
      m(ns, spec.noise_positions.copy(), ns), carrier_lu(a), signal_lu(s) {
    if (nc_rows < 1 || ns_rows < 1 || (nc_rows > 1 && ns_rows > 1) || ns < 2 * nc)
        throw std::invalid_argument("Incompatible carrier and signal sweep shapes");
    for (std::size_t i = 0; i < spec.programs.size; ++i) programs.emplace_back(spec.programs.data[i]);
    if (share_entries) {
        // A frequency sweep re-evaluates only what depends on the swept parameters.
        signal_entries.hoist(programs, signal_changing);
        noise_entries.hoist(programs, signal_changing);
    }
    for (std::size_t i = 0; i < signal_base.size(); ++i) {
        Int flat = spec.signal_positions.data[i];
        signal_conj.push_back(conjugate_slot(flat / (ns + 1), flat % (ns + 1), nc));
    }
}

void Model::run_carrier(const State& state, Workspace& scratch, Carrier& st,
                        const Cx* p, Int sweep, bool cx) const {
    st.p.assign(p, p + np);
    apply_parameters(st.p, carrier_changing, carrier_values, sweep, cx);
    auto& ac = scratch.entries;
    ac = carrier_base;
    {
        DIFO_TIME(stat_entries_ns);
        carrier_entries.evaluate(programs, st.p.data(), cx, ac, scratch.tape);
    }
    st.factor.original.resize(a.entries.size());
    for (std::size_t i = 0; i < a.entries.size(); ++i) st.factor.original[i] = ac[carrier_matrix[i]];
    {
        DIFO_TIME(stat_factor_ns);
        carrier_lu.factor(a, st.factor, scratch.dense_matrix);
    }
    if (st.factor.full_dense) stat_dense.fetch_add(1, std::memory_order_relaxed);
    auto& rhs = scratch.rhs;
    rhs.assign(nc, {});
    for (std::size_t i = 0; i < carrier_rhs.size(); i += 2) rhs[carrier_rhs[i + 1]] = ac[carrier_rhs[i]];
    st.solution.resize(nc);
    {
        DIFO_TIME(stat_solve_ns);
        carrier_lu.solve(a, st.factor, rhs.data(), st.solution.data(), scratch.work);
    }
    stat_carrier_refine.fetch_add(st.factor.last_steps, std::memory_order_relaxed);

    st.selectors = state.phased_selectors;
    for (Int d = 0; d < nd; ++d) {
        auto* sel = st.selectors.data() + d * ns;
        for (Int i = 0; i < nc; ++i) {
            sel[i] *= st.solution[i];
            sel[nc + i] = std::conj(sel[nc + i] * st.solution[i]);
        }
    }
}

void Model::signal_parameters(Vec& p, const Carrier& cst, Int row, bool cx) const {
    // A frequency sweep visits rows in order and replaces the same slots each time.
    if (nc_rows > 1 || row == 0) p = cst.p;
    // Upstream expand_parameters replaces just the first row after a carrier sweep.
    if (nc_rows == 1 || row == 0) apply_parameters(p, signal_changing, signal_values, row, cx);
}

void Model::assemble_signal(const State& state, Workspace& scratch, Signal& st,
                            const Carrier& cst, Int row, bool cx) const {
    auto& p = scratch.parameters;
    signal_parameters(p, cst, row, cx);
    auto& tape = scratch.tape;
    auto& v = scratch.entries;
    v = share_entries ? state.signal_const : signal_base;
    {
        DIFO_TIME(stat_entries_ns);
        signal_entries.evaluate(programs, p.data(), cx, v, tape, share_entries ? &state.signal_const : nullptr,
                                false, &scratch.signal_parts);
    }
    st.pre.resize(placements.size() / 2);
    for (std::size_t i = 0; i < placements.size(); i += 2) {
        Int slot = placements[i], j = placements[i + 1];
        st.pre[i / 2] = v[slot];
        v[slot] *= -cst.solution[j];
    }
    for (std::size_t i = 0; i < v.size(); ++i) if (signal_conj[i]) v[i] = std::conj(v[i]);
    st.factor.original.resize(signal_matrix.size());
    for (std::size_t i = 0; i < signal_matrix.size(); ++i) st.factor.original[i] = v[signal_matrix[i]];
    auto& b = scratch.rhs;
    b.assign(ns, {});
    for (std::size_t i = 0; i < signal_rhs.size(); i += 2) b[signal_rhs[i + 1]] = v[signal_rhs[i]];
}

void Model::run_signal(const State& state, Workspace& scratch, Signal& st,
                       const Carrier& cst, Int row, bool cx) const {
    assemble_signal(state, scratch, st, cst, row, cx);
    auto& p = scratch.parameters;
    auto& tape = scratch.tape;
    auto& b = scratch.rhs;
    {
        DIFO_TIME(stat_factor_ns);
        signal_lu.factor(s, st.factor, scratch.dense_matrix);
    }
    if (st.factor.full_dense) stat_dense.fetch_add(1, std::memory_order_relaxed);
    st.solution.resize(ns);
    {
        DIFO_TIME(stat_solve_ns);
        signal_lu.solve(s, st.factor, b.data(), st.solution.data(), scratch.work);
    }
    stat_signal_refine.fetch_add(st.factor.last_steps, std::memory_order_relaxed);

    {
        DIFO_TIME(stat_noise_ns);
        st.mvals = share_entries ? state.noise_const : noise_base;
        noise_entries.evaluate(programs, p.data(), cx, st.mvals, tape, share_entries ? &state.noise_const : nullptr,
                               false, &scratch.noise_parts);
        st.weights.resize(std::size_t(nd) * ns);
        st.noise.resize(nd);
        for (Int d = 0; d < nd; ++d) {
            const Cx* sel = cst.selectors.data() + d * ns;
            Cx* w = st.weights.data() + d * ns;
            signal_lu.solve(s, st.factor, sel, w, scratch.work, hermitian);
            stat_signal_refine.fetch_add(st.factor.last_steps, std::memory_order_relaxed);
            // sel^H S^-1 M w = w^H M w for w = S^-H sel.
            // Contract at the sources so the power needs no second signal solve. M w and the
            // contraction are both accumulated in double-double, so the power is rounded once.
            st.noise[d] = std::sqrt(2 * noise_scale * m.quadratic(st.mvals, w));
        }
    }
}

std::size_t Model::sweep_state_bytes() const {
    const std::size_t signal_bytes = sizeof(Signal) + signal_lu.factor_bytes()
        + (placements.size() / 2 + ns + noise_base.size() + std::size_t(nd) * ns) * sizeof(Cx)
        + nd * sizeof(double);
    const std::size_t carrier_bytes = sizeof(Carrier) + carrier_lu.factor_bytes()
        + (np + nc + std::size_t(nd) * ns) * sizeof(Cx);
    return signal_bytes * sweep_rows + carrier_bytes * nc_rows;
}

void Model::prepare(State& state, const Cx* p) const {
    state.valid = false;
    state.complete = false;
    state.phased_selectors = selectors;
    state.phase_values.resize(phases.size() / 2);
    for (std::size_t i = 0; i < phases.size(); i += 2) {
        Cx phase = std::exp(Cx(0, radians) * p[phases[i + 1]]);
        state.phase_values[i / 2] = phase;
        state.phased_selectors[phases[i]] *= phase;
    }
}

void Model::prepare_entries(State& state, Workspace& w, const Carrier& carrier, bool cx) const {
    if (!share_entries) return;
    signal_parameters(w.parameters, carrier, 0, cx);
    const auto* params = w.parameters.data();
    state.signal_const = signal_base;
    state.noise_const = noise_base;
    signal_entries.evaluate(programs, params, cx, state.signal_const, w.tape, nullptr, true);
    noise_entries.evaluate(programs, params, cx, state.noise_const, w.tape, nullptr, true);
    signal_entries.fill_tapes(programs, params, cx, w.signal_parts);
    noise_entries.fill_tapes(programs, params, cx, w.noise_parts);
}

void Model::run(State& state, Workspace& scratch, const Cx* p, bool cx) const {
    if (state.complete && state.matches(p, np, cx)) return;
    prepare(state, p);
    auto& carriers = state.carriers;
    auto& signals = state.signals;
    carriers.resize(nc_rows);
    signals.resize(sweep_rows);
    for (Int row = 0; row < nc_rows; ++row) run_carrier(state, scratch, carriers[row], p, row, cx);
    prepare_entries(state, scratch, carriers[0], cx);
    for (Int row = 0; row < sweep_rows; ++row)
        run_signal(state, scratch, signals[row], carriers[nc_rows == 1 ? 0 : row], row, cx);
    state.key.assign(p, p + np);
    state.complex = cx;
    state.valid = true;
    state.complete = true;
}

void Model::copy_outputs(const State& state, Cx* carrier, Cx* signal, double* noise) const {
    for (Int row = 0; row < nc_rows; ++row) copy_carrier(state.carriers[row], row, carrier);
    for (Int row = 0; row < sweep_rows; ++row) copy_signal(state.signals[row], row, signal, noise);
}

void Model::copy_carrier(const Carrier& carrier, Int row, Cx* out) const {
    for (Int i = 0; i < nc; ++i) out[i * nc_rows + row] = carrier.solution[i];
}

void Model::copy_signal(const Signal& signal, Int row, Cx* out, double* noise) const {
    for (Int i = 0; i < ns; ++i) out[i * sweep_rows + row] = signal.solution[i];
    for (Int d = 0; d < nd; ++d) noise[d * sweep_rows + row] = signal.noise[d];
}

DifoStats Model::stats() const {
    return DifoStats{
        stat_forward.load(std::memory_order_relaxed),
        stat_backward.load(std::memory_order_relaxed),
        stat_sensitivity.load(std::memory_order_relaxed),
        stat_carrier_refine.load(std::memory_order_relaxed),
        stat_signal_refine.load(std::memory_order_relaxed),
        stat_dense.load(std::memory_order_relaxed),
        stat_entries_ns.load(std::memory_order_relaxed),
        stat_factor_ns.load(std::memory_order_relaxed),
        stat_solve_ns.load(std::memory_order_relaxed),
        stat_noise_ns.load(std::memory_order_relaxed),
        stat_adjoint_ns.load(std::memory_order_relaxed),
        stat_last_workers.load(std::memory_order_relaxed),
        0,
    };
}
}
