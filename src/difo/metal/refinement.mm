#include "solver.h"
#include "refinement.h"
#include <cmath>
#include <string>

namespace difo {
namespace {
constexpr int standard_steps = 6;

void accelerate(Split* delta, double scale, Vec& low, int n, int iter) {
    // The first n entries retain the compensated solution's low part.
    if (iter % 2) {
        low.resize(2 * n);
        for (int k = 0; k < n; ++k) low[n + k] = delta[k].unpack() * scale;
        return;
    }
    const auto weight = correction_weight(low.data() + n, n, [&](int k) {
        return delta[k].unpack() * scale;
    });
    if (weight == Cx(1)) return;
    for (int k = 0; k < n; ++k) delta[k] = Split::pack(weight * delta[k].unpack());
}
} // namespace

void MetalSweep::prepare(int batch, const Cx* p, bool retain) {
    const auto& a = m.signal_lu;
    const size_t width = std::max<size_t>(a.slots, size_t(m.ns) * (1 + size_t(detectors)));
    if (batch <= 0 || size_t(batch) * m.sweep_rows > INT_MAX / width)
        throw std::invalid_argument("Metal sweep exceeds index range");
    const int count = batch * m.sweep_rows;
    shape.count = count;
    if (batch > capacity) {
        capacity = 0;
        lu = [device newBufferWithLength:sizeof(Split) * a.slots * count
                                 options:MTLResourceStorageModeShared];
        vectors = [device newBufferWithLength:sizeof(Split) * m.ns * count * (1 + detectors)
                                      options:MTLResourceStorageModeShared];
        converged =
            [device newBufferWithLength:count * (1 + detectors) options:MTLResourceStorageModeShared];
        if (!lu || !vectors || !converged) throw std::runtime_error("Metal LU allocation failed");
        capacity = batch;
    }
    states.resize(batch);
    systems.resize(count * (1 + detectors));

    parallel(batch, [&](int i) {
        auto& state = states[i];
        thread_local Model::Workspace w;
        state.carriers.resize(m.nc_rows);
        state.signals.resize(m.sweep_rows);
        m.prepare(state, p + i * m.np);
        for (int r = 0; r < m.nc_rows; ++r)
            m.run_carrier(state, w, state.carriers[r], p + i * m.np, r, true);
        auto& c = state.carriers[0];
        m.prepare_entries(state, w, c, true);
        // A single design runs inline, so the pool is free to split its
        // frequencies. Larger batches already use the pool across designs.
        const int lanes = batch == 1 && m.share_entries ? batch_workers(3) : 1;
        if (lanes == 1) return assemble(i, w, 0, m.sweep_rows, retain);
        run_workers(lanes, [&](int lane) {
            // Each lane needs its own fixed component operands and parameter row.
            thread_local Model::Workspace scratch;
            if (lane) {
                m.signal_parameters(scratch.parameters, c, 0, true);
                m.signal_entries.fill_tapes(m.programs, scratch.parameters.data(), true,
                                            scratch.signal_parts);
                if (swept_noise)
                    m.noise_entries.fill_tapes(m.programs, scratch.parameters.data(), true, scratch.noise_parts);
            }
            assemble(i, lane ? scratch : w, m.sweep_rows * lane / lanes, m.sweep_rows * (lane + 1) / lanes, retain);
        });
    });
}

void MetalSweep::assemble(int i, Model::Workspace& w, int start, int end, bool retain) {
    auto& state = states[i];
    const auto& a = m.signal_lu;
    auto data = static_cast<Split*>(lu.contents);
    for (int j = start; j < end; ++j) {
        int id = i * m.sweep_rows + j;
        auto& st = state.signals[j];
        const auto& c = state.carriers[m.nc_rows == 1 ? 0 : j];
        m.assemble_signal(state, w, st, c, j, true);
        std::fill_n(data + a.slots * id, a.slots, Split{});
        for (size_t t = 0; t < a.source_slots.size(); ++t)
            data[a.slots * id + a.source_slots[t]] = Split::pack(st.factor.original[t]);
        if (retain && m.share_entries) {
            auto& save = systems[id].tape;
            save.resize(saved);
            auto* next = save.data();
            for (auto [offset, length] : spans)
                next = std::copy_n(w.signal_parts.values.data() + offset, length, next);
        }
        systems[id].rhs = w.rhs;
        if (detectors) {
            st.mvals = m.share_entries ? state.noise_const : m.noise_base;
            if (!m.share_entries || swept_noise)
                m.noise_entries.evaluate(m.programs, w.parameters.data(), true, st.mvals, w.tape,
                                         m.share_entries ? &state.noise_const : nullptr, false, &w.noise_parts);
            for (int d = 0; d < detectors; ++d) {
                auto first = c.selectors.begin() + d * m.ns;
                systems[(d + 1) * shape.count + id].rhs.assign(first, first + m.ns);
            }
        }
    }
}

// Iterative refinement of S, S^T and S^H. Host residuals use the original
// double coefficients. Never form the residual with the rounded Metal factors.
void MetalSweep::refine(bool reverse) {
    const auto& order = m.signal_lu.order;
    const int n = m.ns, count = shape.count, total = systems.size();
    const int direct = reverse ? count * detectors : count;
    auto buf = static_cast<Split*>(vectors.contents);
    std::vector<double> scales(total, 1), previous(total, 1);
    auto done = static_cast<unsigned char*>(converged.contents);
    // The factor pass only touches LU storage. Pack the RHS while it runs.
    auto factor = reverse ? nil : submit(0);
    std::fill_n(done, total, 0);
    auto pack = [&](int id, const Cx* rhs, bool first) {
        auto* out = buf + id * n;
        const bool conjugate = !reverse && id >= count;
        const auto& indices = rhs_indices[id >= direct];
        double scale = 0;
        auto measure = [&](Cx x) {
            scale = std::max(scale, std::abs(x.real()) + std::abs(x.imag()));
        };
        if (first) {
            for (int k : indices) measure(rhs[order[k]]);
        } else {
            for (int k = 0; k < n; ++k) measure(rhs[k]);
        }
        scales[id] = scale == 0 ? 1 : std::ldexp(1., std::ilogb(scale));
        const double inv = 1 / scales[id];
        auto store = [&](int k) {
            Cx v = rhs[order[k]] * inv;
            out[k] = Split::pack(conjugate ? std::conj(v) : v);
        };
        if (first) {
            std::fill_n(out, n, Split{});
            for (int k : indices) store(k);
        } else {
            for (int k = 0; k < n; ++k) store(k);
        }
    };
    try {
        parallel(total, [&](int id) {
            auto& s = systems[id];
            s.x.resize(n);
            // Losses often use only noise or only fields. An exactly zero
            // adjoint source has a known solution with the retained factors.
            if (reverse && std::all_of(s.rhs.begin(), s.rhs.end(), [](Cx v) { return v == Cx{}; })) {
                std::fill(s.x.begin(), s.x.end(), Cx{});
                done[id] = 1;
            } else {
                pack(id, s.rhs.data(), true);
            }
        });
    } catch (...) {
        [factor waitUntilCompleted];
        throw;
    }
    if (factor) finish(factor);
    // Every system needs the first correction. Schedule only the remaining
    // systems on the host after that, often just one or two frequencies.
    std::vector<int> active;
    for (int iter = 0; iter <= correction_limit; ++iter) {
        finish(submit(reverse ? 2 : 1, iter == 0));
        parallel(active.empty() ? total : int(active.size()), [&](int index) {
            const int id = active.empty() ? index : active[index];
            if (done[id]) return;
            auto& s = systems[id];
            const int row = id % count;
            const int base = id * n;
            const auto trans = id < direct ? normal : (reverse ? transpose : hermitian);
            const auto& signal = states[row / m.sweep_rows].signals[row % m.sweep_rows];
            if (!iter) {
                for (int k = 0; k < n; ++k) {
                    Cx x = buf[base + k].unpack() * scales[id];
                    s.x[order[k]] = trans == hermitian ? std::conj(x) : x;
                }
            } else {
                // Most systems converge here. Keep a private low part only
                // when another residual needs it after this worker returns.
                thread_local Vec scratch;
                auto& lows = iter == 1 ? scratch : s.low;
                if (iter > standard_steps) accelerate(buf + base, scales[id], lows, n, iter);
                else lows.resize(n);
                double max_move = 0;
                for (int k = 0; k < n; ++k) {
                    Cx delta = buf[base + k].unpack() * scales[id];
                    if (trans == hermitian) delta = std::conj(delta);
                    auto& x = s.x[order[k]];
                    auto& low = lows[order[k]];
                    const Cx sum = x + delta, right = sum - x;
                    const Cx error = (x - (sum - right)) + (delta - right) + (iter == 1 ? Cx{} : low);
                    x = sum + error;
                    low = error - (x - sum);
                    const double size = std::abs(x.real()) + std::abs(x.imag());
                    if (!std::isfinite(size)) throw std::runtime_error("Nonfinite Metal solution");
                    const double moved = std::abs(delta.real()) + std::abs(delta.imag());
                    max_move = std::max(max_move, moved / std::max(size, 1e-100));
                }
                // Never accept an extrapolated correction. Require a fresh
                // unscaled correction below unit roundoff after acceleration.
                bool settled = iter > standard_steps
                    ? (iter % 2 && max_move <= 0x1p-53)
                    : (max_move <= 0x1p-53 || max_move * max_move <= 0x1p-53 * previous[id]);
                // A nearly zero component can make the previous relative
                // change enormous. Require a normwise check when that alone
                // would allow a correction larger than sqrt(unit roundoff).
                if (settled && max_move * max_move > 0x1p-53) {
                    double largest = 0, scale = 0;
                    for (int k = 0; k < n; ++k) {
                        const Cx move = buf[base + k].unpack() * scales[id];
                        largest = std::max(largest, std::abs(move.real()) + std::abs(move.imag()));
                        scale = std::max(scale, std::abs(s.x[k].real()) + std::abs(s.x[k].imag()));
                    }
                    settled = largest <= 0x1p-53 * scale;
                }
                if (settled) {
                    done[id] = 1;
                    return;
                }
                if (iter == 1) s.low.swap(scratch);
                previous[id] = max_move;
            }
            thread_local Vec residual;
            residual.resize(n);
            m.s.residual(signal.factor.original, s.x.data(), iter ? s.low.data() : nullptr, s.rhs.data(),
                         residual.data(), trans);
            pack(id, residual.data(), false);
        });
        if (!iter) continue;
        if (iter == 1) {
            for (int id = 0; id < total; ++id)
                if (!done[id]) active.push_back(id);
        } else {
            auto complete = [&](int id) { return done[id]; };
            active.erase(std::remove_if(active.begin(), active.end(), complete), active.end());
        }
        if (active.empty()) return;
    }
    const int pending = active.front();
    throw std::runtime_error(std::string("Metal refinement did not converge in ") +
        std::to_string(correction_limit) + (reverse ? " adjoint" : " forward") +
        " corrections at sweep index " + std::to_string(pending % m.sweep_rows) +
        " in local batch row " + std::to_string((pending % count) / m.sweep_rows));
}
} // namespace difo
