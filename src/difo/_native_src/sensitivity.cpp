#include "model.h"
#include "arithmetic.h"
#include "workers.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace difo {
void Model::Readout::cotangents(Workspace& w, const Signal& signal, const Carrier& carrier,
                                Cx* c_bar, Int n_car, Int n_sig, Int n_det, Int rows) {
    DdReal tr, ti;
    const auto accum_demod = [&](Int i, double sign) {
        const Cx c = carrier.solution[i];
        const Cx u = signal.solution[i];
        const Cx l = signal.solution[n_car + i];
        const double cr = sign * c.real(), ci = sign * c.imag();
        tr.add_prod(cr, u.real());
        tr.add_prod(ci, u.imag());
        tr.add_prod(cr, l.real());
        tr.add_prod(-ci, l.imag());
        ti.add_prod(cr, u.imag());
        ti.add_prod(-ci, u.real());
        ti.add_prod(cr, l.imag());
        ti.add_prod(ci, l.real());
    };
    accum_demod(first, 1.0);
    if (second >= 0) accum_demod(second, -1.0);
    const Cx transfer{tr.value(), ti.value()};
    const double magnitude = std::abs(transfer);
    const double noise = signal.noise[detector];
    sum += std::log(noise / magnitude);

    const Cx bar = -std::conj((transfer / magnitude)) / magnitude / static_cast<double>(rows);
    w.loss_signal.assign(n_sig, {});
    w.loss_noise.assign(n_det, 0);
    w.loss_noise[detector] = (1.0 / rows) / noise;
    const auto apply = [&](Int i, Cx ct) {
        const Cx c = carrier.solution[i];
        c_bar[i] += std::conj(product(ct, signal.solution[i])) + product(ct, signal.solution[n_car + i]);
        w.loss_signal[i] += product(ct, std::conj(c));
        w.loss_signal[n_car + i] += product(ct, c);
    };
    apply(first, bar);
    if (second >= 0) apply(second, -bar);
}

double Model::run_sensitivity(Lane& lane, const Cx* p, bool cx, Readout readout, Cx* gradient) const {
    prepare_stream(lane, p, cx, readout.start);
    reverse(lane.state, lane.scratch, nullptr, nullptr, nullptr, gradient, cx, p, &readout);
    return readout.sum;
}

void Model::sensitivity(int batch, bool cx, const Cx* p, Int first, Int second, Int detector,
                        double* values, Cx* gradients) {
    if (first < 0 || first >= nc || second < -1 || second >= nc || detector < 0 || detector >= nd)
        throw std::out_of_range("Invalid mean log sensitivity readout");
    if (batch == 0) return;
    const std::lock_guard<std::mutex> lock(mutex);
    stat_sensitivity.fetch_add(1, std::memory_order_relaxed);
    const int sweep_lanes = batch == 1 ? sweep_workers() : 1;
    if (sweep_lanes > 1) {
        stat_last_workers.store(sweep_lanes, std::memory_order_relaxed);
        auto cache = take_cached_batch(1, sweep_lanes);
        std::vector<double> sums(sweep_lanes);
        Vec partials(std::size_t(sweep_lanes) * np);
        run_workers(sweep_lanes, [&](int index) {
            const Int start = std::int64_t(sweep_rows) * index / sweep_lanes;
            const Int end = std::int64_t(sweep_rows) * (index + 1) / sweep_lanes;
            sums[index] = run_sensitivity(cache.lanes[index], p, cx, {first, second, detector, start, end},
                                          partials.data() + index * np);
        });
        std::fill_n(gradients, np, Cx{});
        *values = std::accumulate(sums.begin(), sums.end(), 0.0) / sweep_rows;
        for (int i = 0; i < sweep_lanes; ++i) {
            for (Int j = 0; j < np; ++j) gradients[j] += partials[i * np + j];
        }
        store_cached_batch(std::move(cache));
        return;
    }
    const int workers = batch_workers(batch);
    stat_last_workers.store(workers, std::memory_order_relaxed);
    auto cache = workers > 1 ? take_cached_batch(batch, workers) : CachedBatch{};
    BatchRows rows;
    run_workers(workers, [&](int index) {
        auto& lane = workers == 1 ? single : cache.lanes[index];
        for (auto i = rows.claim(); i < std::size_t(batch); i = rows.claim()) {
            const Cx* row = p + i * np;
            values[i] = run_sensitivity(lane, row, cx, {first, second, detector, 0, sweep_rows},
                                        gradients + i * np) / sweep_rows;
        }
    });
    if (cache.owner) store_cached_batch(std::move(cache));
}
}
