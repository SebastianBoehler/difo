#include "model.h"
#include "arithmetic.h"
#include "workers.h"

#include <cmath>
#include <stdexcept>

namespace difo {
void Model::Readout::cotangents(Workspace& w, const Signal& signal, const Carrier& carrier,
                                Cx* c_bar, Int nc, Int ns, Int nd, Int rows) {
    const auto demodulate = [&](Int i) {
        const Cx c = carrier.solution[i];
        return product(std::conj(c), signal.solution[i]) + product(c, signal.solution[nc + i]);
    };
    Cx transfer = demodulate(first);
    if (second >= 0) transfer -= demodulate(second);
    const double magnitude = std::abs(transfer);
    const double noise = signal.noise[detector];
    sum += std::log(noise / magnitude);

    const Cx bar = -std::conj((transfer / magnitude)) / magnitude / static_cast<double>(rows);
    w.loss_signal.assign(ns, {});
    w.loss_noise.assign(nd, 0);
    w.loss_noise[detector] = (1.0 / rows) / noise;
    const auto apply = [&](Int i, Cx ct) {
        const Cx c = carrier.solution[i];
        c_bar[i] += std::conj(product(ct, signal.solution[i])) + product(ct, signal.solution[nc + i]);
        w.loss_signal[i] += product(ct, std::conj(c));
        w.loss_signal[nc + i] += product(ct, c);
    };
    apply(first, bar);
    if (second >= 0) apply(second, -bar);
}

void Model::sensitivity(int batch, bool cx, const Cx* p, Int first, Int second, Int detector,
                        double* values, Cx* gradients) {
    if (first < 0 || first >= nc || second < -1 || second >= nc || detector < 0 || detector >= nd)
        throw std::out_of_range("Invalid mean log sensitivity readout");
    if (batch == 0) return;
    const std::lock_guard<std::mutex> lock(mutex);
    const int workers = batch_workers(batch);
    auto cache = workers > 1 ? take_cached_batch(batch, workers) : CachedBatch{};
    run_workers(workers, [&](int index) {
        auto& lane = workers == 1 ? single : cache.lanes[index];
        const std::size_t start = std::size_t(batch) * index / workers;
        const std::size_t end = std::size_t(batch) * (index + 1) / workers;
        for (std::size_t i = start; i < end; ++i) {
            const Cx* row = p + i * np;
            Readout readout{first, second, detector};
            prepare_stream(lane, row, cx);
            reverse(lane.state, lane.scratch, nullptr, nullptr, nullptr, gradients + i * np, cx, row, &readout);
            values[i] = readout.sum / sweep_rows;
        }
    });
    if (cache.owner) store_cached_batch(std::move(cache));
}
}
